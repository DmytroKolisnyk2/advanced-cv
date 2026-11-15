import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from alseg.encoders import image_vectors
from alseg.head import Heads, feature_stats, kfold_members, train_heads
from alseg.metrics import SegMeter
from alseg.oracle import Oracle
from alseg.selectors import Context, is_ensemble_based, select
from alseg.uncertainty import fit_temperature, pool_scores


@dataclass
class Store:
    encoder: str
    pool_patches: torch.Tensor
    pool_masks: torch.Tensor
    val_patches: torch.Tensor
    val_masks: list
    x: torch.Tensor
    stats: tuple
    ids_train: list
    ids_val: list


def load_store(cfg, encoder, device):
    cache = Path(cfg["data"]["cache"])
    enc = cache / encoder
    pool_patches = torch.from_numpy(np.load(enc / "train_patches.npy")).to(device)
    pool_cls = torch.from_numpy(np.load(enc / "train_cls.npy")).to(device)
    val_patches = torch.from_numpy(np.load(enc / "val_patches.npy"))
    if device.type == "cuda":
        val_patches = val_patches.pin_memory()
    pool_masks = torch.from_numpy(np.load(cache / "masks" / f"train_{cfg['data']['label_size']}.npy")).to(device)
    v = np.load(cache / "masks" / "val_full.npz")
    sizes = v["shapes"].prod(1)
    val_masks = [torch.from_numpy(m.reshape(s)).to(device)
                 for m, s in zip(np.split(v["flat"], np.cumsum(sizes)[:-1]), v["shapes"])]
    return Store(
        encoder=encoder,
        pool_patches=pool_patches,
        pool_masks=pool_masks,
        val_patches=val_patches,
        val_masks=val_masks,
        x=image_vectors(pool_patches, pool_cls, cfg["al"]["image_vector"]),
        stats=feature_stats(pool_patches),
        ids_train=(cache / "ids_train.txt").read_text().split(),
        ids_val=(cache / "ids_val.txt").read_text().split(),
    )


@torch.no_grad()
def evaluate(heads, patches, masks, bins=15, chunk=32):
    device = heads.weight.device
    meter = SegMeter(bins=bins, device=device)
    for i in range(0, len(patches), chunk):
        logits = heads.logits(patches[i : i + chunk].to(device, non_blocking=True))[:, 0]
        for j in range(logits.shape[0]):
            target = masks[i + j].to(device).long()
            up = F.interpolate(logits[j : j + 1], size=target.shape, mode="bilinear", align_corners=False)[0]
            meter.update(up.softmax(0), target)
    return meter.result()


@torch.no_grad()
def grad_embeddings(heads, patches, chunk=64):
    out = []
    for i in range(0, len(patches), chunk):
        x = (patches[i : i + chunk].float() - heads.mean) / heads.std
        p = heads.logits(patches[i : i + chunk])[:, 0].softmax(1)
        r = p - F.one_hot(p.argmax(1), p.shape[1]).permute(0, 3, 1, 2).float()
        g = torch.einsum("bchw,bhwd->bcd", r, x) / (x.shape[1] * x.shape[2])
        out.append(g.flatten(1))
    return torch.cat(out)


def model_outputs(method, task, store, labeled, masks_l, cfg, seed):
    if method == "badge":
        return {"grad": grad_embeddings(task, store.pool_patches)}
    uc = cfg["uncertainty"]
    patches_l = store.pool_patches[labeled]
    members, fold = kfold_members(len(labeled), uc["members"], seed, patches_l.device)
    ens = train_heads(patches_l, masks_l, cfg, seed + 1, store.stats, member_mask=members)
    tau, cal = fit_temperature(ens, patches_l, masks_l, fold, uc["tau_grid"], uc["ece_bins"], seed=seed)
    scores = pool_scores(ens, store.pool_patches, masks_l.shape[1:], tau, uc["topq"])
    return {"scores": scores, "tau": tau, **cal}


def run_al(store, cfg, method, seed, log=print):
    budgets = cfg["al"]["budgets"]
    oracle = Oracle(store.pool_masks, store.ids_train)
    ctx = Context(x=store.x, labeled=[], rng=np.random.default_rng(seed), cfg=cfg, seed=seed)
    rows, picked_ids, score_dump = [], [], {}
    needs_model = is_ensemble_based(method) or method == "badge"
    for r, target in enumerate(budgets):
        oracle.set_round(r)
        budget = target - len(ctx.labeled)
        t0 = time.time()
        picked, info = select(method, ctx, budget)
        sel_time = time.time() - t0
        assert len(picked) == budget and len(set(picked)) == budget, "batch has duplicates"
        assert not set(picked) & set(ctx.labeled), "re-selected a labelled image"
        oracle.query(picked)
        ctx.labeled = ctx.labeled + picked
        masks_l = oracle.labels_of_labeled()

        t0 = time.time()
        task = train_heads(store.pool_patches[ctx.labeled], masks_l, cfg, seed * 1000 + r, store.stats)
        train_time = time.time() - t0
        metrics = evaluate(task, store.val_patches, store.val_masks, cfg["uncertainty"]["ece_bins"])

        used = ctx.model_out or {}
        row = {
            "encoder": store.encoder, "method": method, "seed": seed, "round": r,
            "n_labeled": len(ctx.labeled), "batch": budget, **metrics,
            "select_s": sel_time, "train_s": train_time,
            "sigma": info.get("sigma"), "tau": used.get("tau"), "ece_oof": used.get("ece_oof"),
            "ece_oof_tau1": used.get("ece_oof_tau1"), "fallback": info.get("fallback"),
            **{k: v for k, v in info.items() if k in ("delta", "purity", "coverage", "clusters")},
        }
        rows.append(row)
        picked_ids.append({"round": r, "indices": picked, "ids": [store.ids_train[i] for i in picked]})
        log(f"{store.encoder} {method} s{seed} r{r} n={len(ctx.labeled)} miou={metrics['miou']:.4f} "
            f"sel={sel_time:.1f}s train={train_time:.1f}s sigma={row['sigma']} tau={row['tau']}")

        ctx.model_out = None
        if needs_model and r + 1 < len(budgets):
            ctx.model_out = model_outputs(method, task, store, ctx.labeled, masks_l, cfg, seed * 1000 + r)
            if "scores" in ctx.model_out:
                score_dump[r] = {k: v.cpu().numpy() for k, v in ctx.model_out["scores"].items()}
    return rows, picked_ids, oracle.log, score_dump


def run_full(store, cfg, seed):
    oracle = Oracle(store.pool_masks, store.ids_train)
    everything = list(range(len(store.pool_patches)))
    masks = oracle.query(everything)
    task = train_heads(store.pool_patches, masks, cfg, seed * 1000 + 99, store.stats)
    metrics = evaluate(task, store.val_patches, store.val_masks, cfg["uncertainty"]["ece_bins"])
    return {"encoder": store.encoder, "method": "full", "seed": seed, "round": -1, "n_labeled": len(everything),
            "batch": len(everything), **metrics}
