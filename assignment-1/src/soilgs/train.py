import copy
import json
import math
import time

import numpy as np
import pandas as pd
import timm.optim
import torch
import torch.nn.functional as F

from .metric import COLS, d_errors, emd
from .models import (add_lora, build_model, emd_loss, features, freeze_bn, gpu_augment, head_bias_init,
                     logits_to_curve)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def gpu_name():
    if torch.cuda.is_available():
        return torch.cuda.get_device_name()
    return "cpu"


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def peak_gb():
    if not torch.cuda.is_available():
        return 0.0
    return round(torch.cuda.max_memory_allocated() / 2**30, 2)


class TileStore:
    def __init__(self, cache_dir, device, photos=None):
        index = pd.read_csv(cache_dir / "tiles.csv")
        tiles = np.load(cache_dir / "tiles.npy", mmap_mode="r")
        if photos is None:
            keep = np.ones(len(index), bool)
        else:
            keep = index.photo.isin(photos).to_numpy()
        self.index = index[keep].reset_index(drop=True)
        self.x = torch.from_numpy(np.ascontiguousarray(tiles[keep])).to(device)

    def batch(self, ids, img=None):
        x = self.x[ids].permute(0, 3, 1, 2).float().div_(255)
        if img and img != x.shape[-1]:
            x = F.interpolate(x, size=(img, img), mode="bilinear", antialias=True, align_corners=False)
        return x


def normalize(x):
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def shuffle_patches(x, grid=4):
    b, c, h, w = x.shape
    p = h // grid
    size = p * grid
    blocks = x[:, :, :size, :size].unfold(2, p, p).unfold(3, p, p)
    blocks = blocks.reshape(b, c, grid * grid, p, p)
    blocks = blocks[:, :, torch.randperm(grid * grid, device=x.device)]
    blocks = blocks.reshape(b, c, grid, grid, p, p).permute(0, 1, 2, 4, 3, 5)
    return blocks.reshape(b, c, size, size)


def grey(x):
    return x.mean(1, keepdim=True).expand_as(x).contiguous()


@torch.no_grad()
def predict_tiles(model, store, ids, img, transform=None, bs=256):
    model.eval()
    curves = []
    for start in range(0, len(ids), bs):
        x = store.batch(ids[start:start + bs], img)
        if transform is not None:
            x = transform(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(normalize(x))
            curves.append(logits_to_curve(logits).cpu())
    if not curves:
        return np.zeros((0, len(COLS)))
    return torch.cat(curves).numpy()


@torch.no_grad()
def tile_features(model, store, ids, img, bs=256):
    model.eval()
    feats = []
    for start in range(0, len(ids), bs):
        x = store.batch(ids[start:start + bs], img)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats.append(features(model, normalize(x)).float().cpu())
    return torch.cat(feats).numpy()


def aggregate(index, curves):
    df = pd.concat([
        index[["photo", "sample_id"]].reset_index(drop=True),
        pd.DataFrame(curves, columns=COLS),
    ], axis=1)
    photo = df.groupby(["sample_id", "photo"], as_index=False)[COLS].mean()
    sample = photo.groupby("sample_id", as_index=False)[COLS].mean()
    return photo, sample


def linear_cka(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    hsic = np.linalg.norm(y.T @ x) ** 2
    return float(hsic / (np.linalg.norm(x.T @ x) * np.linalg.norm(y.T @ y)))


def make_optimizer(model, cfg, params_only_trainable=True):
    return timm.optim.create_optimizer_v2(
        model,
        opt=cfg["opt"],
        lr=cfg["lr"],
        weight_decay=cfg["wd"],
        momentum=0.9,
        layer_decay=cfg.get("layer_decay"),
        filter_bias_and_bn=cfg.get("no_wd_norm_bias", True),
    )


def lr_factor(step, total, warmup, sched):
    warmup_steps = int(total * warmup)
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    if sched == "constant":
        return 1.0
    progress = (step - warmup_steps) / max(1, total - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


class BatchSampler:
    def __init__(self, index, ids, mode, groups, seed):
        self.rng = np.random.default_rng(seed)
        self.mode = mode
        self.groups = groups
        self.ids = ids
        sample_ids = index.sample_id.to_numpy()[ids]
        self.by_sample = {s: ids[sample_ids == s] for s in np.unique(sample_ids)}
        self.samples = list(self.by_sample)

    def __call__(self, bs):
        if self.mode == "uniform":
            return self.rng.choice(self.ids, bs)
        if self.mode == "by_sample":
            pool = self.samples
        else:
            pool = list(self.rng.choice(self.samples, self.groups, replace=False))
        chosen = self.rng.choice(len(pool), bs)
        return np.array([self.rng.choice(self.by_sample[pool[c]]) for c in chosen])


def soil_mixup(x, y, sid, p):
    b, _, h, w = x.shape
    dev = x.device
    perm = torch.randperm(b, device=dev)
    different = torch.from_numpy(sid != sid[perm.cpu().numpy()]).to(dev)
    use = (torch.rand(b, device=dev) < p) & different

    lam = torch.empty(b, device=dev).uniform_(0.15, 0.85)
    rh = (lam.sqrt() * h).round().clamp(1, h)
    rw = (lam * h * w / rh).round().clamp(1, w)
    y0 = (torch.rand(b, device=dev) * (h - rh + 1)).floor()
    x0 = (torch.rand(b, device=dev) * (w - rw + 1)).floor()

    yy = torch.arange(h, device=dev).view(1, h, 1)
    xx = torch.arange(w, device=dev).view(1, 1, w)
    inside_y = (yy >= y0.view(b, 1, 1)) & (yy < (y0 + rh).view(b, 1, 1))
    inside_x = (xx >= x0.view(b, 1, 1)) & (xx < (x0 + rw).view(b, 1, 1))
    mask = (inside_y & inside_x & use.view(b, 1, 1)).unsqueeze(1)

    x = torch.where(mask, x[perm], x)
    area = mask.float().mean((1, 2, 3))
    y = (1 - area[:, None]) * y + area[:, None] * y[perm]
    return x, y


def train_fold(cfg, store, tr_ids, targets, prior, seed, log):
    torch.manual_seed(seed)
    dev = store.x.device
    model = build_model(cfg).to(dev)
    head_bias_init(model, prior)

    mode = cfg.get("mode", "ft")
    if mode == "lora":
        cfg["_lora_params"] = add_lora(model, cfg.get("lora_r", 8), cfg.get("lora_alpha", 16))
        model.to(dev)

    if mode == "lpft":
        stages = [("lp", cfg.get("lp_steps", 300)), ("ft", cfg["steps"])]
    else:
        stages = [(mode, cfg["steps"])]

    sampler = BatchSampler(store.index, tr_ids, cfg.get("sampler", "by_sample"), cfg.get("groups", 2), seed)
    missing = np.full(len(COLS), np.nan)
    tgt = np.stack([targets.get(s, missing) for s in store.index.sample_id])
    tgt = torch.tensor(tgt, dtype=torch.float32, device=dev)
    sample_ids = store.index.sample_id.to_numpy()
    frozen_bn = cfg.get("norm") == "frozen_bn"

    for stage, steps in stages:
        stage_cfg = dict(cfg)
        if stage == "lp":
            for name, p in model.named_parameters():
                p.requires_grad = name.startswith(("head", "fc.", "classifier"))
            stage_cfg.update(lr=cfg.get("lp_lr", 1e-3), layer_decay=None, opt="adamw")
        elif mode == "lpft" and stage == "ft":
            for p in model.parameters():
                p.requires_grad = True
            stage_cfg["lr"] = cfg.get("ft_lr", cfg["lr"])

        if frozen_bn:
            freeze_bn(model)
        opt = make_optimizer(model, stage_cfg)
        for group in opt.param_groups:
            group["base_lr"] = group["lr"]

        warmup = stage_cfg.get("warmup", 0.1)
        sched = stage_cfg.get("sched", "cosine")
        for step in range(steps):
            if stage == "lp":
                model.eval()
            else:
                model.train()
            if frozen_bn:
                freeze_bn(model)

            factor = lr_factor(step, steps, warmup, sched)
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * factor * group.get("lr_scale", 1.0)

            ids = sampler(cfg["batch"])
            x = gpu_augment(store.batch(ids, cfg.get("img")), cfg.get("aug", "basic"))
            y = tgt[ids]
            if cfg.get("mix_p", 0) > 0 and stage != "lp":
                x, y = soil_mixup(x, y, sample_ids[ids], cfg["mix_p"])

            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = emd_loss(logits_to_curve(model(normalize(x))), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, cfg.get("clip", 1.0))
            opt.step()

            if step % 20 == 0 or step == steps - 1:
                log.append({"stage": stage, "step": step, "loss": float(loss.detach()),
                            "lr": opt.param_groups[0]["lr"]})
            if not math.isfinite(float(loss)):
                log.append({"stage": stage, "step": step, "loss": float("nan"), "diverged": True})
                return model
    return model


def run_experiment(name, cfg, stores, labels, folds, out_root, ckpt_root):
    out = out_root / name
    if (out / "metrics.json").exists():
        return json.loads((out / "metrics.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    store = stores["main"]
    index = store.index
    img = cfg.get("img")
    targets = dict(zip(labels.sample_id, labels[COLS].to_numpy(float)))
    fold_of = dict(zip(folds.sample_id, folds.fold))
    n_folds = int(folds.fold.max()) + 1

    reset_peak()
    start_time = time.time()

    base_feats = None
    if cfg.get("family") == "ssl":
        base = build_model(copy.deepcopy(cfg)).to(store.x.device)
        base_feats = tile_features(base, store, np.arange(len(index)), img)
        del base

    oof = []
    oof_photo = []
    test_parts = []
    logs = {}
    cka = []
    controls = {"shuffle": [], "grey": []}
    variants = {v: [] for v in stores if v != "main"}
    test_ids = np.where(index.split == "test")[0]

    for fold in range(n_folds):
        val_samples = {s for s, f in fold_of.items() if f == fold}
        in_val = index.sample_id.isin(val_samples)
        tr_ids = np.where((index.split == "train") & ~in_val)[0]
        va_ids = np.where(in_val)[0]
        prior = labels[~labels.sample_id.isin(val_samples)][COLS].to_numpy(float).mean(0)

        log = []
        model = train_fold(copy.deepcopy(cfg), store, tr_ids, targets, prior, cfg.get("seed", 0) + fold, log)
        logs[fold] = log

        val_index = index.iloc[va_ids]
        photo, sample = aggregate(val_index, predict_tiles(model, store, va_ids, img))
        sample["fold"] = fold
        photo["fold"] = fold
        oof.append(sample)
        oof_photo.append(photo)

        for control, transform in (("shuffle", shuffle_patches), ("grey", grey)):
            _, ctrl_sample = aggregate(val_index, predict_tiles(model, store, va_ids, img, transform))
            controls[control].append(ctrl_sample.assign(fold=fold))

        for v in variants:
            v_store = stores[v]
            v_ids = np.where(v_store.index.sample_id.isin(val_samples))[0]
            _, v_sample = aggregate(v_store.index.iloc[v_ids], predict_tiles(model, v_store, v_ids, img))
            variants[v].append(v_sample.assign(fold=fold))

        if len(test_ids):
            _, test_sample = aggregate(index.iloc[test_ids], predict_tiles(model, store, test_ids, img))
            test_parts.append(test_sample)

        if base_feats is not None:
            tuned = tile_features(model, store, va_ids[:2000], img)
            cka.append(linear_cka(base_feats[va_ids[:2000]], tuned))

        n_params = sum(p.numel() for p in model.parameters())
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

        if cfg.get("save_ckpt", True):
            ckpt_root.mkdir(parents=True, exist_ok=True)
            state = {}
            for key, value in model.state_dict().items():
                state[key] = value.half() if value.is_floating_point() else value
            torch.save(state, ckpt_root / f"{name}_fold{fold}.pt")

        del model
        torch.cuda.empty_cache()

    hours = (time.time() - start_time) / 3600
    oof = pd.concat(oof).sort_values("sample_id").reset_index(drop=True)
    pd.concat(oof_photo).to_csv(out / "oof_photo.csv", index=False)
    oof.to_csv(out / "oof.csv", index=False)

    metrics = score(oof, labels)
    metrics.update(name=name, family=cfg.get("family"), gpu=gpu_name(),
                   gpu_hours=round(hours, 4), peak_mem_gb=peak_gb(),
                   params_m=round(n_params / 1e6, 2), trainable_m=round(n_train / 1e6, 3))
    if cka:
        metrics["cka_base_vs_tuned"] = float(np.mean(cka))
    metrics["controls"] = {c: score(pd.concat(parts), labels)["cv_mean"] for c, parts in controls.items()}
    metrics["robustness"] = {v: score(pd.concat(parts), labels)["cv_mean"] for v, parts in variants.items()}

    if test_parts:
        test = pd.concat(test_parts).groupby("sample_id", as_index=False)[COLS].mean()
        test[COLS[-1]] = 100.0
        test.to_csv(out / "test.csv", index=False)

    (out / "train_log.json").write_text(json.dumps(logs))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def score(pred, labels):
    true = labels.set_index("sample_id").loc[pred.sample_id, COLS].to_numpy(float)
    p = pred[COLS].to_numpy(float)
    errors = emd(true, p)

    result = {"cv_pooled": float(errors.mean())}
    if "fold" in pred:
        per_fold = pd.Series(errors).groupby(pred.fold.to_numpy()).mean()
        result["cv_mean"] = float(per_fold.mean())
        result["cv_std"] = float(per_fold.std(ddof=0))
        result["per_fold"] = per_fold.round(3).tolist()
    else:
        result["cv_mean"] = float(errors.mean())
        result["cv_std"] = float("nan")
    result.update(d_errors(true, p))
    result["per_sample"] = dict(zip(pred.sample_id, np.round(errors, 3)))
    return result
