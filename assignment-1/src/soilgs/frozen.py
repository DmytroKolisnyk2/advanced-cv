import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import RidgeCV

from .metric import COLS, make_valid
from .models import build_model, emd_loss, logits_to_curve
from .train import gpu_name, grey, normalize, peak_gb, reset_peak, score, shuffle_patches

FEATS = ("cls", "patch", "cls+patch", "block4", "block8")


@torch.no_grad()
def extract(model, store, transform=None, bs=256):
    model.eval()
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    n_tiles = len(store.index)
    out = {k: [] for k in FEATS}
    for start in range(0, n_tiles, bs):
        x = store.batch(np.arange(start, min(start + bs, n_tiles)))
        if transform is not None:
            x = transform(x)
        x = normalize(x)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.forward_features(x).float()
            blocks = model.forward_intermediates(x, indices=[3, 7], intermediates_only=True)

        cls = tokens[:, 0]
        patch = tokens[:, n_prefix:].mean(1)
        out["cls"].append(cls.cpu())
        out["patch"].append(patch.cpu())
        out["cls+patch"].append(torch.cat([cls, patch], 1).cpu())
        out["block4"].append(blocks[0].float().mean((2, 3)).cpu())
        out["block8"].append(blocks[1].float().mean((2, 3)).cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def sample_means(index, f):
    df = pd.DataFrame(f)
    df["photo"] = index.photo.to_numpy()
    df["sample_id"] = index.sample_id.to_numpy()
    per_photo = df.groupby(["sample_id", "photo"]).mean()
    return per_photo.groupby("sample_id").mean()


def ridge_fit_predict(xtr, ytr, xte_list):
    mu = xtr.mean(0)
    sd = xtr.std(0) + 1e-6
    ridge = RidgeCV(alphas=np.logspace(-1, 5, 25)).fit((xtr - mu) / sd, ytr[:, :-1])

    preds = []
    for x in xte_list:
        pred = ridge.predict((x - mu) / sd)
        pred = np.concatenate([pred, np.full((len(x), 1), 100.0)], 1)
        preds.append(make_valid(pred))
    return preds, float(ridge.alpha_)


def knn_fit_predict(xtr, ytr, xte_list, k=5, tau=0.1):
    mu = xtr.mean(0)
    sd = xtr.std(0) + 1e-6
    train = (xtr - mu) / sd
    train /= np.linalg.norm(train, axis=1, keepdims=True)

    preds = []
    for x in xte_list:
        query = (x - mu) / sd
        query /= np.linalg.norm(query, axis=1, keepdims=True)
        sim = query @ train.T
        top = np.argsort(-sim, 1)[:, :k]
        top_sim = np.take_along_axis(sim, top, 1)
        w = np.exp((top_sim - top_sim.max(1, keepdims=True)) / tau)
        w /= w.sum(1, keepdims=True)
        preds.append((w[:, :, None] * ytr[top]).sum(1))
    return preds, None


def lp_fit_predict(ftr, ytr_tiles, fte_list, prior, steps=500, lr=1e-3, wd=1e-3):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mu = ftr.mean(0)
    sd = ftr.std(0) + 1e-6
    x = torch.tensor((ftr - mu) / sd, dtype=torch.float32, device=dev)
    y = torch.tensor(ytr_tiles, dtype=torch.float32, device=dev)

    linear = torch.nn.Linear(x.shape[1], 11).to(dev)
    bins = np.diff(np.concatenate([[0.0], prior])) / 100
    with torch.no_grad():
        linear.weight.zero_()
        linear.bias.copy_(torch.tensor(np.log(np.clip(bins, 1e-4, None))))

    opt = torch.optim.AdamW(linear.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator(device="cpu").manual_seed(0)
    batch = min(512, len(x))
    for _ in range(steps):
        ids = torch.randint(0, len(x), (batch,), generator=gen).to(dev)
        loss = emd_loss(logits_to_curve(linear(x[ids])), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()

    preds = []
    with torch.no_grad():
        for f in fte_list:
            xt = torch.tensor((f - mu) / sd, dtype=torch.float32, device=dev)
            preds.append(logits_to_curve(linear(xt)).cpu().numpy())
    return preds, None


def run_frozen(enc_name, cfg, stores, labels, folds, out_root, feats_root):
    heads = [("ridge", f) for f in FEATS] + [("knn", "cls+patch"), ("lp", "cls+patch")]
    names = {(head, fset): f"{enc_name}_{head}_{fset.replace('+', '')}" for head, fset in heads}
    if all((out_root / n / "metrics.json").exists() for n in names.values()):
        return [json.loads((out_root / n / "metrics.json").read_text()) for n in names.values()]

    start_time = time.time()
    reset_peak()
    model = build_model({**cfg, "pretrained": True}).to(stores["main"].x.device)
    feats = {"main": extract(model, stores["main"])}
    for v in stores:
        if v != "main":
            feats[v] = extract(model, stores[v])
    feats["shuffle"] = extract(model, stores["main"], shuffle_patches)
    feats["grey"] = extract(model, stores["main"], grey)
    extract_hours = (time.time() - start_time) / 3600

    feats_root.mkdir(parents=True, exist_ok=True)
    main_feats = {f"main_{k}": v for k, v in feats["main"].items()}
    np.savez_compressed(feats_root / f"{enc_name}.npz", **main_feats)
    del model
    torch.cuda.empty_cache()

    index = stores["main"].index
    targets = dict(zip(labels.sample_id, labels[COLS].to_numpy(float)))
    fold_of = dict(zip(folds.sample_id, folds.fold))
    n_folds = int(folds.fold.max()) + 1
    test_sids = sorted(set(index.sample_id[index.split == "test"]))

    def frame(sids, curves, fold):
        return pd.DataFrame(curves, columns=COLS).assign(sample_id=list(sids), fold=fold)

    results = []
    for (head, fset), name in names.items():
        head_start = time.time()
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)

        groups = {}
        for g in feats:
            store_name = "main" if g in ("shuffle", "grey") else g
            groups[g] = (stores[store_name].index, feats[g][fset])
        means = {g: sample_means(ix, f) for g, (ix, f) in groups.items()}

        oof = []
        ctrl = {"shuffle": [], "grey": []}
        var = {v: [] for v in stores if v != "main"}
        test_parts = []
        alphas = []
        for fold in range(n_folds):
            val = sorted(s for s, f in fold_of.items() if f == fold)
            tr = sorted(s for s, f in fold_of.items() if f != fold)
            ytr = np.stack([targets[s] for s in tr])

            evals = {"val": means["main"].loc[val].to_numpy()}
            for g in ctrl:
                evals[g] = means[g].loc[val].to_numpy()
            var_val = {}
            for v in var:
                var_val[v] = [s for s in val if s in means[v].index]
                evals[v] = means[v].loc[var_val[v]].to_numpy()
            if test_sids:
                evals["test"] = means["main"].loc[test_sids].to_numpy()
            keys = list(evals)
            eval_sets = [evals[k] for k in keys]

            if head == "lp":
                tr_mask = index.sample_id.isin(tr).to_numpy() & (index.split == "train").to_numpy()
                tile_feats = groups["main"][1]
                tile_targets = np.stack([targets[s] for s in index.sample_id[tr_mask]])
                preds, alpha = lp_fit_predict(tile_feats[tr_mask], tile_targets, eval_sets, ytr.mean(0))
            else:
                fit = ridge_fit_predict if head == "ridge" else knn_fit_predict
                preds, alpha = fit(means["main"].loc[tr].to_numpy(), ytr, eval_sets)
            alphas.append(alpha)
            pred = dict(zip(keys, preds))

            oof.append(frame(val, pred["val"], fold))
            for g in ctrl:
                ctrl[g].append(frame(val, pred[g], fold))
            for v in var:
                var[v].append(frame(var_val[v], pred[v], fold))
            if test_sids:
                test_parts.append(frame(test_sids, pred["test"], fold))

        oof = pd.concat(oof).sort_values("sample_id").reset_index(drop=True)
        oof[["sample_id", "fold"] + COLS].to_csv(out / "oof.csv", index=False)

        metrics = score(oof, labels)
        hours = extract_hours / len(names) + (time.time() - head_start) / 3600
        metrics.update(
            name=name,
            family="ssl",
            encoder=enc_name,
            head=head,
            features=fset,
            gpu=gpu_name(),
            gpu_hours=round(hours, 4),
            peak_mem_gb=peak_gb(),
            ridge_alpha=alphas if head == "ridge" else None,
            controls={g: score(pd.concat(parts), labels)["cv_mean"] for g, parts in ctrl.items()},
            robustness={v: score(pd.concat(parts), labels)["cv_mean"] for v, parts in var.items()},
        )

        if test_parts:
            test = pd.concat(test_parts).groupby("sample_id", as_index=False)[COLS].mean()
            test[COLS[-1]] = 100.0
            test.to_csv(out / "test.csv", index=False)
        (out / "config.json").write_text(json.dumps({**cfg, "head": head, "features": fset}, indent=1))
        (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
        results.append(metrics)
    return results
