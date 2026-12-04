"""Cross-validation of one (encoder, run) pair over all seeds and folds; writes everything the report uses.

Output directory <out>/<encoder>/<run>/:
    fold_metrics.csv    seed, fold, slide metrics on the val fold, train time, peak GPU memory
    oof.csv             seed, slide_id, fold, label, center, n_patches, prob     (out-of-fold predictions)
    test_pred.csv       seed, fold, slide_id, prob                                (every fold model on test)
    history.csv         seed, fold, epoch, train/val loss and AUC
    summary.json        CV AUC mean +- std over seeds, pooled OOF metrics, cost, the resolved config
    attention_oof.npz   final attention of every val slide ("s{seed}/{slide_id}")
    attention_epochs.npz  val attention during training ("s{seed}/e{epoch}/{slide_id}")
    models/             fold models of the checkpoint seeds
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from .data import grid_index, load_bags, load_or_make_folds, read_tables
from .metrics import slide_metrics
from .own import uses_grid
from .train import TrainConfig, train_fold


def load_config(path: str | Path) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["data"]["root"] = os.environ.get("CAMIL_DATA", cfg["data"]["root"])
    return cfg


def resolve_run(cfg: dict, run: str) -> tuple[str, dict, TrainConfig]:
    spec = cfg["runs"][run]
    tr = copy.deepcopy(cfg["train"])
    tr.update(spec.get("train", {}))
    tr["attn_epochs"] = cfg["record"]["attn_epochs"]
    return spec["method"], dict(spec.get("model", {})), TrainConfig(**tr)


def bags_to_device(bags, device, with_grid: bool) -> dict[str, torch.Tensor]:
    out = {}
    for sid, b in bags.items():
        x = torch.from_numpy(b.feats)
        if with_grid:  # grid indices are small integers, exact in float16
            x = torch.cat([x, torch.from_numpy(grid_index(b)).half()], 1)
        out[sid] = x.to(device)
    return out


def summarise(fold_df: pd.DataFrame, oof: pd.DataFrame) -> dict:
    per_seed = []
    for seed, g in oof.groupby("seed"):
        m = slide_metrics(g.label, g.prob, g.center)
        m["seed"] = int(seed)
        m["fold_auc_mean"] = float(fold_df[fold_df.seed == seed].auc.mean())
        per_seed.append(m)
    ps = pd.DataFrame(per_seed)
    s = {"n_seeds": len(ps), "cv_auc_mean": float(ps.fold_auc_mean.mean()), "cv_auc_std_seeds": float(ps.fold_auc_mean.std(ddof=0)),
         "cv_auc_std_folds": float(fold_df.auc.std(ddof=0)),
         "train_time_s_per_fold": float(fold_df.train_time_s.mean()), "peak_mem_mb": float(fold_df.peak_mem_mb.max()),
         "n_params": int(fold_df.n_params.iloc[0])}
    for col in ps.columns:
        if col != "seed":
            s[f"oof_{col}_mean"] = float(ps[col].mean())
            s[f"oof_{col}_std"] = float(ps[col].std(ddof=0))
    ens = oof.groupby("slide_id").agg(label=("label", "first"), center=("center", "first"), prob=("prob", "mean"))
    s["oof_seed_ensemble_auc"] = float(slide_metrics(ens.label, ens.prob)["auc"])
    return s


def run_cv(cfg: dict, encoder: str, run: str, out_root: str | Path, seeds=None, device=None, bags=None,
           only_folds=None) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    method, mkw, tcfg = resolve_run(cfg, run)
    seeds = seeds if seeds is not None else cfg["seeds"]
    root = cfg["data"]["root"]
    train, test = read_tables(root)
    folds = load_or_make_folds(train, cfg["cv"]["folds_file"], cfg["cv"]["k"], cfg["cv"]["fold_seed"])
    if bags is None:
        bags = load_bags(root, encoder)
    xb = bags_to_device(bags, device, uses_grid(method))
    out = Path(out_root) / encoder / run
    (out / "models").mkdir(parents=True, exist_ok=True)
    test_ids = list(test.slide_id)
    fold_rows, oof_rows, test_rows, hist_rows = [], [], [], []
    attn_oof, attn_ep = {}, {}
    for seed in seeds:
        for f in sorted(folds.fold.unique()):
            if only_folds is not None and f not in only_folds:
                continue
            tr, va = folds[folds.fold != f], folds[folds.fold == f]
            res = train_fold(method, mkw, tcfg, xb, list(tr.slide_id), tr.label.values, list(va.slide_id),
                             va.label.values, test_ids, seed, device)
            m = slide_metrics(va.label, res["val_prob"], va.center)
            fold_rows.append({"seed": seed, "fold": int(f), **m, "train_time_s": res["train_time_s"],
                              "peak_mem_mb": res["peak_mem_mb"], "n_params": res["n_params"]})
            oof_rows += [{"seed": seed, "slide_id": s, "fold": int(f), "label": int(l), "center": int(c),
                          "n_patches": int(n), "prob": float(p)}
                         for s, l, c, n, p in zip(va.slide_id, va.label, va.center, va.n_patches, res["val_prob"])]
            test_rows += [{"seed": seed, "fold": int(f), "slide_id": s, "prob": float(p)}
                          for s, p in zip(test_ids, res["test_prob"])]
            hist_rows += [{"seed": seed, "fold": int(f), **h} for h in res["history"]]
            attn_oof.update({f"s{seed}/{k}": v for k, v in res["val_attn"].items()})
            if seed in cfg["record"]["attn_epoch_seeds"]:
                for ep, d in res["attn_hist"].items():
                    attn_ep.update({f"s{seed}/e{ep}/{k}": v for k, v in d.items()})
            if seed in cfg["record"]["checkpoint_seeds"]:
                torch.save(res["model"].state_dict(), out / "models" / f"seed{seed}_fold{f}.pt")
            print(f"[{encoder}/{run}] seed {seed} fold {f}: auc {m['auc']:.4f}  "
                  f"{res['train_time_s']:.0f}s  {res['peak_mem_mb']:.0f} MB", flush=True)
            del res
        # write after every seed so a timeout keeps the finished seeds
        fold_df, oof = pd.DataFrame(fold_rows), pd.DataFrame(oof_rows)
        fold_df.to_csv(out / "fold_metrics.csv", index=False)
        oof.to_csv(out / "oof.csv", index=False)
        pd.DataFrame(test_rows).to_csv(out / "test_pred.csv", index=False)
        pd.DataFrame(hist_rows).to_csv(out / "history.csv", index=False)
        np.savez_compressed(out / "attention_oof.npz", **attn_oof)
        if attn_ep:
            np.savez_compressed(out / "attention_epochs.npz", **attn_ep)
        summary = summarise(fold_df, oof)
        summary.update(encoder=encoder, run=run, method=method, model_kwargs=mkw, train=asdict(tcfg),
                       seeds_done=sorted(set(fold_df.seed)), device=str(device),
                       gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
        with open(out / "summary.json", "w") as fh:
            json.dump(summary, fh, indent=2)
    print(f"[{encoder}/{run}] CV AUC {summary['cv_auc_mean']:.4f} +- {summary['cv_auc_std_seeds']:.4f} (seeds), "
          f"fold std {summary['cv_auc_std_folds']:.4f}", flush=True)
    return summary
