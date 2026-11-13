import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.data import cache_name
from soilgs.dino import dino_adapt
from soilgs.frozen import extract, ridge_fit_predict, run_frozen, sample_means
from soilgs.metric import COLS, emd
from soilgs.train import DEVICE, TileStore, run_experiment

_STORES = {}


def store(cache_dir, photos=None):
    key = str(cache_dir)
    if key not in _STORES:
        _STORES[key] = TileStore(cache_dir, DEVICE, photos)
    return _STORES[key]


def stores_for(conf, tile_mm):
    cache = ROOT / conf["data"]["cache"]
    main_dir = cache / cache_name(tile_mm)
    if str(main_dir) not in _STORES:
        _STORES.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    out = {"main": store(main_dir)}
    if tile_mm == conf["data"]["tile_mm"]:
        rb = conf["robustness"]
        for err in rb["ppm_error"]:
            out[f"ppm_error_{err:g}"] = store(cache / cache_name(tile_mm, ppm_error=err))
        for r in rb["resolution"]:
            out[f"resolution_{r:g}"] = store(cache / cache_name(tile_mm, resolution=r))
        out["scale_ref"] = store(cache / (cache_name(tile_mm) + "_ref"))
    return out


def dino_probe(labels, folds, st):
    targets = labels.set_index("sample_id")[COLS]
    train_idx = st.index[st.index.split == "train"]

    def probe(backbone):
        keep = (st.index.split == "train").to_numpy()
        sub = TileStore.__new__(TileStore)
        sub.index = train_idx.reset_index(drop=True)
        sub.x = st.x[torch.from_numpy(np.where(keep)[0]).to(st.x.device)]
        feats = sample_means(sub.index, extract(backbone, sub)["cls+patch"])

        errors = []
        for k in sorted(folds.fold.unique()):
            va = folds.sample_id[folds.fold == k].tolist()
            tr = folds.sample_id[folds.fold != k].tolist()
            (pred,), _ = ridge_fit_predict(feats.loc[tr].to_numpy(), targets.loc[tr].to_numpy(),
                                           [feats.loc[va].to_numpy()])
            errors.append(emd(targets.loc[va].to_numpy(), pred).mean())
        backbone.train()
        return {"probe_ridge_cv": float(np.mean(errors))}

    return probe


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default="")
    parser.add_argument("--family", default="")
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    conf = yaml.safe_load((ROOT / "config.yaml").read_text())
    labels = pd.read_csv(ROOT / "results/data/labels.csv")
    labels.columns = ["sample_id"] + COLS
    folds = pd.read_csv(ROOT / "results/data/folds.csv")
    out_root = ROOT / "results/exps"
    ckpt_root = ROOT / "checkpoints"

    only = args.only.split(",")
    names = []
    for name, exp in conf["experiments"].items():
        if args.all or name in only or (args.family and exp["family"] == args.family):
            names.append(name)

    for name in names:
        cfg = {**conf["defaults"], **conf["experiments"][name]}
        cfg.setdefault("tile_mm", conf["data"]["tile_mm"])
        print(f"=== {name}", flush=True)
        try:
            kind = cfg.get("type", "train")
            if cfg.get("init_ckpt"):
                cfg["init_ckpt"] = str(ROOT / cfg["init_ckpt"])
            stores = stores_for(conf, cfg["tile_mm"])

            if kind == "frozen":
                results = run_frozen(name.removeprefix("frz_"), cfg, stores, labels, folds, out_root,
                                     ROOT / "cache/features")
                for m in results:
                    print(f"  {m['name']:40s} CV {m['cv_mean']:.3f} +- {m['cv_std']:.3f}", flush=True)
                continue

            if kind == "dino":
                if not (ckpt_root / name / "backbone.pt").exists():
                    probe = dino_probe(labels, folds, stores["main"])
                    info = dino_adapt(cfg, stores["main"], ckpt_root / name, probe)
                    (out_root / name).mkdir(parents=True, exist_ok=True)
                    (out_root / name / "dino_log.json").write_text(json.dumps(info, indent=1))
                continue

            m = run_experiment(name, cfg, stores, labels, folds, out_root, ckpt_root)
            print(f"  CV {m['cv_mean']:.3f} +- {m['cv_std']:.3f}  ({m['gpu_hours'] * 60:.1f} min, "
                  f"{m['peak_mem_gb']} GB)", flush=True)
        except Exception:
            traceback.print_exc()
            print(f"!!! FAILED {name}", flush=True)


if __name__ == "__main__":
    main()
