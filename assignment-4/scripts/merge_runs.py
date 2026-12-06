"""Merge one run that was split by seed over several notebooks into a single run directory.

    python scripts/merge_runs.py resnet50/ours results/runs_cpu_s0 results/runs_cpu_s1 results/runs_cpu_s2 --out results/runs

CSV files are concatenated, attention archives merged (their keys start with the seed), fold models copied, and
summary.json is recomputed from the merged per-fold metrics and OOF predictions exactly as run_cv does it.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from camil.runner import summarise  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="<encoder>/<run>")
    ap.add_argument("parts", nargs="+", help="output roots that each hold <encoder>/<run>")
    ap.add_argument("--out", default="results/runs")
    a = ap.parse_args()
    dirs = [Path(p) / a.run for p in a.parts if (Path(p) / a.run / "summary.json").exists()]
    out = Path(a.out) / a.run
    (out / "models").mkdir(parents=True, exist_ok=True)
    for name in ("fold_metrics.csv", "oof.csv", "test_pred.csv", "history.csv"):
        pd.concat([pd.read_csv(d / name) for d in dirs]).sort_values(["seed"], kind="stable").to_csv(out / name, index=False)
    for name in ("attention_oof.npz", "attention_epochs.npz"):
        merged = {}
        for d in dirs:
            if (d / name).exists():
                merged.update(dict(np.load(d / name)))
        if merged:
            np.savez_compressed(out / name, **merged)
    for d in dirs:
        for m in (d / "models").glob("*.pt"):
            shutil.copy2(m, out / "models" / m.name)
    fold_df, oof = pd.read_csv(out / "fold_metrics.csv"), pd.read_csv(out / "oof.csv")
    meta = json.load(open(dirs[0] / "summary.json"))
    s = summarise(fold_df, oof)
    s.update({k: meta[k] for k in ("encoder", "run", "method", "model_kwargs", "train", "device", "gpu") if k in meta},
             seeds_done=sorted(int(x) for x in set(fold_df.seed)), merged_from=[str(d) for d in dirs])
    json.dump(s, open(out / "summary.json", "w"), indent=2)
    print(f"[{a.run}] merged {len(dirs)} parts, seeds {s['seeds_done']}: CV AUC {s['cv_auc_mean']:.4f} "
          f"+- {s['cv_auc_std_seeds']:.4f} (seeds), fold std {s['cv_auc_std_folds']:.4f}")


if __name__ == "__main__":
    main()
