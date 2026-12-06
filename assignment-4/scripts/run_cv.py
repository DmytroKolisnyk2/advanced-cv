"""Run CV for one encoder and one or more runs from config.yaml.

    python scripts/run_cv.py --encoder uni --runs abmil transmil [--seeds 0 1 2] [--out results/runs]
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from camil.data import load_bags  # noqa: E402
from camil.runner import load_config, run_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--encoder", required=True, choices=["resnet50", "uni"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--out", default="results/runs")
    ap.add_argument("--device", default=None)
    ap.add_argument("--folds-file", default=None, help="other fold assignment, e.g. results/folds_loco.csv")
    ap.add_argument("--folds", nargs="+", type=int, default=None, help="only these folds (timing checks)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.folds_file:  # must exist: a missing file would silently become a new stratified split
        if not Path(a.folds_file).exists():
            raise SystemExit(f"fold file {a.folds_file} not found")
        cfg["cv"]["folds_file"] = a.folds_file
    device = torch.device(a.device) if a.device else None
    t = time.time()
    bags = load_bags(cfg["data"]["root"], a.encoder)
    print(f"loaded {len(bags)} {a.encoder} bags in {time.time() - t:.0f}s", flush=True)
    for run in a.runs:
        run_cv(cfg, a.encoder, run, a.out, a.seeds, device, bags, a.folds)


if __name__ == "__main__":
    main()
