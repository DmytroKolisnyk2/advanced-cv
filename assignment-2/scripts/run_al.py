import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from alseg.config import load_config, parse_overrides
from alseg.loop import load_store, run_al, run_full


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--encoders", nargs="*")
    parser.add_argument("--methods", nargs="*")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--out", default="results/runs")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-full", action="store_true", help="do not train the full-data upper bound")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    seeds = args.seeds if args.seeds is not None else cfg["al"]["seeds"]
    methods = args.methods or cfg["al"]["methods"]
    for encoder in args.encoders or list(cfg["encoders"]):
        t0 = time.time()
        store = load_store(cfg, encoder, device)
        print(f"loaded {encoder} in {time.time() - t0:.1f}s: pool {tuple(store.pool_patches.shape)}, "
              f"val {tuple(store.val_patches.shape)}", flush=True)
        out = Path(args.out) / encoder
        out.mkdir(parents=True, exist_ok=True)
        for seed in seeds:
            full_csv = out / f"full_s{seed}.csv"
            if not args.skip_full and (args.force or not full_csv.exists()):
                row = run_full(store, cfg, seed)
                pd.DataFrame([row]).to_csv(full_csv, index=False)
                print(f"{encoder} full s{seed} miou={row['miou']:.4f}", flush=True)
            for method in methods:
                csv = out / f"{method}_s{seed}.csv"
                if csv.exists() and not args.force:
                    continue
                t0 = time.time()
                rows, picked, oracle_log, scores = run_al(store, cfg, method, seed,
                                                          log=lambda m: print(m, flush=True))
                pd.DataFrame(rows).to_csv(csv, index=False)
                (out / f"{method}_s{seed}.json").write_text(json.dumps({"selected": picked, "oracle_log": oracle_log}))
                if scores:
                    np.savez_compressed(out / f"{method}_s{seed}_scores.npz",
                                        **{f"r{r}_{k}": v for r, d in scores.items() for k, v in d.items()})
                print(f"done {encoder} {method} s{seed} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
