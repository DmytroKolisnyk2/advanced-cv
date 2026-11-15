import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from alseg.config import load_config, parse_overrides
from alseg.head import train_heads
from alseg.loop import load_store
from alseg.metrics import SegMeter
from alseg.oracle import Oracle


@torch.no_grad()
def cv_miou(heads, patches, masks):
    meter = SegMeter(device=patches.device)
    logits = F.interpolate(heads.logits(patches)[:, 0], size=masks.shape[1:], mode="bilinear", align_corners=False)
    for lg, m in zip(logits, masks):
        meter.update(lg.softmax(0), m.long())
    return meter.result()["miou"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--encoders", nargs="*", default=["dinov2_s14", "dinov3_s16"])
    parser.add_argument("--sizes", nargs="*", type=int, default=[42, 336])
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--lrs", nargs="*", type=float, default=[3e-4, 1e-3, 3e-3])
    parser.add_argument("--epochs", nargs="*", type=int, default=[10, 20, 50])
    parser.add_argument("--min-steps", nargs="*", type=int, default=[500])
    parser.add_argument("--out", default="results/recipe_cv.json")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for encoder in args.encoders:
        store = load_store(cfg, encoder, device)
        rng = np.random.default_rng(12345)
        for size in args.sizes:
            subset = rng.choice(len(store.pool_patches), size=size, replace=False)
            masks = Oracle(store.pool_masks).query(subset)
            patches = store.pool_patches[torch.as_tensor(subset, device=device)]
            fold = torch.as_tensor(np.arange(size) % args.folds, device=device)
            for lr, epochs, min_steps in itertools.product(args.lrs, args.epochs, args.min_steps):
                c = {**cfg, "head": {**cfg["head"], "lr": lr, "epochs": epochs, "min_steps": min_steps}}
                t0 = time.time()
                scores = []
                for f in range(args.folds):
                    tr, te = fold != f, fold == f
                    heads = train_heads(patches[tr], masks[tr], c, seed=f, stats=store.stats)
                    scores.append(cv_miou(heads, patches[te], masks[te]))
                row = {"encoder": encoder, "size": size, "lr": lr, "epochs": epochs, "min_steps": min_steps,
                       "cv_miou": float(np.mean(scores)), "cv_std": float(np.std(scores)),
                       "seconds_per_fold": (time.time() - t0) / args.folds}
                results.append(row)
                print(json.dumps(row), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
