"""Per-slide summaries of the bag features, used by the EDA and the pooling baselines (runs on Kaggle, where the
HDF5 files are). Writes results/cache/pooled_<encoder>.npz with
    slide_ids, n_patches, mean, max, std            (399 x 1024 each, float32)
    sample                                          64 random patches per slide (399 x 64 x 1024, float16)
    extent                                          grid width / height of every slide in patches
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from camil.data import ENCODER_FILES  # noqa: E402

root = Path(os.environ.get("CAMIL_DATA", "data"))
out = Path("results/cache")
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
for enc, fname in ENCODER_FILES.items():
    ids, n, mean, mx, std, sample, extent, psize = [], [], [], [], [], [], [], []
    with h5py.File(root / fname, "r") as h:
        for sid in sorted(h.keys()):
            g = h[sid]
            f = g["features"][()].astype(np.float32)
            c = g["coords"][()]
            ps = float(g.attrs["patch_size_level0"])
            ids.append(sid)
            n.append(len(f))
            mean.append(f.mean(0))
            mx.append(f.max(0))
            std.append(f.std(0))
            sample.append(f[rng.choice(len(f), 64, replace=len(f) < 64)].astype(np.float16))
            gi = np.round(c / ps)
            extent.append(gi.max(0) - gi.min(0) + 1)
            psize.append(ps)
    np.savez_compressed(out / f"pooled_{enc}.npz", slide_ids=np.array(ids), n_patches=np.array(n), mean=np.array(mean),
                        max=np.array(mx), std=np.array(std), sample=np.array(sample), extent=np.array(extent),
                        patch_size_level0=np.array(psize))
    print(enc, "done", len(ids), flush=True)
