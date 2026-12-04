"""Export patch grid positions of every slide (coords / patch_size_level0) for heat-maps:
results/cache/grid.npz with one int16 (N, 2) array per slide (identical for both encoders; checked)."""
import os
import sys
from pathlib import Path

import h5py
import numpy as np

root = Path(os.environ.get("CAMIL_DATA", "data"))
out = {}
with h5py.File(root / "features_resnet50.h5", "r") as a, h5py.File(root / "features_uni.h5", "r") as b:
    for sid in a.keys():
        ca, cb = a[sid]["coords"][()], b[sid]["coords"][()]
        assert np.array_equal(ca, cb), sid
        g = np.round(ca / float(a[sid].attrs["patch_size_level0"])).astype(np.int32)
        out[sid] = (g - g.min(0)).astype(np.int16)
Path("results/cache").mkdir(parents=True, exist_ok=True)
np.savez_compressed("results/cache/grid.npz", **out)
print("grid exported", len(out), file=sys.stderr)
