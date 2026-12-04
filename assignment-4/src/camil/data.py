"""Competition data: slide tables, bag features from the HDF5 files, and the fixed CV folds.

Each HDF5 file holds one group per slide with
    coords   (N, 2) int32   level-0 (x, y) of the top-left corner of every 256 px / 20x patch
    features (N, 1024) float16
and the group attribute ``patch_size_level0`` (patch side in level-0 pixels), so a patch sits on the
grid cell ``coords // patch_size_level0``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ENCODER_FILES = {"resnet50": "features_resnet50.h5", "uni": "features_uni.h5"}


@dataclass
class Bag:
    slide_id: str
    feats: np.ndarray  # (N, D) float16
    coords: np.ndarray  # (N, 2) int32
    patch_size_level0: float


def read_tables(root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(root)
    train = pd.read_csv(root / "train.csv")
    test = pd.read_csv(root / "test.csv")
    return train, test


def load_bags(root: str | Path, encoder: str, slide_ids: list[str] | None = None) -> dict[str, Bag]:
    """Read every requested slide of one encoder into memory (about 6 GB for all 399 slides)."""
    path = Path(root) / ENCODER_FILES[encoder]
    bags: dict[str, Bag] = {}
    with h5py.File(path, "r") as h:
        ids = slide_ids if slide_ids is not None else sorted(h.keys())
        for sid in ids:
            g = h[sid]
            bags[sid] = Bag(sid, g["features"][()], g["coords"][()], float(g.attrs["patch_size_level0"]))
    return bags


def make_folds(train: pd.DataFrame, k: int = 5, seed: int = 0) -> pd.DataFrame:
    """Stratified K-fold on the label x center stratum. Computed once and saved; every experiment reuses it."""
    strata = train["label"].astype(str) + "_" + train["center"].astype(str)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = np.full(len(train), -1, dtype=int)
    for f, (_, va) in enumerate(skf.split(train, strata)):
        fold[va] = f
    out = train[["slide_id", "label", "center", "n_patches"]].copy()
    out["fold"] = fold
    return out


def load_or_make_folds(train: pd.DataFrame, path: str | Path, k: int = 5, seed: int = 0) -> pd.DataFrame:
    path = Path(path)
    if path.exists():
        folds = pd.read_csv(path)
        assert set(folds.slide_id) == set(train.slide_id), "fold file does not match train.csv"
        return folds
    folds = make_folds(train, k, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path, index=False)
    return folds


def grid_index(bag: Bag) -> np.ndarray:
    """Integer grid position (col, row) of each patch: coords / patch_size_level0, shifted to start at 0."""
    g = np.round(bag.coords / bag.patch_size_level0).astype(int)
    return g - g.min(0, keepdims=True)
