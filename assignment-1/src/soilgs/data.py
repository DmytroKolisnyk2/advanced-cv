import json
import os
import re
import zlib
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .metric import COLS, d_value
from .tiles import tile_photo

IMG_EXT = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def _norm_col(c):
    try:
        return f"{float(c):g}"
    except ValueError:
        return c.strip()


def load_labels(data_dir):
    files = []
    for path in data_dir.rglob("*.csv"):
        name = path.name.lower()
        if "label" in name or name == "train.csv":
            files.append(path)

    df = pd.read_csv(sorted(files)[0])
    df.columns = [_norm_col(c) for c in df.columns]
    df = df.rename(columns={df.columns[0]: "sample_id"})
    df["sample_id"] = df["sample_id"].astype(str).str.strip()
    return df[["sample_id"] + COLS].reset_index(drop=True)


def load_test_ids(data_dir):
    for name in ("test.csv", "sample_submission.csv"):
        found = list(data_dir.rglob(name))
        if found:
            ids = pd.read_csv(found[0]).iloc[:, 0]
            return ids.astype(str).str.strip().tolist()
    raise FileNotFoundError("test.csv / sample_submission.csv")


def load_ppm(data_dir):
    df = pd.read_csv(next(data_dir.rglob("ppm*.csv")))
    df.columns = [c.strip() for c in df.columns]
    return df


def _camera_col(ppm):
    return next(c for c in ppm.columns if not pd.api.types.is_numeric_dtype(ppm[c]))


def _ppm_col(ppm):
    numeric = [c for c in ppm.columns if pd.api.types.is_numeric_dtype(ppm[c])]
    for c in numeric:
        if re.search(r"ppm|px.*mm|pixel", c, re.I):
            return c
    return numeric[0]


def _key(s):
    s = s.lower()
    for umlaut, plain in (("ü", "ue"), ("ö", "oe"), ("ä", "ae"), ("ß", "ss")):
        s = s.replace(umlaut, plain)
    return re.sub(r"[^a-z0-9]", "", s)


def _strip_photo_suffix(stem):
    return re.sub(r"(\s*\(\d+\)|_\d{1,2})$", "", stem)


def index_photos(data_dir, extra_ppm=None):
    labels = load_labels(data_dir)
    test_ids = load_test_ids(data_dir)
    ppm = load_ppm(data_dir)

    cam_col = _camera_col(ppm)
    known = {_key(row[cam_col]): row for _, row in ppm.iterrows()}
    extra = {_key(name): value for name, value in (extra_ppm or {}).items()}
    cameras = sorted(set(known) | set(extra), key=len, reverse=True)

    sample_ids = {}
    for s in labels.sample_id:
        sample_ids[_key(s)] = (s, "train")
    for s in test_ids:
        sample_ids[_key(s)] = (s, "test")

    rows = []
    for path in sorted(data_dir.rglob("*")):
        if path.suffix.lower() not in IMG_EXT:
            continue

        key = _key(_strip_photo_suffix(path.stem))
        camera = next((c for c in cameras if key.startswith(c)), None)
        rest = key[len(camera):] if camera else key
        sample_id, split = sample_ids.get(rest, (None, None))

        with Image.open(path) as im:
            width, height = im.size
        if camera in known:
            row = known[camera]
            native_side = max(float(row["width"]), float(row["height"]))
            photo_ppm = float(row["ppm"]) * max(width, height) / native_side
        else:
            photo_ppm = extra.get(camera, np.nan)

        rows.append({
            "photo": path.stem,
            "path": str(path),
            "sample_id": sample_id,
            "split": split,
            "camera": camera,
            "width": width,
            "height": height,
            "ppm": photo_ppm,
        })

    df = pd.DataFrame(rows)
    bad = df[df.sample_id.isna() | df.camera.isna() | df.ppm.isna()]
    if len(bad):
        print(f"WARNING: dropping {len(bad)} photos without sample/camera/ppm: {bad.photo.head(8).tolist()}")
    return df.drop(bad.index).reset_index(drop=True)


def make_folds(labels, k, seed=0):
    d50 = d_value(labels[COLS].to_numpy(), 50)
    order = np.argsort(d50, kind="stable")
    rng = np.random.default_rng(seed)
    fold = np.empty(len(labels), int)
    for start in range(0, len(order), k):
        block = order[start:start + k]
        fold[block] = rng.permutation(k)[:len(block)]
    return pd.DataFrame({"sample_id": labels.sample_id, "fold": fold, "log10_d50": d50})


def build_cache(photos, out, tile_mm, out_px, overlap, roi, max_tiles, ppm_error=1.0, resolution=1.0):
    out.mkdir(parents=True, exist_ok=True)
    if (out / "tiles.csv").exists():
        return

    jobs = []
    for r in photos.itertuples():
        seed = zlib.crc32(r.photo.encode())
        jobs.append((r.path, r.ppm, tile_mm, out_px, overlap, roi, max_tiles, ppm_error, resolution, seed))

    workers = min(8, os.cpu_count() or 1)
    with Pool(workers) as pool:
        chunks = list(tqdm(pool.imap(_tile_job, jobs), total=len(jobs), desc=out.name))

    rows = []
    for r, tiles in zip(photos.itertuples(), chunks):
        info = {"photo": r.photo, "sample_id": r.sample_id, "split": r.split, "camera": r.camera}
        rows += [info] * len(tiles)

    np.save(out / "tiles.npy", np.concatenate(chunks))
    pd.DataFrame(rows).to_csv(out / "tiles.csv", index=False)
    meta = {
        "tile_mm": tile_mm,
        "out_px": out_px,
        "overlap": overlap,
        "roi": roi,
        "max_tiles": max_tiles,
        "ppm_error": ppm_error,
        "resolution": resolution,
    }
    (out / "meta.json").write_text(json.dumps(meta))


def _tile_job(args):
    *params, seed = args
    return tile_photo(*params, seed=seed)


def cache_name(tile_mm, ppm_error=1.0, resolution=1.0):
    name = f"tiles_{tile_mm:g}mm"
    if ppm_error != 1.0:
        name += f"_ppmerr{ppm_error:g}"
    if resolution != 1.0:
        name += f"_res{resolution:g}"
    return name
