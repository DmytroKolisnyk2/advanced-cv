import argparse
import io
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image

from ownvlm.config import data_root, load_config

SPLIT_FILES = {"train": "train", "val": "validation", "testA": "test", "testB": "testB"}


def to_array(raw, size):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    return np.asarray(image.resize((size, size), Image.BILINEAR))


def open_store(path, n, size):
    path.parent.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(n, size, size, 3))


def prepare_flickr(cfg, root):
    out = root / "flickr30k"
    if (out / "done").exists():
        return
    repo, size = cfg["data"]["flickr_repo"], cfg["data"]["image_size"]
    meta = pd.read_csv(hf_hub_download(repo, "flickr_annotations_30k.csv", repo_type="dataset"))
    meta["captions"] = meta["raw"].map(json.loads)
    if cfg["data"]["debug_n"]:
        meta = meta.groupby("split").head(cfg["data"]["debug_n"])
    meta = meta.reset_index(drop=True)
    meta["row"] = np.arange(len(meta))
    archive = zipfile.ZipFile(hf_hub_download(repo, "flickr30k-images.zip", repo_type="dataset"))
    members = {Path(name).name: name for name in archive.namelist() if name.lower().endswith(".jpg")}
    store = open_store(out / "images.npy", len(meta), size)
    t0 = time.time()
    with ThreadPoolExecutor(16) as pool:
        raws = (archive.read(members[name]) for name in meta["filename"])
        for row, array in enumerate(pool.map(lambda raw: to_array(raw, size), raws)):
            store[row] = array
            if row % 5000 == 0:
                print(f"flickr {row}/{len(meta)} {time.time() - t0:.0f}s", flush=True)
    store.flush()
    meta[["row", "filename", "split", "captions"]].to_parquet(out / "meta.parquet")
    (out / "done").write_text(json.dumps({"images": len(meta), "split": meta["split"].value_counts().to_dict()}))


def refcoco_table(cfg):
    repo = cfg["data"]["refcoco_repo"]
    files = [name for name in list_repo_files(repo, repo_type="dataset") if name.endswith(".parquet")]
    frames = []
    for split, prefix in SPLIT_FILES.items():
        name = next(f for f in files if Path(f).name.startswith(prefix + "-"))
        frame = pd.read_parquet(hf_hub_download(repo, name, repo_type="dataset"))
        assert set(frame["split"]) == {split}, (split, set(frame["split"]))
        info = frame["raw_image_info"].map(json.loads)
        frames.append(pd.DataFrame({
            "split": split,
            "ref_id": frame["ref_id"],
            "ann_id": frame["ann_id"],
            "image_id": frame["image_id"],
            "category_id": frame["category_id"],
            "file_name": info.map(lambda d: d["file_name"]),
            "width": info.map(lambda d: d["width"]),
            "height": info.map(lambda d: d["height"]),
            "box": frame["bbox"].map(lambda b: [float(v) for v in b]),
            "phrases": frame["sentences"].map(lambda sents: [s["sent"] for s in sents]),
            "sent_ids": frame["sent_ids"].map(list),
        }))
    return pd.concat(frames, ignore_index=True)


def same_category_counts(cfg, refs, cache):
    path = cache / "annotations_trainval2014.zip"
    if not path.exists():
        with requests.get(cfg["data"]["coco_instances_url"], stream=True, timeout=120) as response:
            response.raise_for_status()
            with open(path, "wb") as f:
                for chunk in response.iter_content(1 << 22):
                    f.write(chunk)
    with zipfile.ZipFile(path) as archive:
        instances = json.load(archive.open("annotations/instances_train2014.json"))
    wanted = set(refs["image_id"])
    counts = {}
    for ann in instances["annotations"]:
        if ann["image_id"] in wanted and not ann["iscrowd"]:
            key = (ann["image_id"], ann["category_id"])
            counts[key] = counts.get(key, 0) + 1
    names = {c["id"]: c["name"] for c in instances["categories"]}
    return counts, names


def fetch(url, tries=5):
    for attempt in range(tries):
        try:
            response = requests.get(url, timeout=60)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def prepare_refcoco(cfg, root, tables_only=False):
    out = root / "refcoco"
    if (out / "done").exists():
        return
    out.mkdir(parents=True, exist_ok=True)
    size = cfg["data"]["image_size"]
    refs = refcoco_table(cfg)
    if cfg["data"]["debug_n"]:
        keep = refs.drop_duplicates("image_id").groupby("split").head(cfg["data"]["debug_n"])["image_id"]
        refs = refs[refs["image_id"].isin(keep)].reset_index(drop=True)
    images = refs.drop_duplicates("image_id")[["image_id", "file_name", "split", "width", "height"]].reset_index(drop=True)
    assert images.groupby("image_id")["split"].nunique().max() == 1
    images["row"] = np.arange(len(images))
    refs["row"] = refs["image_id"].map(dict(zip(images["image_id"], images["row"])))

    counts, names = same_category_counts(cfg, refs, out)
    refs["n_same"] = [counts.get((i, c), 1) for i, c in zip(refs["image_id"], refs["category_id"])]
    refs["category"] = refs["category_id"].map(names)

    captions = pd.read_parquet(hf_hub_download(cfg["data"]["coco_captions_repo"], "coco.parquet", repo_type="dataset"))
    captions = captions.set_index("cocoid").loc[images["image_id"], "sentences"]
    images["captions"] = [list(c) for c in captions]

    refs.to_parquet(out / "refs.parquet")
    images.to_parquet(out / "images.parquet")
    if tables_only:
        return
    store = open_store(root / "coco" / "images.npy", len(images), size)
    template = cfg["data"]["coco_image_url"]
    t0 = time.time()
    with ThreadPoolExecutor(48) as pool:
        jobs = pool.map(lambda name: to_array(fetch(template.format(name=name)), size), images["file_name"])
        for row, array in enumerate(jobs):
            store[row] = array
            if row % 2000 == 0:
                print(f"coco {row}/{len(images)} {time.time() - t0:.0f}s", flush=True)
    store.flush()
    stats = {split: {"images": int(group["image_id"].nunique()), "objects": len(group),
                     "phrases": int(group["phrases"].map(len).sum())} for split, group in refs.groupby("split")}
    (out / "done").write_text(json.dumps(stats))
    print(json.dumps(stats), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--only", choices=["flickr", "refcoco"])
    parser.add_argument("--tables-only", action="store_true", help="RefCOCO annotation tables without the images")
    args = parser.parse_args()
    cfg = load_config(overrides=args.set)
    root = data_root(cfg)
    if args.only != "refcoco":
        prepare_flickr(cfg, root)
    if args.only != "flickr":
        prepare_refcoco(cfg, root, args.tables_only)


if __name__ == "__main__":
    main()
