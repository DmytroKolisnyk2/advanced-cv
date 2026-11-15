import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from alseg.config import load_config, parse_overrides
from alseg.encoders import encode, load_encoder, preprocess
from alseg.voc import VOC


class Images(Dataset):
    def __init__(self, voc, ids, img_size):
        self.voc, self.ids, self.img_size = voc, ids, img_size

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return preprocess(self.voc.image(self.ids[i]), self.img_size)


def cache_masks(cfg, voc, ids, out):
    out.mkdir(parents=True, exist_ok=True)
    s = cfg["data"]["label_size"]
    train_path = out / f"train_{s}.npy"
    if not train_path.exists():
        masks = np.stack([
            np.array(Image.fromarray(voc.mask(i)).resize((s, s), resample=Image.NEAREST)) for i in ids["train"]
        ])
        np.save(train_path, masks)
    val_path = out / "val_full.npz"
    if not val_path.exists():
        masks = [voc.mask(i) for i in ids["val"]]
        shapes = np.array([m.shape for m in masks])
        np.savez(val_path, flat=np.concatenate([m.ravel() for m in masks]), shapes=shapes)


def extract(cfg, name, voc, ids, device, batch):
    spec = cfg["encoders"][name]
    out = Path(cfg["data"]["cache"]) / name
    if (out / "meta.json").exists():
        print(f"{name}: cached")
        return
    out.mkdir(parents=True, exist_ok=True)
    img_size = cfg["data"]["img_size"]
    model, prefix = load_encoder(spec, img_size)
    model.to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    meta = {"timm": spec["timm"], "patch": spec["patch"], "img_size": img_size, "prefix_tokens": prefix,
            "params_m": sum(p.numel() for p in model.parameters()) / 1e6}
    for split in ("train", "val"):
        loader = DataLoader(Images(voc, ids[split], img_size), batch_size=batch, num_workers=8)
        cls_all, patches_all = [], []
        t0 = time.time()
        for x in loader:
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                cls, patches = encode(model, prefix, x.to(device), spec["patch"])
            cls_all.append(cls.float().cpu())
            patches_all.append(patches.half().cpu())
        if device.type == "cuda":
            torch.cuda.synchronize()
        meta[f"{split}_seconds"] = time.time() - t0
        meta[f"{split}_images"] = len(ids[split])
        patches = torch.cat(patches_all).numpy()
        np.save(out / f"{split}_patches.npy", patches)
        np.save(out / f"{split}_cls.npy", torch.cat(cls_all).numpy())
        meta["grid"] = list(patches.shape[1:3])
        meta["dim"] = int(patches.shape[3])
        meta[f"{split}_cache_gb"] = patches.nbytes / 1e9
    meta["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None
    meta["images_per_s"] = (meta["train_images"] + meta["val_images"]) / (meta["train_seconds"] + meta["val_seconds"])
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(name, json.dumps(meta))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--encoders", nargs="*")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    voc = VOC(cfg["data"]["root"])
    ids = {s: voc.ids(s) for s in ("train", "val")}
    if cfg["data"]["debug_n"]:
        ids = {s: v[: cfg["data"]["debug_n"]] for s, v in ids.items()}
    cache = Path(cfg["data"]["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    for s, v in ids.items():
        (cache / f"ids_{s}.txt").write_text("\n".join(v))
    cache_masks(cfg, voc, ids, cache / "masks")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in args.encoders or cfg["encoders"]:
        extract(cfg, name, voc, ids, device, args.batch)


if __name__ == "__main__":
    main()
