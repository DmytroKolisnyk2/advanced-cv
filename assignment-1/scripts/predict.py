import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.metric import COLS, make_valid
from soilgs.models import add_lora, build_model, logits_to_curve
from soilgs.tiles import tile_photo
from soilgs.train import DEVICE, normalize


@torch.no_grad()
def predict(photos, ppm, exps):
    d = yaml.safe_load((ROOT / "config.yaml").read_text())["data"]
    curves = []
    for name in exps:
        cfg = json.loads((ROOT / "results/exps" / name / "config.json").read_text())
        tile_mm = cfg.get("tile_mm", d["tile_mm"])
        tiles = []
        for path, photo_ppm in zip(photos, ppm):
            tiles.append(tile_photo(path, photo_ppm, tile_mm, d["out_px"], d["overlap"], d["roi"], d["max_tiles"]))
        cfg.update(pretrained=False, init_ckpt=None)
        img = cfg.get("img")

        for ckpt in sorted((ROOT / "checkpoints").glob(f"{name}_fold*.pt")):
            model = build_model(cfg)
            if cfg.get("mode") == "lora":
                add_lora(model, cfg.get("lora_r", 8), cfg.get("lora_alpha", 16))
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            model.to(DEVICE).eval()

            per_photo = []
            for photo_tiles in tiles:
                x = torch.from_numpy(photo_tiles).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
                if img and img != x.shape[-1]:
                    x = F.interpolate(x, size=(img, img), mode="bilinear", antialias=True)
                per_photo.append(logits_to_curve(model(normalize(x))).mean(0).cpu().numpy())
            curves.append(np.mean(per_photo, 0))

    return make_valid(np.mean(curves, 0))[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("photos", nargs="+")
    parser.add_argument("--ppm", type=float, nargs="+", required=True, help="pixels per mm (one value or one per photo)")
    parser.add_argument("--exps", required=True)
    args = parser.parse_args()

    ppm = args.ppm * len(args.photos) if len(args.ppm) == 1 else args.ppm
    curve = predict(args.photos, ppm, args.exps.split(","))
    print(",".join(COLS))
    print(",".join(f"{v:.2f}" for v in curve))


if __name__ == "__main__":
    main()
