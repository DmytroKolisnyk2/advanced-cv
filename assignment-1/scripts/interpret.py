import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.metric import COLS, LOG_D, d_value
from soilgs.models import add_lora, build_model
from soilgs.tiles import load_calibrated
from soilgs.train import DEVICE, normalize

EXPS = ROOT / "results/exps"
BIN_CENTRES = torch.tensor(
    np.concatenate([[LOG_D[0] - 0.25], (LOG_D[:-1] + LOG_D[1:]) / 2]),
    dtype=torch.float32,
)


def load_fold0(name):
    cfg = json.loads((EXPS / name / "config.json").read_text())
    cfg["pretrained"] = False
    if cfg.get("init_ckpt"):
        cfg["init_ckpt"] = None
    model = build_model(cfg)
    if cfg.get("mode") == "lora":
        add_lora(model, cfg.get("lora_r", 8), cfg.get("lora_alpha", 16))
    state = torch.load(ROOT / "checkpoints" / f"{name}_fold0.pt", map_location="cpu")
    model.load_state_dict(state)
    return model.to(DEVICE).eval()


def coarseness(logits):
    return (logits.float().softmax(-1) * BIN_CENTRES.to(logits.device)).sum(-1)


def grad_cam(model, x):
    fmap = model.forward_features(x)
    channels_last = (fmap.ndim == 4 and fmap.shape[-1] == model.num_features
                     and fmap.shape[1] != model.num_features)
    if channels_last:
        fmap = fmap.permute(0, 3, 1, 2)
    fmap.retain_grad()
    out = model.forward_head(fmap.permute(0, 2, 3, 1) if channels_last else fmap)
    coarseness(out).sum().backward()

    weights = fmap.grad.mean((2, 3), keepdim=True)
    cam = F.relu((weights * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam / (cam.amax((1, 2), keepdim=True) + 1e-8)
    return cam.detach().cpu().numpy()


def rollout(model, x):
    maps = []

    def save_attention(module, inputs, output):
        maps.append(inputs[0].float().mean(1))

    hooks = []
    for block in model.blocks:
        block.attn.fused_attn = False
        hooks.append(block.attn.attn_drop.register_forward_hook(save_attention))
    with torch.no_grad():
        model(x)
    for hook in hooks:
        hook.remove()

    n = maps[0].shape[-1]
    eye = torch.eye(n, device=x.device)
    result = eye.expand(len(x), n, n)
    for attn in maps:
        attn = attn + eye
        result = (attn / attn.sum(-1, keepdim=True)) @ result

    n_prefix = getattr(model, "num_prefix_tokens", 1)
    cls = result[:, 0, n_prefix:]
    side = int(cls.shape[-1] ** 0.5)
    cam = cls.reshape(len(x), 1, side, side)
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam = cam - cam.amin((1, 2), keepdim=True)
    return (cam / (cam.amax((1, 2), keepdim=True) + 1e-8)).cpu().numpy()


def explain(model, tiles, img):
    x = torch.from_numpy(tiles).permute(0, 3, 1, 2).float().div(255).to(DEVICE)
    if img and img != x.shape[-1]:
        x = F.interpolate(x, size=(img, img), mode="bilinear", antialias=True)
    x = normalize(x)

    plain_vit = ((hasattr(model, "blocks") and hasattr(model, "cls_token"))
                 or type(model).__name__ in ("TinyViT", "Eva"))
    if plain_vit:
        maps = rollout(model, x)
    else:
        maps = grad_cam(model, x)

    with torch.no_grad():
        curve = (100 * torch.cumsum(model(x).float().softmax(-1), -1)).mean(0).cpu().numpy()
    if maps.shape[-1] != tiles.shape[1]:
        maps = F.interpolate(torch.from_numpy(maps)[:, None], size=tiles.shape[1:3], mode="bilinear")[:, 0].numpy()
    return maps, curve


def main():
    conf = yaml.safe_load((ROOT / "config.yaml").read_text())
    tile_mm = conf["data"]["tile_mm"]
    px = conf["data"]["out_px"]

    def config_of(name):
        return json.loads((EXPS / name / "config.json").read_text())

    metrics = [json.loads(p.read_text()) for p in EXPS.glob("*/metrics.json")]
    trained = []
    for m in metrics:
        has_ckpt = (ROOT / "checkpoints" / f"{m['name']}_fold0.pt").exists()
        if has_ckpt and config_of(m["name"]).get("tile_mm", tile_mm) == tile_mm:
            trained.append(m)

    best = {}
    for fam in ("cnn", "vit", "ssl"):
        cands = [m for m in trained if m.get("family") == fam]
        if cands:
            best[fam] = min(cands, key=lambda m: m["cv_mean"])["name"]
    print("maps for", best)

    labels = pd.read_csv(ROOT / "results/data/labels.csv")
    labels.columns = ["sample_id"] + COLS
    folds = pd.read_csv(ROOT / "results/data/folds.csv")
    photos = pd.read_csv(ROOT / "results/data/photos_index.csv")

    val = folds.sample_id[folds.fold == 0].tolist()
    ref = json.loads((EXPS / best["cnn"] / "metrics.json").read_text())["per_sample"]
    order = sorted(val, key=lambda s: ref[s])
    chosen = [order[0], order[len(order) // 2], order[-1]]
    models = {fam: load_fold0(name) for fam, name in best.items()}
    imgs = {fam: config_of(name).get("img") for fam, name in best.items()}

    n_cols = 1 + len(models)
    fig, axes = plt.subplots(len(chosen), n_cols, figsize=(4 * n_cols, 4 * len(chosen)))
    axes = np.atleast_2d(axes)
    record = []
    for row, sid in enumerate(chosen):
        photo = photos[photos.sample_id == sid].iloc[0]
        img = load_calibrated(photo.path, photo.ppm, px / tile_mm)
        h, w = img.shape[:2]
        n = 3 if min(h, w) >= 3 * px else 1
        size = n * px
        y0 = h // 2 - size // 2
        x0 = w // 2 - size // 2
        region = img[y0:y0 + size, x0:x0 + size]
        tiles = np.stack([region[i * px:(i + 1) * px, j * px:(j + 1) * px] for i in range(n) for j in range(n)])
        true = labels.set_index("sample_id").loc[sid, COLS].to_numpy(float)
        true_d50 = 10 ** d_value(true, 50)[0]

        axes[row, 0].imshow(region)
        axes[row, 0].set_title(f"{sid} ({photo.camera})\ntrue D50={true_d50:.3g} mm, {n * tile_mm:g} mm wide",
                               fontsize=9)

        for col, (fam, model) in enumerate(models.items(), start=1):
            maps, curve = explain(model, tiles, imgs[fam])
            full = np.block([[maps[i * n + j] for j in range(n)] for i in range(n)])
            pred_d50 = 10 ** d_value(curve, 50)[0]
            kind = "rollout" if type(model).__name__ in ("VisionTransformer", "TinyViT", "Eva") else "Grad-CAM"

            axes[row, col].imshow(region)
            axes[row, col].imshow(full, cmap="jet", alpha=0.45)
            axes[row, col].set_title(f"{fam}: {best[fam]}\n{kind}, pred D50={pred_d50:.3g} mm", fontsize=9)

            centre = full[size // 4: 3 * size // 4, size // 4: 3 * size // 4]
            record.append({
                "sample_id": sid,
                "family": fam,
                "model": best[fam],
                "pred_d50_mm": float(pred_d50),
                "true_d50_mm": float(true_d50),
                "map_centre_vs_border": float(centre.mean() / (full.mean() + 1e-8)),
            })

        for ax in axes[row]:
            ax.axis("off")

    out = ROOT / "results/figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / "interpretation_maps.png", dpi=110)
    pd.DataFrame(record).to_csv(ROOT / "results/interpretation.csv", index=False)
    print(pd.DataFrame(record))


if __name__ == "__main__":
    main()
