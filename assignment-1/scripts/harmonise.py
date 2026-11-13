import io
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.data import build_cache, cache_name
from soilgs.frozen import extract, knn_fit_predict, ridge_fit_predict, sample_means
from soilgs.metric import COLS, emd
from soilgs.models import add_lora, build_model
from soilgs.train import DEVICE, TileStore, aggregate, predict_tiles

Image.MAX_IMAGE_PIXELS = None

EXPS = ROOT / "results/exps"
TRAINED = ["ssl_dinov3_s_ft", "vit_scratch", "cnn_r18_bs8_grouped_frozenbn"]
FROZEN = {
    "dinov3_s_knn_clspatch": ("vit_small_patch16_dinov3.lvd1689m", None, "dinov3_s", "knn", "cls+patch"),
    "dinov2_s_da_ridge_block4": ("vit_small_patch14_dinov2.lvd142m", "checkpoints/da_dinov2_s/backbone.pt",
                                 "dinov2_s_da", "ridge", "block4"),
}
ENSEMBLE = TRAINED + list(FROZEN)
MESSENGER_CAMERAS = ["motorolaedge", "samsunga52"]

JPEG_LUMA = np.array([
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
], float)


def jpeg_quality(path):
    with Image.open(path) as im:
        if not hasattr(im, "quantization"):
            return 95
        table = np.array(sorted(im.quantization[0]), float)

    best, best_err = 95, 1e18
    for quality in range(10, 101):
        scale = 5000 / quality if quality < 50 else 200 - 2 * quality
        scaled = np.clip(np.floor((JPEG_LUMA * scale + 50) / 100), 1, 255)
        err = np.abs(np.sort(scaled) - table).sum()
        if err < best_err:
            best, best_err = quality, err
    return best


def messenger(src, dst, long_side, quality):
    im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
    ratio = long_side / max(im.size)
    im = im.resize((round(im.size[0] * ratio), round(im.size[1] * ratio)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    dst.write_bytes(buf.getvalue())
    return ratio


def sharpness(store, ids):
    x = store.batch(ids[:2000]).mean(1, keepdim=True)
    kernel = torch.tensor([[[[0, 1, 0], [1, -4, 1], [0, 1, 0]]]], dtype=x.dtype, device=x.device)
    lap = torch.nn.functional.conv2d(x, kernel)
    return float(lap.abs().mean())


def load_trained(name, fold):
    cfg = json.loads((EXPS / name / "config.json").read_text())
    cfg.update(pretrained=False, init_ckpt=None)
    model = build_model(cfg)
    if cfg.get("mode") == "lora":
        add_lora(model, cfg.get("lora_r", 8), cfg.get("lora_alpha", 16))
    state = torch.load(ROOT / "checkpoints" / f"{name}_fold{fold}.pt", map_location="cpu")
    model.load_state_dict(state)
    return model.to(DEVICE).eval(), cfg


def write_exp(name, test, extra):
    src = EXPS / name
    out = EXPS / f"{name}_tth"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "oof.csv", out / "oof.csv")
    if (src / "config.json").exists():
        shutil.copy(src / "config.json", out / "config.json")

    metrics = json.loads((src / "metrics.json").read_text())
    metrics.update(name=f"{name}_tth", test_time="messenger harmonisation of test photos", **extra)
    test = test.groupby("sample_id", as_index=False)[COLS].mean()
    test[COLS[-1]] = 100.0
    test.to_csv(out / "test.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))


def main():
    conf = yaml.safe_load((ROOT / "config.yaml").read_text())
    d = conf["data"]
    photos = pd.read_csv(ROOT / "results/data/photos_index.csv")
    labels = pd.read_csv(ROOT / "results/data/labels.csv")
    labels.columns = ["sample_id"] + COLS
    folds = pd.read_csv(ROOT / "results/data/folds.csv")
    fold_of = dict(zip(folds.sample_id, folds.fold))
    n_folds = int(folds.fold.max()) + 1

    train = photos[photos.split == "train"]
    compressed = train[train.camera.isin(MESSENGER_CAMERAS)]
    long_side = int(np.median(np.maximum(compressed.width, compressed.height)))
    qualities = {}
    for cam, group in compressed.groupby("camera"):
        qualities[cam] = int(np.median([jpeg_quality(p) for p in group.path.head(10)]))
    quality = int(np.median(list(qualities.values())))
    print("training path:", long_side, "px, JPEG quality", qualities)

    hdir = ROOT / "data/harmonised"
    hdir.mkdir(parents=True, exist_ok=True)
    todo = photos[(photos.split == "test") | (photos.camera == "motorolaedge60fusion")].copy()
    rows = []
    for r in todo.itertuples():
        dst = hdir / f"{r.photo}.jpg"
        ratio = messenger(r.path, dst, long_side, quality)
        rows.append({**r._asdict(), "path": str(dst), "ppm": r.ppm * ratio})
    hphotos = pd.DataFrame(rows).drop(columns=["Index"])

    hname = cache_name(d["tile_mm"]) + "_harmonised"
    build_cache(hphotos, ROOT / d["cache"] / hname, d["tile_mm"], d["out_px"], d["overlap"], d["roi"], d["max_tiles"])
    main_store = TileStore(ROOT / d["cache"] / cache_name(d["tile_mm"]), DEVICE)
    h_store = TileStore(ROOT / d["cache"] / hname, DEVICE)
    mi = main_store.index
    hi = h_store.index
    test_ids = np.where(mi.split == "test")[0]
    htest_ids = np.where(hi.split == "test")[0]
    h374 = np.where(mi.sample_id == "H374")[0]
    hh374 = np.where(hi.sample_id == "H374")[0]
    comp_ids = np.where(mi.camera.isin(MESSENGER_CAMERAS))[0]

    gap = {
        "jpeg_quality": qualities,
        "long_side": long_side,
        "sharpness": {
            "train (messenger)": sharpness(main_store, comp_ids),
            "test original": sharpness(main_store, test_ids),
            "test harmonised": sharpness(h_store, htest_ids),
        },
    }

    enc = build_model({"arch": "vit_small_patch16_dinov3.lvd1689m", "pretrained": True}).to(DEVICE)
    feats_main = extract(enc, main_store)["cls+patch"]
    feats_h = extract(enc, h_store)["cls+patch"]
    per_photo = sample_means(mi.assign(sample_id=mi.photo), feats_main)
    per_photo_h = sample_means(hi.assign(sample_id=hi.photo), feats_h)
    tr_photos = mi.photo[mi.split == "train"].unique()
    te_photos = mi.photo[mi.split == "test"].unique()
    train_feats = per_photo.loc[tr_photos].to_numpy()
    train_feats = train_feats / np.linalg.norm(train_feats, axis=1, keepdims=True)

    def nn_dist(feats):
        feats = feats / np.linalg.norm(feats, axis=1, keepdims=True)
        return float((1 - (feats @ train_feats.T).max(1)).mean())

    gap["dinov3_nn_cosine_distance"] = {
        "test original": nn_dist(per_photo.loc[te_photos].to_numpy()),
        "test harmonised": nn_dist(per_photo_h.loc[te_photos].to_numpy()),
    }
    del enc
    print(json.dumps(gap, indent=1))

    h374_rows = []
    for name in TRAINED:
        parts = []
        for fold in range(n_folds):
            model, cfg = load_trained(name, fold)
            img = cfg.get("img")
            parts.append(aggregate(hi.iloc[htest_ids], predict_tiles(model, h_store, htest_ids, img))[1])

            if fold_of["H374"] == fold:
                y = labels.set_index("sample_id").loc[["H374"], COLS].to_numpy()
                _, orig = aggregate(mi.iloc[h374], predict_tiles(model, main_store, h374, img))
                _, harm = aggregate(hi.iloc[hh374], predict_tiles(model, h_store, hh374, img))
                e_orig = emd(y, orig[COLS].to_numpy())[0]
                e_harm = emd(y, harm[COLS].to_numpy())[0]
                h374_rows.append({
                    "model": name,
                    "H374_original": round(float(e_orig), 2),
                    "H374_harmonised": round(float(e_harm), 2),
                })
            del model
        write_exp(name, pd.concat(parts), {})

    targets = labels.set_index("sample_id")[COLS]
    for name, (arch, ckpt, enc_name, head, fset) in FROZEN.items():
        cached = np.load(ROOT / "cache/features" / f"{enc_name}.npz")[f"main_{fset}"]
        init_ckpt = str(ROOT / ckpt) if ckpt else None
        enc = build_model({"arch": arch, "pretrained": True, "init_ckpt": init_ckpt}).to(DEVICE)
        feats_h = extract(enc, h_store)[fset]
        del enc

        tr_means = sample_means(mi, cached)
        te_means = sample_means(hi.iloc[htest_ids], feats_h[htest_ids])
        fit = knn_fit_predict if head == "knn" else ridge_fit_predict
        parts = []
        for fold in range(n_folds):
            tr = sorted(s for s, f in fold_of.items() if f != fold)
            (pred,), _ = fit(tr_means.loc[tr].to_numpy(), targets.loc[tr].to_numpy(), [te_means.to_numpy()])
            parts.append(pd.DataFrame(pred, columns=COLS).assign(sample_id=list(te_means.index)))
        write_exp(name, pd.concat(parts), {})

    tests = []
    for n in ENSEMBLE:
        t = pd.read_csv(EXPS / f"{n}_tth" / "test.csv")
        tests.append(t.sort_values("sample_id").reset_index(drop=True))
    ens = tests[0][["sample_id"]].copy()
    ens[COLS] = np.mean([t[COLS].to_numpy() for t in tests], 0)
    ens[COLS[-1]] = 100.0

    out = EXPS / "ens_top5_tth"
    out.mkdir(exist_ok=True)
    shutil.copy(EXPS / "ens_top5" / "oof.csv", out / "oof.csv")
    ens.to_csv(out / "test.csv", index=False)
    metrics = json.loads((EXPS / "ens_top5" / "metrics.json").read_text())
    metrics.update(name="ens_top5_tth", members=[f"{n}_tth" for n in ENSEMBLE], test_time="messenger harmonisation")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    gap["H374_check"] = h374_rows

    def read_test(path):
        return pd.read_csv(path).sort_values("sample_id")[COLS].to_numpy()

    shift = {}
    for n in ENSEMBLE + ["ens_top5"]:
        if (EXPS / f"{n}_tth").exists() or n == "ens_top5":
            before = read_test(EXPS / n / "test.csv")
            after = read_test(EXPS / f"{n}_tth" / "test.csv")
            shift[n] = float(emd(before, after).mean())
    gap["test_shift_emd"] = shift

    (ROOT / "results/harmonisation.json").write_text(json.dumps(gap, indent=1))
    print(json.dumps({k: v for k, v in gap.items() if k != "jpeg_quality"}, indent=1))


if __name__ == "__main__":
    main()
