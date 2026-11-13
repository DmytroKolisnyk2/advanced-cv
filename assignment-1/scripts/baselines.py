import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.data import cache_name
from soilgs.frozen import ridge_fit_predict
from soilgs.metric import COLS, UNIFORM_BASELINE
from soilgs.train import score


def colour_features(cache):
    index = pd.read_csv(cache / "tiles.csv")
    tiles = np.load(cache / "tiles.npy", mmap_mode="r")
    feats = []
    for start in range(0, len(index), 512):
        x = np.asarray(tiles[start:start + 512], dtype=np.float32) / 255
        value = x.max(-1)
        low = x.min(-1)
        sat = (value - low) / (value + 1e-6)
        parts = [
            x.mean((1, 2)),
            x.std((1, 2)),
            value.mean((1, 2))[:, None],
            sat.mean((1, 2))[:, None],
            sat.std((1, 2))[:, None],
        ]
        n_pixels = x.shape[1] * x.shape[2]
        for c in range(3):
            hist = np.stack([np.histogram(t[..., c], 8, (0, 1))[0] for t in x])
            parts.append(hist / n_pixels)
        feats.append(np.concatenate(parts, 1))

    df = pd.DataFrame(np.concatenate(feats))
    df["photo"] = index.photo
    df["sample_id"] = index.sample_id
    return df.groupby(["sample_id", "photo"]).mean().groupby("sample_id").mean()


def write(name, oof, test, labels, extra):
    out = ROOT / "results/exps" / name
    out.mkdir(parents=True, exist_ok=True)
    oof = oof.sort_values("sample_id").reset_index(drop=True)
    oof[["sample_id", "fold"] + COLS].to_csv(out / "oof.csv", index=False)

    metrics = score(oof, labels)
    metrics.update(name=name, family="baseline", gpu="cpu", gpu_hours=0.0, peak_mem_gb=0.0, **extra)
    if test is not None:
        test = test.groupby("sample_id", as_index=False)[COLS].mean()
        test[COLS[-1]] = 100.0
        test.to_csv(out / "test.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"{name:28s} CV {metrics['cv_mean']:.3f} +- {metrics['cv_std']:.3f}")


def main():
    conf = yaml.safe_load((ROOT / "config.yaml").read_text())
    labels = pd.read_csv(ROOT / "results/data/labels.csv")
    labels.columns = ["sample_id"] + COLS
    folds = pd.read_csv(ROOT / "results/data/folds.csv")
    photos = pd.read_csv(ROOT / "results/data/photos_index.csv")
    y = labels.set_index("sample_id")[COLS]
    test_ids = sorted(photos.sample_id[photos.split == "test"].unique())
    n_folds = int(folds.fold.max()) + 1

    def per_fold(predict):
        oof, test = [], []
        for fold in range(n_folds):
            va = folds.sample_id[folds.fold == fold].tolist()
            tr = folds.sample_id[folds.fold != fold].tolist()
            pred_va, pred_te = predict(tr, va, test_ids)
            oof.append(pd.DataFrame(pred_va, columns=COLS).assign(sample_id=va, fold=fold))
            if len(test_ids):
                test.append(pd.DataFrame(pred_te, columns=COLS).assign(sample_id=test_ids))
        return pd.concat(oof), (pd.concat(test) if test else None)

    def uniform(tr, va, te):
        return np.tile(UNIFORM_BASELINE, (len(va), 1)), np.tile(UNIFORM_BASELINE, (len(te), 1))

    def train_mean(tr, va, te):
        mean = y.loc[tr].mean().to_numpy()
        return np.tile(mean, (len(va), 1)), np.tile(mean, (len(te), 1))

    oof, test = per_fold(uniform)
    write("base_uniform", oof, test, labels, {})
    oof, test = per_fold(train_mean)
    write("base_train_mean", oof, test, labels, {})

    cams = pd.crosstab(photos.sample_id, photos.camera).clip(upper=1)

    def camera_only(tr, va, te):
        means = {}
        for cam in cams.columns:
            with_cam = [s for s in tr if cams.loc[s, cam]]
            if with_cam:
                means[cam] = y.loc[with_cam].mean().to_numpy()
            else:
                means[cam] = y.loc[tr].mean().to_numpy()

        def predict(sids):
            rows = []
            for s in sids:
                rows.append(np.mean([means[c] for c in cams.columns if cams.loc[s, c]], 0))
            return np.stack(rows)

        return predict(va), (predict(te) if len(te) else None)

    oof, test = per_fold(camera_only)
    write("ctrl_camera_only", oof, test, labels, {"control": "camera / ppm only"})

    colour = colour_features(ROOT / conf["data"]["cache"] / cache_name(conf["data"]["tile_mm"]))

    def colour_only(tr, va, te):
        sets = [colour.loc[va].to_numpy()]
        if len(te):
            sets.append(colour.loc[te].to_numpy())
        preds, _ = ridge_fit_predict(colour.loc[tr].to_numpy(), y.loc[tr].to_numpy(), sets)
        return preds[0], (preds[1] if len(te) else None)

    oof, test = per_fold(colour_only)
    write("ctrl_colour_only", oof, test, labels, {"control": "colour statistics only"})


if __name__ == "__main__":
    main()
