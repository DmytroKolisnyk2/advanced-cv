import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.data import index_photos
from soilgs.tiles import load_calibrated, roi_box

GRID_PPM = 2.5
FREQ = np.geomspace(0.06, 1.0, 24)


def spectrum(img, roi=0.6):
    gray = img.astype(np.float32).mean(-1)
    y0, x0, y1, x1 = roi_box(*gray.shape, roi)
    gray = gray[y0:y1, x0:x1]
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)

    window = np.outer(np.hanning(gray.shape[0]), np.hanning(gray.shape[1]))
    power = np.abs(np.fft.fftshift(np.fft.fft2(gray * window))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(gray.shape[0], d=1 / GRID_PPM))
    fx = np.fft.fftshift(np.fft.fftfreq(gray.shape[1], d=1 / GRID_PPM))
    radius = np.hypot(*np.meshgrid(fy, fx, indexing="ij"))

    edges = np.concatenate([[FREQ[0] / 1.06], np.sqrt(FREQ[1:] * FREQ[:-1]), [FREQ[-1] * 1.06]])
    bands = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        bands.append(power[(radius >= lo) & (radius < hi)].mean())
    out = np.log(np.array(bands) + 1e-9)
    return out - out.mean()


def sample_spectra(photos, ppm_scale=1.0):
    spectra = {}
    for sid, group in photos.groupby("sample_id"):
        per_photo = [spectrum(load_calibrated(r.path, r.ppm * ppm_scale, GRID_PPM)) for r in group.itertuples()]
        spectra[sid] = np.mean(per_photo, 0)
    return spectra


def mismatch(a, b):
    common = sorted(set(a) & set(b))
    return float(np.mean([np.mean((a[s] - b[s]) ** 2) for s in common]))


def main():
    conf = yaml.safe_load((ROOT / "config.yaml").read_text())
    photos = index_photos(ROOT / conf["data"]["dir"], {"Samsung A52": 1.0})
    moto = photos[photos.camera == "motorolaedge"]
    sams = photos[photos.camera == "samsunga52"]
    official = float(sams.ppm.iloc[0])

    ref = sample_spectra(moto)
    grid = np.round(np.arange(3.0, 8.01, 0.1), 2)
    curve = [mismatch(ref, sample_spectra(sams.assign(ppm=s))) for s in grid]
    best = float(grid[int(np.argmin(curve))])

    first = moto.groupby("sample_id").head(1)
    rest = moto.drop(first.index)
    ref_first = sample_spectra(first)
    check_grid = np.round(np.arange(0.6, 1.61, 0.05), 2)
    check = [mismatch(ref_first, sample_spectra(rest, ppm_scale=k)) for k in check_grid]

    res = {
        "camera": "Samsung A52",
        "estimated_ppm": best,
        "grid": grid.tolist(),
        "mismatch": curve,
        "self_check_scale_grid": check_grid.tolist(),
        "self_check_mismatch": check,
        "self_check_best": float(check_grid[int(np.argmin(check))]),
        "optics_prior_ppm": round(1599 / 290.0, 2),
        "table_ppm": round(official, 3),
        "n_pairs": len(set(ref) & set(sams.sample_id)),
    }
    out = ROOT / "results/calibration"
    out.mkdir(parents=True, exist_ok=True)
    (out / "samsung_ppm.json").write_text(json.dumps(res, indent=1))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    ax[0].plot(grid, curve, "o-", ms=3)
    ax[0].axvline(best, color="r", ls="--", label=f"best {best}")
    ax[0].axvline(res["optics_prior_ppm"], color="g", ls=":", label=f"optics prior {res['optics_prior_ppm']}")
    ax[0].axvline(official, color="k", ls="-.", label=f"ppm_updated.csv {official:.2f}")
    ax[0].set(xlabel="Samsung A52 ppm candidate", ylabel="spectrum mismatch vs Motorola (same soils)")
    ax[0].legend()
    ax[1].plot(check_grid, check, "o-", ms=3)
    ax[1].set(xlabel="pretended ppm factor on Motorola photos", ylabel="mismatch", title="self-check (true = 1.0)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "samsung_ppm.png", dpi=110)

    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main()
