"""Task 1 EDA on a few original CAMELYON-16 *training* slides (understanding only; never matched to competition
slides, never used to train or select submission models).

    python scripts/eda_slides.py extract --encoders resnet50 uni     # tiles + features -> data/eda_slides/<slide>.h5
    python scripts/eda_slides.py figures                             # thumbnails, masks, grids, overlays

Slides and annotations (downloaded from the public AWS copy, training images only):
    data/slides/<slide>.tif, data/slides/<tumour slide>.xml
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import openslide  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from camil import wsi  # noqa: E402

SLIDES = ["tumor_091", "tumor_084", "tumor_065", "normal_108", "normal_042"]
SRC, OUT = Path("data/slides"), Path("data/eda_slides")
FIG = Path("results/figures/eda_slides")


def center_of(name: str) -> int:
    """0 = Radboud UMC (tumor_001-070, normal_001-100), 1 = UMC Utrecht."""
    n = int(name.split("_")[1])
    return int(n > (70 if name.startswith("tumor") else 100))


def extract(encoders, chunk: int = 256):
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    models = {e: wsi.build_encoder(e) for e in encoders}
    for name in SLIDES:
        path = OUT / f"{name}.h5"
        s = openslide.OpenSlide(str(SRC / f"{name}.tif"))
        with h5py.File(path, "a") as h:
            if "coords" not in h:
                t = time.time()
                g = wsi.tile(s)
                xml = SRC / f"{name}.xml"
                polys = wsi.parse_annotation(xml) if xml.exists() else ([], [])
                h["coords"] = g.coords
                h["tissue_frac"] = g.tissue_frac
                h["tumour_frac"] = wsi.patch_tumour_fraction(*polys, g.coords, g.patch_size_level0, s.dimensions)
                h.attrs.update(patch_size_level0=g.patch_size_level0, mpp=wsi.slide_mpp(s), center=center_of(name),
                               label=int(name.startswith("tumor")))
                print(f"{name}: {len(g.coords)} patches, mpp {wsi.slide_mpp(s):.4f}, "
                      f"{(h['tumour_frac'][()] > 0.5).sum()} tumour patches, tiled in {time.time() - t:.0f}s", flush=True)
            coords, ps0 = h["coords"][()], float(h.attrs["patch_size_level0"])
            todo = [e for e in encoders if f"features_{e}" not in h]
            if not todo:
                continue
            feats = {e: [] for e in todo}
            t = time.time()
            for i in range(0, len(coords), chunk):
                patches = np.stack([wsi.read_patch(s, xy, ps0) for xy in coords[i:i + chunk]])
                for e in todo:
                    feats[e].append(wsi.encode(models[e], patches))
                print(f"  {name}: {min(i + chunk, len(coords))}/{len(coords)} ({time.time() - t:.0f}s)", flush=True)
            for e in todo:
                h[f"features_{e}"] = np.concatenate(feats[e])


def figures():
    FIG.mkdir(parents=True, exist_ok=True)
    for name in SLIDES:
        s = openslide.OpenSlide(str(SRC / f"{name}.tif"))
        thumb, ds = wsi.thumbnail(s)
        mask = wsi.tissue_mask(thumb)
        xml = SRC / f"{name}.xml"
        polys = wsi.parse_annotation(xml) if xml.exists() else ([], [])
        tum = wsi.rasterise(*polys, thumb.shape[:2], ds) if polys[0] else np.zeros(thumb.shape[:2], bool)
        with h5py.File(OUT / f"{name}.h5", "r") as h:
            coords, ps0, tf = h["coords"][()], float(h.attrs["patch_size_level0"]), h["tumour_frac"][()]
        fig, ax = plt.subplots(1, 4, figsize=(20, 6))
        ax[0].imshow(thumb)
        ax[0].set_title(f"{name} thumbnail (1/{ds:.0f})")
        ax[1].imshow(mask, cmap="gray")
        ax[1].set_title("tissue mask (Otsu on saturation)")
        ax[2].imshow(thumb)
        for (x, y), f in zip(coords, tf):
            ax[2].add_patch(plt.Rectangle((x / ds, y / ds), ps0 / ds, ps0 / ds, fill=False, lw=0.2,
                                          ec="red" if f > 0.5 else "lime"))
        ax[2].set_title(f"256 px @ 20x grid: {len(coords)} patches ({(tf > 0.5).sum()} tumour)")
        over = thumb.copy()
        over[tum] = (0.5 * over[tum] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        ax[3].imshow(over)
        ax[3].set_title("tumour annotation overlay")
        for a in ax:
            a.axis("off")
        fig.tight_layout()
        fig.savefig(FIG / f"{name}_overview.png", dpi=110)
        plt.close(fig)
        if polys[0]:  # zoom into the largest tumour region at 5x and 20x
            big = max(polys[0], key=lambda p: (p.max(0) - p.min(0)).prod())
            cx, cy = big.mean(0)
            fig, ax = plt.subplots(1, 3, figsize=(18, 6))
            for a, (mag, px) in zip(ax, [(1.25, 1200), (5, 1000), (20, 768)]):
                mpp_target = 10 / mag
                down = mpp_target / wsi.slide_mpp(s)
                level = s.get_best_level_for_downsample(down + 1e-6)
                lds = s.level_downsamples[level]
                side0 = px * down
                x0, y0 = int(cx - side0 / 2), int(cy - side0 / 2)
                img = np.array(s.read_region((x0, y0), level, (int(side0 / lds), int(side0 / lds))).convert("RGB"))
                a.imshow(img, extent=(x0, x0 + side0, y0 + side0, y0))
                for p in polys[0]:
                    a.plot(np.r_[p[:, 0], p[0, 0]], np.r_[p[:, 1], p[0, 1]], c="red", lw=1)
                a.set_xlim(x0, x0 + side0)
                a.set_ylim(y0 + side0, y0)
                a.set_title(f"{mag}x ({mpp_target:.1f} um/px), annotation in red")
                a.axis("off")
            fig.tight_layout()
            fig.savefig(FIG / f"{name}_zoom.png", dpi=110)
            plt.close(fig)
        print("figures", name, flush=True)


def load_eda(enc):
    """All patches of the EDA slides that have features of this encoder."""
    rows, feats = [], []
    for name in SLIDES:
        with h5py.File(OUT / f"{name}.h5", "r") as h:
            if f"features_{enc}" not in h:
                continue
            f = h[f"features_{enc}"][()].astype(np.float32)
            feats.append(f)
            rows.append(pd.DataFrame({"slide": name, "center": int(h.attrs["center"]), "tumour_frac": h["tumour_frac"][()]}))
    return np.concatenate(feats), pd.concat(rows, ignore_index=True)


def umap_fig(encoders):
    """Patch features of the EDA slides: UMAP coloured by tumour annotation and by center, plus how well a linear
    probe separates tumour from normal patches when trained on the other tumour slides (leave-one-slide-out)."""
    import umap
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, silhouette_score
    from sklearn.preprocessing import StandardScaler
    FIG.mkdir(parents=True, exist_ok=True)
    encoders = [e for e in encoders if all(f"features_{e}" in h5py.File(OUT / f"{n}.h5", "r") for n in SLIDES)]
    fig, ax = plt.subplots(len(encoders), 2, figsize=(13, 5.5 * len(encoders)), squeeze=False)
    rows = []
    for i, enc in enumerate(encoders):
        X, meta = load_eda(enc)
        tum = (meta.tumour_frac > 0.5).values
        amb = (meta.tumour_frac > 0) & (meta.tumour_frac <= 0.5)
        Z = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=0).fit_transform(StandardScaler().fit_transform(X))
        ax[i, 0].scatter(*Z[~tum & ~amb].T, s=2, c="lightgray", label="non-tumour")
        ax[i, 0].scatter(*Z[amb].T, s=3, c="orange", label="tumour border (0 < frac <= 0.5)")
        ax[i, 0].scatter(*Z[tum].T, s=3, c="red", label="tumour (frac > 0.5)")
        ax[i, 0].legend(markerscale=4, fontsize=8)
        ax[i, 0].set_title(f"{enc}: UMAP of EDA-slide patches by tumour annotation")
        for c, col in ((0, "C0"), (1, "C1")):
            m = (meta.center == c).values
            ax[i, 1].scatter(*Z[m].T, s=2, c=col, alpha=0.5, label=f"center {c}")
        ax[i, 1].legend(markerscale=4, fontsize=8)
        ax[i, 1].set_title(f"{enc}: same UMAP by center")
        # leave-one-tumour-slide-out linear probe on patches with clear labels (frac 0 or > 0.5)
        clear = (meta.tumour_frac == 0) | tum
        aucs = []
        for held in [s for s in SLIDES if s.startswith("tumor")]:
            tr = clear & (meta.slide != held).values
            te = clear & (meta.slide == held).values
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=0.01, max_iter=3000).fit(sc.transform(X[tr]), tum[tr])
            aucs.append(roc_auc_score(tum[te], clf.predict_proba(sc.transform(X[te]))[:, 1]))
        sub = np.random.default_rng(0).choice(np.where(clear)[0], min(4000, clear.sum()), replace=False)
        rows.append({"encoder": enc, "n_patches": len(X), "n_tumour": int(tum.sum()),
                     "probe_auc_leave_slide_out": float(np.mean(aucs)), "probe_auc_per_slide": np.round(aucs, 3).tolist(),
                     "silhouette_tumour_umap": float(silhouette_score(Z[sub], tum[sub])),
                     "silhouette_center_umap": float(silhouette_score(Z, meta.center.values))})
    fig.tight_layout()
    fig.savefig(FIG / "umap_encoders.png", dpi=110)
    out = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    out.to_csv("results/tables/eda_slides_encoders.csv", index=False)
    print(out.to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["extract", "figures", "umap"])
    ap.add_argument("--encoders", nargs="+", default=["resnet50"])
    a = ap.parse_args()
    {"extract": lambda: extract(a.encoders), "figures": figures, "umap": lambda: umap_fig(a.encoders)}[a.action]()
