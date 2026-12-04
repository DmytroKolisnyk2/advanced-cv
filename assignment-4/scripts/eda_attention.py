"""Attention as weak segmentation on the EDA slides (qualitative check; these training slides overlap with the
competition training data, so the numbers are not a test score).

    python scripts/eda_attention.py --encoders resnet50 uni --runs maxmil abmil clam_sb dsmil transmil asmil ours

Runs the 5 fold models (seed 0) of every run on the features extracted from the EDA slides, averages attention and
slide probability over folds, and compares attention with the rasterised tumour annotation:
    attention AUC          patch-level ROC AUC of the attention score for "tumour fraction > 0.5"
    attention mass         share of the attention that falls on tumour patches
    precision@10           tumour share of the 10 most attended patches
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import h5py  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from camil.models import build_model  # noqa: E402
from camil.own import uses_grid  # noqa: E402

SLIDES = ["tumor_091", "tumor_084", "tumor_065", "normal_108", "normal_042"]
RUNS, OUT, FIG = Path("results/runs"), Path("data/eda_slides"), Path("results/figures/eda_slides")


@torch.no_grad()
def apply(enc, run, feats, grid):
    s = json.load(open(RUNS / enc / run / "summary.json"))
    x = torch.from_numpy(feats).float()
    if uses_grid(s["method"]):
        x = torch.cat([x, torch.from_numpy(grid).float()], 1)
    attn, prob = [], []
    for ck in sorted((RUNS / enc / run / "models").glob("seed0_fold*.pt")):
        m = build_model(s["method"], feats.shape[1], **s["model_kwargs"])
        m.load_state_dict(torch.load(ck, map_location="cpu"))
        m.eval()
        out = m(x)
        attn.append(out["attn"].numpy())
        prob.append(float(out["prob"] if "prob" in out else torch.sigmoid(out["logit"])))
    return np.mean(attn, 0), float(np.mean(prob))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", nargs="+", default=["resnet50", "uni"])
    ap.add_argument("--runs", nargs="+", default=["maxmil", "abmil", "clam_sb", "dsmil", "transmil", "asmil", "ours"])
    a = ap.parse_args()
    rows, maps = [], {}
    for enc in a.encoders:
        for name in SLIDES:
            with h5py.File(OUT / f"{name}.h5", "r") as h:
                if f"features_{enc}" not in h:
                    continue
                feats = h[f"features_{enc}"][()]
                ps0 = float(h.attrs["patch_size_level0"])
                g = np.round(h["coords"][()] / ps0).astype(int)
                g -= g.min(0)
                tf = h["tumour_frac"][()]
            tum = tf > 0.5
            for run in a.runs:
                if not (RUNS / enc / run / "models").exists():
                    continue
                att, p = apply(enc, run, feats, g)
                maps[(enc, name, run)] = (g, att, tf, p)
                r = {"encoder": enc, "slide": name, "run": run, "n_patches": len(att), "n_tumour": int(tum.sum()),
                     "slide_prob": p}
                if tum.any():
                    r["attn_auc"] = roc_auc_score(tum, att)
                    r["attn_mass_on_tumour"] = float(att[tum].sum() / att.sum())
                    r["tumour_share_of_area"] = float(tum.mean())
                    r["precision_at_10"] = float(tum[np.argsort(-att)[:10]].mean())
                rows.append(r)
    df = pd.DataFrame(rows)
    Path("results/tables").mkdir(parents=True, exist_ok=True)
    df.to_csv("results/tables/eda_attention_vs_annotation.csv", index=False)
    print(df.round(3).to_string(index=False))

    FIG.mkdir(parents=True, exist_ok=True)
    for enc in a.encoders:
        tumours = [s for s in SLIDES if s.startswith("tumor") and (enc, s, a.runs[0]) in maps]
        runs = [r for r in a.runs if (enc, tumours[0], r) in maps] if tumours else []
        if not runs:
            continue
        fig, ax = plt.subplots(len(tumours), len(runs) + 1, figsize=(2.8 * (len(runs) + 1), 2.8 * len(tumours)),
                               squeeze=False)
        for i, s in enumerate(tumours):
            g, _, tf, _ = maps[(enc, s, runs[0])]
            img = np.full((g[:, 1].max() + 1, g[:, 0].max() + 1), np.nan)
            img[g[:, 1], g[:, 0]] = tf
            ax[i, 0].imshow(img, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
            ax[i, 0].set_title(f"{s}: annotation", fontsize=8)
            for j, r in enumerate(runs):
                g, att, tf, p = maps[(enc, s, r)]
                img = np.full_like(img, np.nan)
                img[g[:, 1], g[:, 0]] = att / att.max()
                ax[i, j + 1].imshow(img, cmap="inferno", vmin=0, vmax=1, interpolation="nearest")
                row = df[(df.encoder == enc) & (df.slide == s) & (df.run == r)].iloc[0]
                ax[i, j + 1].set_title(f"{r}: p={p:.2f}\nattn-AUC={row.attn_auc:.2f} P@10={row.precision_at_10:.1f}",
                                       fontsize=7)
            for x in ax[i]:
                x.set_xticks([])
                x.set_yticks([])
        fig.suptitle(f"{enc}: attention of the competition models (5-fold mean, seed 0) vs tumour annotation", fontsize=10)
        fig.tight_layout()
        fig.savefig(FIG / f"attention_vs_annotation_{enc}.png", dpi=110)
        plt.close(fig)


if __name__ == "__main__":
    main()
