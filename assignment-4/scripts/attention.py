"""Task 2 deeper analysis: attention heat-maps, error analysis, attention stability.

    python scripts/attention.py heatmaps --runs abmil transmil ... --encoder uni
    python scripts/attention.py errors   --runs ... --encoder uni
    python scripts/attention.py stability --runs ... --encoder uni

Heat-map grid = coords / patch_size_level0 (results/cache/grid.npz from scripts/export_coords.py).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import mannwhitneyu, spearmanr  # noqa: E402

from camil.metrics import attention_entropy  # noqa: E402

RUNS, FIG, TAB = Path("results/runs"), Path("results/figures/attention"), Path("results/tables")
K = 10


def oof_ensemble(enc, run):
    oof = pd.read_csv(RUNS / enc / run / "oof.csv")
    return oof.groupby("slide_id").agg(label=("label", "first"), center=("center", "first"),
                                       n_patches=("n_patches", "first"), fold=("fold", "first"), prob=("prob", "mean"))


def heat(grid, a, shape=None, crop=True):
    """Attention on the patch grid. Crops to the 0.5-99.5 percentile box of the patches (isolated specks at the
    slide border would otherwise shrink the tissue to a few pixels)."""
    H, W = (grid[:, 1].max() + 1, grid[:, 0].max() + 1) if shape is None else shape
    img = np.full((H, W), np.nan)
    img[grid[:, 1], grid[:, 0]] = a
    if crop and len(grid) > 50:
        lo = np.maximum(np.percentile(grid, 0.5, axis=0).astype(int) - 3, 0)
        hi = np.percentile(grid, 99.5, axis=0).astype(int) + 4
        img = img[lo[1]:hi[1], lo[0]:hi[0]]
    return img


def log_attn(a):
    """log10 of attention relative to its maximum, clipped at -3 (1/1000 of the top patch)."""
    return np.clip(np.log10(a / a.max() + 1e-12), -3, 0)


def topk_overlap(a, b, k=K):
    k = min(k, len(a))
    return len(set(np.argsort(-a)[:k]) & set(np.argsort(-b)[:k])) / k


def pick_cases(df):
    """Two confident correct, plus the worst false negatives and false positives (seed-ensembled OOF)."""
    tp = df[(df.label == 1) & (df.prob >= 0.5)].sort_values("prob", ascending=False)
    tn = df[(df.label == 0) & (df.prob < 0.5)].sort_values("prob")
    fn = df[(df.label == 1) & (df.prob < 0.5)].sort_values("prob")
    fp = df[(df.label == 0) & (df.prob >= 0.5)].sort_values("prob", ascending=False)
    small_tp = tp.sort_values("prob").head(1)  # least confident correct tumour
    cases = [("TP", tp.head(1)), ("TP (low conf.)", small_tp), ("TN", tn.head(1)), ("FN", fn.head(2)), ("FP", fp.head(2))]
    return [(kind, sid, r) for kind, d in cases for sid, r in d.iterrows()]


def heatmaps(enc, runs):
    grid = np.load("results/cache/grid.npz")
    out = FIG / enc
    out.mkdir(parents=True, exist_ok=True)
    ref = oof_ensemble(enc, runs[0])
    cases = pick_cases(ref)
    atts = {r: np.load(RUNS / enc / r / "attention_oof.npz") for r in runs}
    fig, axes = plt.subplots(len(cases), len(runs), figsize=(3.2 * len(runs), 3.0 * len(cases)), squeeze=False)
    for i, (kind, sid, row) in enumerate(cases):
        g = grid[sid].astype(int)
        for j, r in enumerate(runs):
            ax = axes[i, j]
            a = atts[r][f"s0/{sid}"].astype(np.float32)
            p = oof_ensemble(enc, r).loc[sid, "prob"]
            img = heat(g, log_attn(a), crop=False)
            lo = np.maximum(np.percentile(g, 0.5, axis=0).astype(int) - 3, 0)
            hi = np.percentile(g, 99.5, axis=0).astype(int) + 4
            ax.imshow(img, cmap="inferno", vmin=-3, vmax=0, interpolation="nearest")
            top = np.argsort(-a)[:K]
            ax.scatter(g[top, 0], g[top, 1], s=14, facecolors="none", edgecolors="cyan", lw=0.9)
            ax.set_xlim(lo[0], hi[0])
            ax.set_ylim(hi[1], lo[1])
            ax.set_title(f"{r}: p={p:.2f}, H={attention_entropy(a):.2f}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{kind}\n{sid} (c{int(row.center)}, n={int(row.n_patches)})", fontsize=8)
    fig.suptitle(f"{enc}: attention (seed 0, OOF), log10(a / max a) from -3 to 0; cyan = top-{K} patches; H = normalised entropy",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "heatmaps.png", dpi=110)
    plt.close(fig)
    print("cases:", [(k, s) for k, s, _ in cases])


def errors(enc, runs, tag=""):
    rows, per_slide = [], []
    for r in runs:
        df = oof_ensemble(enc, r)
        att = np.load(RUNS / enc / r / "attention_oof.npz")
        seeds = sorted({k.split("/")[0] for k in att.files})
        df["entropy"] = [np.mean([attention_entropy(att[f"{s}/{sid}"].astype(np.float64)) for s in seeds])
                         for sid in df.index]
        df["max_attn"] = [np.mean([att[f"{s}/{sid}"].astype(np.float64).max() for s in seeds]) for sid in df.index]
        df["pred"] = (df.prob >= 0.5).astype(int)
        df["err"] = np.where(df.pred == df.label, "correct", np.where(df.label == 1, "FN", "FP"))
        pos, neg = df[df.label == 1], df[df.label == 0]
        res = {"encoder": enc, "run": r, "n_FN": int((df.err == "FN").sum()), "n_FP": int((df.err == "FP").sum()),
               "FN_rate_c0": float((pos[pos.center == 0].pred == 0).mean()),
               "FN_rate_c1": float((pos[pos.center == 1].pred == 0).mean()),
               "FP_rate_c0": float((neg[neg.center == 0].pred == 1).mean()),
               "FP_rate_c1": float((neg[neg.center == 1].pred == 1).mean()),
               "rho_prob_bagsize_pos": spearmanr(pos.prob, pos.n_patches)[0],
               "rho_prob_bagsize_neg": spearmanr(neg.prob, neg.n_patches)[0],
               "median_bag_FN": float(pos[pos.pred == 0].n_patches.median()),
               "median_bag_TP": float(pos[pos.pred == 1].n_patches.median()),
               "entropy_TP": float(pos[pos.pred == 1].entropy.mean()), "entropy_FN": float(pos[pos.pred == 0].entropy.mean()),
               "entropy_TN": float(neg[neg.pred == 0].entropy.mean()), "entropy_FP": float(neg[neg.pred == 1].entropy.mean())}
        if (pos.pred == 0).sum() > 1 and (pos.pred == 1).sum() > 1:
            res["p_bagsize_FN_vs_TP"] = mannwhitneyu(pos[pos.pred == 0].n_patches, pos[pos.pred == 1].n_patches).pvalue
        rows.append(res)
        per_slide.append(df.assign(run=r))
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
        for lab, c in ((0, "C0"), (1, "C3")):
            d = df[df.label == lab]
            for cen, mk in ((0, "o"), (1, "^")):
                e = d[d.center == cen]
                ax[0].scatter(e.n_patches, e.prob, c=c, marker=mk, s=18, alpha=0.7,
                              label=f"{'tumour' if lab else 'normal'}, center {cen}")
        ax[0].axhline(0.5, c="k", lw=0.5)
        ax[0].set_xscale("log")
        ax[0].set_xlabel("bag size")
        ax[0].set_ylabel("OOF prob (seed mean)")
        ax[0].legend(fontsize=7)
        ax[0].set_title(f"{enc}/{r}: prediction vs bag size")
        for lab, c in ((0, "C0"), (1, "C3")):
            d = df[df.label == lab]
            ax[1].scatter(d.entropy, d.prob, c=c, s=18, alpha=0.7, label="tumour" if lab else "normal")
        ax[1].axhline(0.5, c="k", lw=0.5)
        ax[1].set_xlabel("normalised attention entropy")
        ax[1].legend(fontsize=7)
        ax[1].set_title("prediction vs attention entropy")
        groups = [df[df.err == e].entropy for e in ("correct", "FN", "FP")]
        ax[2].boxplot(groups, tick_labels=[f"correct ({len(groups[0])})", f"FN ({len(groups[1])})", f"FP ({len(groups[2])})"])
        ax[2].set_ylabel("attention entropy")
        ax[2].set_title("entropy by outcome")
        fig.tight_layout()
        (FIG / enc).mkdir(parents=True, exist_ok=True)
        fig.savefig(FIG / enc / f"errors_{r}.png", dpi=110)
        plt.close(fig)
    res = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    res.to_csv(TAB / f"errors_{enc}{tag}.csv", index=False)
    allp = pd.concat(per_slide)
    allp.to_csv(TAB / f"errors_per_slide_{enc}{tag}.csv")
    hard = allp[allp.err != "correct"].groupby(level=0).agg(n_runs_wrong=("run", "count"), label=("label", "first"),
                                                            center=("center", "first"), n_patches=("n_patches", "first"))
    hard.sort_values("n_runs_wrong", ascending=False).to_csv(TAB / f"hard_slides_{enc}{tag}.csv")
    print(res.round(3).T.to_string())
    print("slides wrong for most runs:\n", hard.sort_values("n_runs_wrong", ascending=False).head(12))


def stability(enc, runs, tag=""):
    rows = []
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for i, r in enumerate(runs):
        d = RUNS / enc / r
        oof = pd.read_csv(d / "oof.csv")
        lab = oof.groupby("slide_id").label.first()
        if (d / "attention_epochs.npz").exists():
            ae = np.load(d / "attention_epochs.npz")
            keys = pd.DataFrame([k.split("/") for k in ae.files], columns=["seed", "ep", "sid"])
            last = keys.ep.map(lambda e: int(e[1:])).max()
            curve = []
            for ep in sorted(keys.ep.unique(), key=lambda e: int(e[1:])):
                sids = keys[(keys.ep == ep) & (keys.seed == "s0")].sid
                rho = [spearmanr(ae[f"s0/{ep}/{s}"], ae[f"s0/e{last}/{s}"])[0] for s in sids]
                ov = [topk_overlap(ae[f"s0/{ep}/{s}"].astype(np.float32), ae[f"s0/e{last}/{s}"].astype(np.float32))
                      for s in sids]
                curve.append((int(ep[1:]), np.nanmean(rho), np.mean(ov)))
            c = np.array(curve)
            ax[0].plot(c[:, 0], c[:, 1], "-o", ms=3, c=f"C{i}", label=r)
            ax[1].plot(c[:, 0], c[:, 2], "-o", ms=3, c=f"C{i}", label=r)
        att = np.load(d / "attention_oof.npz")
        seeds = sorted({k.split("/")[0] for k in att.files})
        for s1 in range(len(seeds)):
            for s2 in range(s1 + 1, len(seeds)):
                for sid in lab.index:
                    a, b = att[f"{seeds[s1]}/{sid}"].astype(np.float32), att[f"{seeds[s2]}/{sid}"].astype(np.float32)
                    rows.append({"run": r, "slide_id": sid, "label": lab[sid], "spearman": spearmanr(a, b)[0],
                                 "top10_overlap": topk_overlap(a, b)})
    ax[0].set_title(f"{enc}: Spearman(attention at epoch e, final), seed 0")
    ax[1].set_title(f"top-{K} overlap with the final epoch")
    for a in ax:
        a.set_xlabel("epoch")
        a.legend(fontsize=7)
    fig.tight_layout()
    (FIG / enc).mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / enc / f"stability_epochs{tag}.png", dpi=110)
    plt.close(fig)
    st = pd.DataFrame(rows)
    tab = st.groupby(["run", "label"])[["spearman", "top10_overlap"]].mean().unstack("label")
    tab.columns = [f"{m}_{'tumour' if l else 'normal'}" for m, l in tab.columns]
    tab.to_csv(TAB / f"stability_seeds_{enc}{tag}.csv")
    print(tab.round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["heatmaps", "errors", "stability"])
    ap.add_argument("--encoder", default="uni")
    ap.add_argument("--runs", nargs="+", default=["maxmil", "abmil", "clam_sb", "dsmil", "transmil"])
    ap.add_argument("--tag", default="", help="suffix of the output files, e.g. _task3")
    a = ap.parse_args()
    if a.action == "heatmaps":
        heatmaps(a.encoder, a.runs)
    else:
        {"errors": errors, "stability": stability}[a.action](a.encoder, a.runs, a.tag)
