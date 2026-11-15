import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from alseg.config import load_config, parse_overrides
from alseg.metrics import aubc
from alseg.voc import CLASSES, VOC

REQUIRED = ["random", "unc_ent", "maxherding", "uherding_ent"]
LABELS = {
    "random": "Random", "unc_ent": "Uncertainty top-B (entropy)", "unc_bald": "Uncertainty top-B (BALD)",
    "maxherding": "MaxHerding", "uherding_ent": "UHerding (entropy)", "uherding_bald": "UHerding (BALD)",
    "typiclust": "TypiClust", "probcover": "ProbCover", "badge": "BADGE",
}
COLORS = {
    "random": "#7f7f7f", "unc_ent": "#d62728", "unc_bald": "#ff9896", "maxherding": "#1f77b4",
    "uherding_ent": "#2ca02c", "uherding_bald": "#98df8a", "typiclust": "#9467bd", "probcover": "#8c564b",
    "badge": "#e377c2",
}
ENC_LABELS = {"dinov2_s14": "DINOv2 ViT-S/14", "dinov3_s16": "DINOv3 ViT-S/16", "dino_s16": "DINO ViT-S/16",
              "dinov2r_s14": "DINOv2 ViT-S/14 + registers"}


def load_runs(root):
    frames, full, selections = [], [], {}
    for enc_dir in sorted(Path(root).iterdir()):
        for csv in sorted(enc_dir.glob("*_s*.csv")):
            df = pd.read_csv(csv)
            (full if csv.name.startswith("full_") else frames).append(df)
        for js in enc_dir.glob("*_s*.json"):
            method, seed = js.stem.rsplit("_s", 1)
            selections[(enc_dir.name, method, int(seed))] = json.loads(js.read_text())["selected"]
    return pd.concat(frames, ignore_index=True), pd.concat(full, ignore_index=True), selections


def add_post_hoc(runs, selections, stats):
    cls_cols = [f"px_{c}" for c in CLASSES[1:]]
    present = (stats[cls_cols].to_numpy() > 0)
    extra = []
    for (enc, method, seed), sel in selections.items():
        labeled = []
        for s in sorted(sel, key=lambda s: s["round"]):
            labeled += s["indices"]
            st = stats.iloc[labeled]
            extra.append({"encoder": enc, "method": method, "seed": seed, "round": s["round"],
                          "classes_in_L": int(present[labeled].any(0).sum()),
                          "min_class_images": int(present[labeled].sum(0).min()),
                          "instances_cum": int(st["instances"].sum()),
                          "outline_cum": int(st["outline_px"].sum())})
    return runs.merge(pd.DataFrame(extra), on=["encoder", "method", "seed", "round"], how="left")


def summarise(runs, full, budgets):
    metrics = ["miou", "pixel_acc", "mean_class_acc", "worst5_iou", "ece", "classes_in_L", "min_class_images",
               "instances_cum", "outline_cum", "select_s", "train_s", "sigma", "tau"]
    g = runs.groupby(["encoder", "method", "n_labeled"])[metrics]
    summary = g.mean().add_suffix("_mean").join(g.std().add_suffix("_std")).reset_index()
    rows = []
    for (enc, method, seed), df in runs.groupby(["encoder", "method", "seed"]):
        df = df.sort_values("n_labeled")
        rand = runs[(runs.encoder == enc) & (runs.method == "random") & (runs.seed == seed)].sort_values("n_labeled")
        rows.append({"encoder": enc, "method": method, "seed": seed, "aubc": aubc(df.n_labeled, df.miou),
                     "aubc_gain": aubc(df.n_labeled, df.miou) - aubc(rand.n_labeled, rand.miou)})
    aubcs = pd.DataFrame(rows)
    upper = full.groupby("encoder")["miou"].agg(["mean", "std"])
    return summary, aubcs, upper


def fmt(m, s, scale=100, digits=1):
    return f"{m * scale:.{digits}f} ± {s * scale:.{digits}f}" if np.isfinite(s) else f"{m * scale:.{digits}f}"


def tables(summary, aubcs, upper, budgets, methods, out):
    out.mkdir(parents=True, exist_ok=True)
    lines = []
    for enc in [e for e in ENC_LABELS if e in set(summary.encoder)]:
        lines.append(f"\n**{ENC_LABELS.get(enc, enc)}** (full-data upper bound: {fmt(*upper.loc[enc])} mIoU)\n")
        head = "| Method | " + " | ".join(str(b) for b in budgets) + " | AUBC | ΔAUBC vs Random |"
        lines += [head, "|" + "---|" * (len(budgets) + 3)]
        for method in methods:
            s = summary[(summary.encoder == enc) & (summary.method == method)].set_index("n_labeled")
            if s.empty:
                continue
            a = aubcs[(aubcs.encoder == enc) & (aubcs.method == method)]
            cells = [fmt(s.loc[b, "miou_mean"], s.loc[b, "miou_std"]) for b in budgets]
            lines.append(f"| {LABELS[method]} | " + " | ".join(cells) +
                         f" | {fmt(a.aubc.mean(), a.aubc.std())} | {a.aubc_gain.mean() * 100:+.2f} |")
    (out / "miou.md").write_text("\n".join(lines) + "\n")

    lines = []
    for enc in summary.encoder.unique():
        lines.append(f"\n**{ENC_LABELS.get(enc, enc)}**: gain over Random in mIoU points (mean over seeds)\n")
        lines += ["| Method | " + " | ".join(str(b) for b in budgets) + " |", "|" + "---|" * (len(budgets) + 1)]
        rand = summary[(summary.encoder == enc) & (summary.method == "random")].set_index("n_labeled")
        for method in methods:
            s = summary[(summary.encoder == enc) & (summary.method == method)].set_index("n_labeled")
            if s.empty or method == "random":
                continue
            lines.append(f"| {LABELS[method]} | " + " | ".join(
                f"{(s.loc[b, 'miou_mean'] - rand.loc[b, 'miou_mean']) * 100:+.1f}" for b in budgets) + " |")
    (out / "gain.md").write_text("\n".join(lines) + "\n")

    lines = []
    for enc in [e for e in ENC_LABELS if e in set(summary.encoder)]:
        rand = summary[(summary.encoder == enc) & (summary.method == "random")].sort_values("n_labeled")
        lines.append(f"\n**{ENC_LABELS.get(enc, enc)}**: gain over Random at equal instance-outline cost, mIoU points "
                     f"(column = Random's budget; Random's outline in k px in brackets)\n")
        lines += ["| Method | " + " | ".join(f"{b} ({o / 1e3:.0f}k)" for b, o in zip(budgets, rand.outline_cum_mean)) + " |",
                  "|" + "---|" * (len(budgets) + 1)]
        for method in methods:
            s = summary[(summary.encoder == enc) & (summary.method == method)].sort_values("n_labeled")
            if s.empty or method == "random":
                continue
            x, y = np.log(s.outline_cum_mean.to_numpy()), s.miou_mean.to_numpy()
            cells = []
            for xr, yr in zip(np.log(rand.outline_cum_mean.to_numpy()), rand.miou_mean.to_numpy()):
                cells.append(f"{(np.interp(xr, x, y) - yr) * 100:+.1f}" if x[0] <= xr <= x[-1] else "n/a")
            lines.append(f"| {LABELS[method]} | " + " | ".join(cells) + " |")
    (out / "gain_equal_cost.md").write_text("\n".join(lines) + "\n")

    lines = []
    for enc in [e for e in ENC_LABELS if e in set(summary.encoder)]:
        rand = summary[(summary.encoder == enc) & (summary.method == "random")].sort_values("n_labeled")
        rx, ry = np.log2(rand.n_labeled.to_numpy(dtype=float)), rand.miou_mean.to_numpy()
        lines.append(f"\n**{ENC_LABELS.get(enc, enc)}**: images Random needs to match the method's mIoU at each budget\n")
        lines += ["| Method | " + " | ".join(str(b) for b in budgets) + " |", "|" + "---|" * (len(budgets) + 1)]
        for method in methods:
            s = summary[(summary.encoder == enc) & (summary.method == method)].sort_values("n_labeled")
            if s.empty or method == "random":
                continue
            cells = []
            for b, y in zip(s.n_labeled, s.miou_mean):
                if y < ry[0] or y > np.maximum.accumulate(ry)[-1]:
                    cells.append("< 21" if y < ry[0] else "> 672")
                    continue
                k = int(np.searchsorted(np.maximum.accumulate(ry), y))
                k = min(max(k, 1), len(ry) - 1)
                eq = 2 ** (rx[k - 1] + (y - ry[k - 1]) / (ry[k] - ry[k - 1]) * (rx[k] - rx[k - 1]))
                cells.append(f"{eq:.0f}")
            lines.append(f"| {LABELS[method]} | " + " | ".join(cells) + " |")
    (out / "random_equivalent.md").write_text("\n".join(lines) + "\n")

    lines = []
    cols = [("worst5_iou", "worst-5 IoU", 100), ("mean_class_acc", "mean class acc", 100), ("ece", "ECE", 100),
            ("classes_in_L", "classes in L", 1), ("min_class_images", "min images/class", 1),
            ("instances_cum", "instances in L", 1), ("outline_cum", "outline px in L (k)", 1e-3),
            ("select_s", "selection s", 1)]
    for enc in summary.encoder.unique():
        for b in (budgets[0], budgets[2], budgets[-1]):
            lines.append(f"\n**{ENC_LABELS.get(enc, enc)}, |L| = {b}**\n")
            lines += ["| Method | " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * (len(cols) + 1)]
            for method in methods:
                s = summary[(summary.encoder == enc) & (summary.method == method) & (summary.n_labeled == b)]
                if s.empty:
                    continue
                s = s.iloc[0]
                lines.append(f"| {LABELS[method]} | " + " | ".join(
                    f"{s[c + '_mean'] * k:.1f}" for c, _, k in cols) + " |")
    (out / "complementary.md").write_text("\n".join(lines) + "\n")


def curve_panel(ax, summary, enc, methods, x="n_labeled", y="miou", upper=None, budgets=None):
    for method in methods:
        s = summary[(summary.encoder == enc) & (summary.method == method)].sort_values("n_labeled")
        if s.empty:
            continue
        main = method in REQUIRED
        xv = s[f"{x}_mean"] if x != "n_labeled" else s[x]
        ax.plot(xv, s[f"{y}_mean"] * 100, marker="o", ms=3, lw=2.2 if main else 1.2,
                ls="-" if main else "--", color=COLORS[method], label=LABELS[method])
        ax.fill_between(xv, (s[f"{y}_mean"] - s[f"{y}_std"].fillna(0)) * 100,
                        (s[f"{y}_mean"] + s[f"{y}_std"].fillna(0)) * 100, color=COLORS[method], alpha=0.12)
    if upper is not None:
        ax.axhline(upper * 100, color="black", ls=":", lw=1, label="full train split")
    ax.set_xscale("log", base=2)
    if budgets is not None:
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
    ax.grid(alpha=0.3)
    ax.set_title(ENC_LABELS.get(enc, enc))


def figures(summary, runs, upper, selections, budgets, methods, stats, voc, out):
    out.mkdir(parents=True, exist_ok=True)
    encs = [e for e in ENC_LABELS if e in set(summary.encoder)]
    for name, ms in (("learning_curves_required", [m for m in REQUIRED if m in methods]), ("learning_curves_all", methods)):
        fig, axes = plt.subplots(1, len(encs), figsize=(5.2 * len(encs), 4.2), sharey=True)
        for ax, enc in zip(np.atleast_1d(axes), encs):
            curve_panel(ax, summary, enc, ms, upper=upper.loc[enc, "mean"], budgets=budgets)
            ax.set_xlabel("labelled images (log scale)")
        np.atleast_1d(axes)[0].set_ylabel("val mIoU, %")
        np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=120)
        plt.close(fig)

    fig, axes = plt.subplots(1, len(encs), figsize=(5.2 * len(encs), 3.8), sharey=True)
    for ax, enc in zip(np.atleast_1d(axes), encs):
        rand = summary[(summary.encoder == enc) & (summary.method == "random")].set_index("n_labeled")["miou_mean"]
        for method in methods:
            if method == "random":
                continue
            s = summary[(summary.encoder == enc) & (summary.method == method)].set_index("n_labeled")["miou_mean"]
            if s.empty:
                continue
            ax.plot(s.index, (s - rand) * 100, marker="o", ms=3, color=COLORS[method], label=LABELS[method],
                    lw=2.2 if method in REQUIRED else 1.2, ls="-" if method in REQUIRED else "--")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_title(ENC_LABELS.get(enc, enc))
        ax.set_xlabel("labelled images")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("mIoU − Random mIoU, points")
    np.atleast_1d(axes)[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "gain_over_random.png", dpi=120)
    plt.close(fig)

    for x, label in (("outline_cum", "cumulative instance outline length in L, px"), ("instances_cum", "instances in L")):
        fig, axes = plt.subplots(1, len(encs), figsize=(5.2 * len(encs), 4.0), sharey=True)
        for ax, enc in zip(np.atleast_1d(axes), encs):
            curve_panel(ax, summary, enc, methods, x=x)
            ax.set_xlabel(label + " (log)")
        np.atleast_1d(axes)[0].set_ylabel("val mIoU, %")
        np.atleast_1d(axes)[-1].legend(fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / f"cost_{x}.png", dpi=120)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for enc in encs:
        for method, ls in (("uherding_ent", "-"), ("uherding_bald", "--")):
            s = summary[(summary.encoder == enc) & (summary.method == method)].sort_values("n_labeled")
            if s.empty:
                continue
            for ax, col in zip(axes, ("sigma", "tau")):
                ax.plot(s.n_labeled, s[f"{col}_mean"], marker="o", ms=3, ls=ls, label=f"{ENC_LABELS.get(enc, enc)}, {LABELS[method]}")
        mh = summary[(summary.encoder == enc) & (summary.method == "maxherding")]
        if not mh.empty:
            axes[0].axhline(mh.sigma_mean.iloc[0], lw=0.8, ls=":", color="gray")
    for ax, title in zip(axes, ("σ* = min distance between labelled embeddings\n(dotted: MaxHerding median σ)",
                                "τ* = argmin ECE on out-of-fold predictions of L")):
        ax.set_xscale("log", base=2)
        ax.set_xticks(budgets)
        ax.set_xticklabels([str(b) for b in budgets])
        ax.set_xlabel("|L| after the batch")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "sigma_tau.png", dpi=120)
    plt.close(fig)

    cls_cols = [f"px_{c}" for c in CLASSES[1:]]
    present = stats[cls_cols].to_numpy() > 0
    pool_frac = present.mean(0)
    for b in (budgets[2], budgets[-1]):
        fig, axes = plt.subplots(len(encs), 1, figsize=(13, 3.2 * len(encs)), squeeze=False)
        for ax, enc in zip(axes[:, 0], encs):
            width = 0.8 / (len(methods) + 1)
            ax.bar(np.arange(20) - 0.4, pool_frac, width, color="black", label="pool", align="edge")
            for k, method in enumerate(methods):
                sel = selections.get((enc, method, 0))
                if sel is None:
                    continue
                labeled = [i for s in sel for i in s["indices"]][:b]
                ax.bar(np.arange(20) - 0.4 + width * (k + 1), present[labeled].mean(0), width,
                       color=COLORS[method], label=LABELS[method], align="edge")
            ax.set_xticks(np.arange(20))
            ax.set_xticklabels(CLASSES[1:], rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("share of images\ncontaining class")
            ax.set_title(f"{ENC_LABELS.get(enc, enc)}: class distribution of L at |L| = {b} (seed 0) vs pool", fontsize=9)
        axes[0, 0].legend(fontsize=6, ncol=5)
        fig.tight_layout()
        fig.savefig(out / f"class_distribution_{b}.png", dpi=110)
        plt.close(fig)

    enc = encs[0]
    show = [(m, 0) for m in ("random", "maxherding", "typiclust", "probcover") if (enc, m, 0) in selections] + \
           [(m, 1) for m in ("unc_ent", "uherding_ent", "badge") if (enc, m, 0) in selections]
    fig, axes = plt.subplots(len(show), 21, figsize=(21 * 0.9, len(show) * 0.95))
    for row, (method, r) in enumerate(show):
        sel = selections.get((enc, method, 0))
        ids = next(s["ids"] for s in sel if s["round"] == r)
        for col in range(21):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if col < len(ids):
                ax.imshow(voc.image(ids[col]).resize((96, 96)))
        axes[row, 0].set_ylabel(f"{LABELS[method]}\nround {r}", fontsize=6, rotation=0, ha="right", va="center")
    fig.suptitle(f"First selected batch (21 images), {ENC_LABELS.get(enc, enc)}, seed 0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "first_batches.png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--runs", default="results/runs")
    parser.add_argument("--out", default="results")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, parse_overrides(args.set))
    out = Path(args.out)
    budgets = cfg["al"]["budgets"]
    runs, full, selections = load_runs(args.runs)
    stats = pd.read_csv("results/pool_stats.csv")
    runs = add_post_hoc(runs, selections, stats)
    methods = [m for m in cfg["al"]["methods"] if m in set(runs.method)]
    summary, aubcs, upper = summarise(runs, full, budgets)
    summary.to_csv(out / "summary.csv", index=False)
    aubcs.to_csv(out / "aubc.csv", index=False)
    tables(summary, aubcs, upper, budgets, methods, out / "tables")
    figures(summary, runs, upper, selections, budgets, methods, stats, VOC(cfg["data"]["root"]), out / "figures")
    print((out / "tables" / "miou.md").read_text())
    print((out / "tables" / "gain.md").read_text())


if __name__ == "__main__":
    main()
