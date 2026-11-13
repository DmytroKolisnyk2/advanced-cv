import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.metric import COLS, SIEVES, is_valid

RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
MAIN_FAMILIES = ["cnn", "vit", "ssl"]
SETUP_KEYS = ("opt", "lr", "layer_decay", "norm", "aug", "sampler", "batch", "mode", "head", "features", "img",
              "tile_mm")


def collect():
    if (RESULTS / "lb.csv").exists():
        lb = pd.read_csv(RESULTS / "lb.csv")
    else:
        lb = pd.DataFrame(columns=["name", "public", "private"])
    lb = lb.drop_duplicates("name", keep="last").set_index("name")

    rows = []
    for path in sorted((RESULTS / "exps").glob("*/metrics.json")):
        m = json.loads(path.read_text())
        cfg_path = path.parent / "config.json"
        cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        rob = m.get("robustness", {})
        controls = m.get("controls", {})
        setup = ", ".join(f"{k}={cfg[k]}" for k in SETUP_KEYS if cfg.get(k) not in (None, ""))

        rows.append({
            "name": m["name"],
            "family": m.get("family"),
            "arch": cfg.get("arch", ""),
            "setup": setup,
            "cv_mean": m["cv_mean"],
            "cv_std": m["cv_std"],
            "D50_err_dec": m.get("D50"),
            "D10_err_dec": m.get("D10"),
            "lb_public": lb.public.get(m["name"], np.nan) if len(lb) else np.nan,
            "lb_private": lb.private.get(m["name"], np.nan) if len(lb) else np.nan,
            "ctrl_shuffle": controls.get("shuffle"),
            "ctrl_grey": controls.get("grey"),
            "scale_ref": rob.get("scale_ref"),
            "res_0.5": rob.get("resolution_0.5"),
            "res_0.25": rob.get("resolution_0.25"),
            "ppm_x0.5": rob.get("ppm_error_0.5"),
            "ppm_x2": rob.get("ppm_error_2"),
            "cka": m.get("cka_base_vs_tuned"),
            "gpu": m.get("gpu"),
            "gpu_hours": m.get("gpu_hours"),
            "peak_mem_gb": m.get("peak_mem_gb"),
            "params_m": m.get("params_m"),
            "trainable_m": m.get("trainable_m"),
        })
    return pd.DataFrame(rows)


def fmt_table(df, cols):
    table = df[cols].copy()
    table.insert(1, "CV (mean ± std)", [f"{a:.3f} ± {b:.3f}" for a, b in zip(df.cv_mean, df.cv_std)])
    table = table.drop(columns=[c for c in ("cv_mean", "cv_std") if c in table])
    return table.to_markdown(index=False, floatfmt=".3f")


def plots(df):
    FIGURES.mkdir(parents=True, exist_ok=True)
    labels = pd.read_csv(RESULTS / "data/labels.csv")
    curves_path = RESULTS / "eda/curves.csv"
    curves = pd.read_csv(curves_path) if curves_path.exists() else None

    fig, ax = plt.subplots(figsize=(7, 4))
    colours = {"fine": "tab:brown", "sand": "tab:orange", "gravel": "tab:gray"}
    for i, row in labels.iterrows():
        colour = colours.get(curves["class"].iloc[i], "k") if curves is not None else "k"
        ax.semilogx(SIEVES, row.iloc[1:].to_numpy(float), color=colour, alpha=0.7)
    ax.set(xlabel="grain diameter [mm]", ylabel="% passing", title="Training grading curves (colour = soil class)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES / "eda_curves.png", dpi=110)
    plt.close(fig)

    with_robustness = df[df.family.isin(MAIN_FAMILIES) & df.scale_ref.notna()]
    if len(with_robustness):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for fam, group in with_robustness.groupby("family"):
            best = group.loc[group.cv_mean.idxmin()]
            rob = json.loads((RESULTS / "exps" / best["name"] / "metrics.json").read_text())["robustness"]
            label = f"{fam}: {best['name']}"

            res_x = [0.25, 0.5, 1.0]
            res_y = [rob.get("resolution_0.25"), rob.get("resolution_0.5"), rob.get("scale_ref")]
            axes[0].plot(res_x, res_y, "o-", label=label)

            err_x = [0.5, 0.71, 1.0, 1.41, 2.0]
            err_y = [rob.get("ppm_error_0.5"), rob.get("ppm_error_0.71"), rob.get("scale_ref"),
                     rob.get("ppm_error_1.41"), rob.get("ppm_error_2")]
            axes[1].plot(err_x, err_y, "o-", label=label)

        axes[0].set(xscale="log", xlabel="pixel density relative to the cache (correct ppm)", ylabel="CV EMD",
                    title="Same photo, fewer pixels per mm")
        axes[1].set(xscale="log", xlabel="ppm error factor (pipeline believes ppm × k)", ylabel="CV EMD",
                    title="Mis-calibrated scale")
        for ax in axes:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "scale_robustness.png", dpi=110)
        plt.close(fig)

    names = [n for n in df.name if (RESULTS / "exps" / n / "train_log.json").exists()]
    if names:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for ax, fam in zip(axes, MAIN_FAMILIES):
            runs = df[(df.family == fam) & df.name.isin(names)].sort_values("cv_mean").name[:6]
            for n in runs:
                log = json.loads((RESULTS / "exps" / n / "train_log.json").read_text())["0"]
                steps = pd.DataFrame(log)
                steps = steps[steps.stage == steps.stage.iloc[-1]]
                ax.plot(steps.step, steps.loss.rolling(5, min_periods=1).mean(), label=n)
            ax.set(title=f"{fam}: fold-0 training EMD", xlabel="step", ylabel="train EMD (smoothed)")
            ax.legend(fontsize=6)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES / "training_curves.png", dpi=110)
        plt.close(fig)

    for path in (RESULTS / "exps").glob("da_*/dino_log.json"):
        info = json.loads(path.read_text())
        log = pd.DataFrame(info["log"])
        fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))

        losses = log.dropna(subset=["loss"]) if "loss" in log else log
        ax[0].plot(losses.step, losses.loss, label="DINO loss")
        ax[0].plot(losses.step, losses.teacher_entropy, label="teacher entropy")
        ax[0].legend()
        ax[0].set(xlabel="step", title=f"{path.parent.name}: continued DINO")

        if "probe_ridge_cv" in log:
            probes = log.dropna(subset=["probe_ridge_cv"])
            if len(probes):
                ax[1].plot(probes.step, probes.probe_ridge_cv, "o-")
        ax[1].set(xlabel="step", ylabel="ridge CV EMD (frozen teacher)", title="downstream probe during adaptation")

        for a in ax:
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(FIGURES / f"{path.parent.name}_curves.png", dpi=110)
        plt.close(fig)

    if curves is not None:
        main_runs = df[df.family.isin(MAIN_FAMILIES)]
        best = {fam: g.loc[g.cv_mean.idxmin(), "name"] for fam, g in main_runs.groupby("family")}
        rows = []
        for fam, name in best.items():
            per_sample = json.loads((RESULTS / "exps" / name / "metrics.json").read_text())["per_sample"]
            for sid, e in per_sample.items():
                rows.append({"family": fam, "sample_id": sid, "emd": e})
        errors = pd.DataFrame(rows).merge(curves[["sample_id", "class"]])
        errors.groupby(["class", "family"]).emd.mean().unstack().round(2).to_csv(RESULTS / "error_by_class.csv")


def main():
    df = collect().sort_values(["family", "cv_mean"])
    df.to_csv(RESULTS / "results.csv", index=False)
    compute_cols = ["name", "family", "gpu", "gpu_hours", "peak_mem_gb", "params_m", "trainable_m"]
    df[compute_cols].to_csv(RESULTS / "compute_log.csv", index=False)

    parts = [
        "# Results\n",
        "CV = mean ± std over the 6 group folds of the per-sample log-EMD (lower is better). "
        "LB = Kaggle public leaderboard (private is hidden until the competition ends).\n",
    ]
    main_cols = ["name", "cv_mean", "cv_std", "D50_err_dec", "lb_public", "gpu_hours", "peak_mem_gb", "setup"]
    sections = [
        ("baseline", "Baselines and shortcut controls"),
        ("cnn", "Part 1 — CNNs"),
        ("vit", "Part 2 — ViTs"),
        ("ssl", "Part 3 — self-supervised encoders"),
        ("ensemble", "Part 7 — ensembles"),
    ]
    for fam, title in sections:
        sub = df[df.family == fam]
        if len(sub):
            cols = main_cols + (["cka"] if fam == "ssl" else [])
            parts += [f"\n## {title}\n", fmt_table(sub, cols), ""]

    rob = df[df.scale_ref.notna()]
    if len(rob):
        rob_cols = ["name", "cv_mean", "ctrl_shuffle", "ctrl_grey", "scale_ref", "res_0.5", "res_0.25",
                    "ppm_x0.5", "ppm_x2"]
        parts += ["\n## Controls and scale robustness (CV EMD)\n",
                  rob[rob_cols].to_markdown(index=False, floatfmt=".2f")]
    (RESULTS / "tables.md").write_text("\n".join(parts) + "\n")

    plots(df)

    final_path = RESULTS / "final_choice.json"
    if final_path.exists():
        name = json.loads(final_path.read_text())["name"]
        sub = pd.read_csv(RESULTS / "exps" / name / "test.csv")
        sub = sub[["sample_id"] + COLS]
        assert is_valid(sub[COLS].to_numpy(float)), "final submission is not a valid curve set"
        (RESULTS / "submissions").mkdir(exist_ok=True)
        sub.round(4).to_csv(RESULTS / "submissions/final.csv", index=False)
        print("final submission:", name)

    print((RESULTS / "tables.md").read_text()[:3000])


if __name__ == "__main__":
    main()
