"""Tables and figures for the report from results/runs/*/*.

    python scripts/report.py summary        # results/tables/summary.{csv,md}
    python scripts/report.py curves         # train/val loss and AUC per epoch for each fold
    python scripts/report.py lb             # CV vs public AUC scatter and correlation
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import pearsonr, spearmanr  # noqa: E402

RUNS, TAB, FIG = Path("results/runs"), Path("results/tables"), Path("results/figures")
ORDER = ["meanpool_lr", "maxpool_lr", "meanpool_mlp", "maxpool_mlp", "maxmil", "abmil", "clam_sb", "dsmil", "transmil",
         "asmil", "asmil_frozen_anchor", "ours", "ours_no_spatial", "ours_no_topk", "ours_no_drop", "ours_spatial_only",
         "ours_topk_only", "abmil_drop_only"]


def pm(m, s, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}"


def summary():
    rows = []
    for f in sorted(RUNS.glob("*/*/summary.json")):
        s = json.load(open(f))
        rows.append({"encoder": s["encoder"], "run": s["run"], "seeds": s["n_seeds"],
                     "cv_auc": s["cv_auc_mean"], "cv_auc_std_seeds": s["cv_auc_std_seeds"],
                     "cv_auc_std_folds": s["cv_auc_std_folds"], "oof_auc": s["oof_auc_mean"],
                     "seed_ens_auc": s["oof_seed_ensemble_auc"], "pr_auc": s["oof_pr_auc_mean"],
                     "bal_acc": s["oof_bal_acc_mean"], "f1": s["oof_f1_mean"], "spec@sens95": s["oof_spec_at_sens95_mean"],
                     "brier": s["oof_brier_mean"], "auc_c0": s["oof_auc_c0_mean"], "auc_c1": s["oof_auc_c1_mean"],
                     "time_per_fold_s": s["train_time_s_per_fold"], "peak_mem_mb": s.get("peak_mem_mb"),
                     "params": s.get("n_params")})
    df = pd.DataFrame(rows)
    log = Path("results/submissions/log.csv")
    if log.exists():
        lb = pd.read_csv(log)
        lb = lb[lb.runs.str.count(r"\+") == 0].drop_duplicates("runs", keep="last")
        df = df.merge(lb[["runs", "public_auc"] + (["private_auc"] if "private_auc" in lb else [])].rename(
            columns={"runs": "key"}), how="left", left_on=df.encoder + "/" + df.run, right_on="key").drop(columns="key")
    df["order"] = df.run.map({r: i for i, r in enumerate(ORDER)}).fillna(99)
    df = df.sort_values(["order", "encoder"]).drop(columns="order")
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "summary.csv", index=False)
    md = df.copy()
    md["CV AUC (mean ± std over seeds)"] = [pm(a, b) for a, b in zip(df.cv_auc, df.cv_auc_std_seeds)]
    md["fold std"] = df.cv_auc_std_folds.map("{:.3f}".format)
    for c in ["pr_auc", "bal_acc", "f1", "spec@sens95", "brier", "auc_c0", "auc_c1", "seed_ens_auc"]:
        md[c] = df[c].map("{:.3f}".format)
    md["time/fold (s)"] = df.time_per_fold_s.map("{:.0f}".format)
    md["GPU MB"] = df.peak_mem_mb.map(lambda v: "" if pd.isna(v) else f"{v:.0f}")
    cols = ["encoder", "run", "CV AUC (mean ± std over seeds)", "fold std", "seed_ens_auc", "pr_auc", "bal_acc", "f1",
            "spec@sens95", "brier", "auc_c0", "auc_c1", "time/fold (s)", "GPU MB"]
    if "public_auc" in md:
        md["public"] = df.public_auc.map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
        cols.append("public")
    (TAB / "summary.md").write_text(md[cols].to_markdown(index=False))
    print(md[cols].to_string(index=False))
    return df


def curves(runs=None, seed=0):
    out = FIG / "curves"
    out.mkdir(parents=True, exist_ok=True)
    for h in sorted(RUNS.glob("*/*/history.csv")):
        enc, run = h.parts[-3], h.parts[-2]
        if runs and run not in runs:
            continue
        d = pd.read_csv(h)
        d = d[d.seed == seed]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4))
        for f, g in d.groupby("fold"):
            ax[0].plot(g.epoch, g.train_loss, c=f"C{f}", ls="--", lw=1)
            ax[0].plot(g.epoch, g.val_loss, c=f"C{f}", lw=1.5, label=f"fold {f}")
            ax[1].plot(g.epoch, g.train_auc, c=f"C{f}", ls="--", lw=1)
            ax[1].plot(g.epoch, g.val_auc, c=f"C{f}", lw=1.5)
        ax[0].set_title(f"{enc} / {run}: loss (dashed train, solid val), seed {seed}")
        ax[1].set_title("AUC (dashed train, solid val)")
        ax[0].set_xlabel("epoch")
        ax[1].set_xlabel("epoch")
        ax[0].legend(fontsize=8)
        ax[1].set_ylim(0.4, 1.01)
        fig.tight_layout()
        fig.savefig(out / f"{enc}_{run}.png", dpi=100)
        plt.close(fig)


def lb():
    log = pd.read_csv("results/submissions/log.csv").dropna(subset=["public_auc"])
    x, y = log.cv_auc_oof_ensemble, log.public_auc
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.scatter(x, y)
    for _, r in log.iterrows():
        ax.annotate(r["name"], (r.cv_auc_oof_ensemble, r.public_auc), fontsize=7)
    lo, hi = min(x.min(), y.min()) - 0.01, 1.0
    ax.plot([lo, hi], [lo, hi], "k:", lw=1)
    ax.set_xlabel("CV AUC (OOF, seed ensemble, 270 slides)")
    ax.set_ylabel("public LB AUC (38 slides)")
    r_p = pearsonr(x, y)[0] if len(log) > 2 else np.nan
    r_s = spearmanr(x, y)[0] if len(log) > 2 else np.nan
    ax.set_title(f"CV vs public: Pearson {r_p:.2f}, Spearman {r_s:.2f} (n={len(log)})")
    fig.tight_layout()
    (FIG / "lb").mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "lb" / "cv_vs_public.png", dpi=120)
    print(f"n={len(log)} pearson={r_p:.3f} spearman={r_s:.3f}")
    if "private_auc" in log and log.private_auc.notna().sum() > 2:
        z = log.dropna(subset=["private_auc"])
        print("private vs CV  spearman", spearmanr(z.cv_auc_oof_ensemble, z.private_auc)[0],
              " private vs public spearman", spearmanr(z.public_auc, z.private_auc)[0])


if __name__ == "__main__":
    {"summary": summary, "curves": curves, "lb": lb}[sys.argv[1]]()
