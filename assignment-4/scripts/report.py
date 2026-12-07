"""Tables and figures for the report from results/runs/*/*.

    python scripts/report.py summary        # results/tables/summary.{csv,md}
    python scripts/report.py curves         # train/val loss and AUC per epoch for each fold
    python scripts/report.py lb             # CV vs public AUC scatter and correlation
    python scripts/report.py task3          # ablation table, paired comparisons, leave-one-center-out table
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
         "asmil", "asmil_frozen_anchor", "asmil_no_kd", "asmil_norm", "asmil_ln", "maxmil_gstd", "clam_sb_gstd",
         "dsmil_gstd", "transmil_gstd", "abmil_norm", "abmil_gstd", "abmil_ln", "abmil_spatial", "abmil_topk", "abmil_drop", "ours",
         "ours_no_norm", "ours_no_spatial", "ours_no_topk", "ours_no_drop"]
# Task 3: add-one-component (to ABMIL) and leave-one-component-out (from the full model) ablations
ABLATION = [("abmil", "ABMIL (base)"), ("abmil_norm", "+ slide_norm"), ("abmil_spatial", "+ spatial"),
            ("abmil_topk", "+ top-k branch"), ("abmil_drop", "+ patch_drop"), ("ours", "full model (all four)"),
            ("ours_no_norm", "full − slide_norm"), ("ours_no_spatial", "full − spatial"), ("ours_no_topk", "full − top-k"),
            ("ours_no_drop", "full − patch_drop")]
BEST_T2 = {"resnet50": "transmil", "uni": "maxmil"}  # best Task 2 method by CV AUC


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
    (TAB / "summary.md").write_text(md[cols].to_markdown(index=False, disable_numparse=True))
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
    ns = log[log.public_auc < 1]
    r_ns = spearmanr(ns.cv_auc_oof_ensemble, ns.public_auc)[0] if len(ns) > 2 else np.nan
    t = log.sort_values("cv_auc_oof_ensemble", ascending=False)
    md = pd.DataFrame({"submission": t["name"], "runs": t.runs.str.replace("+", " + ", regex=False),
                       "CV AUC (OOF, as submitted)": t.cv_auc_oof_ensemble.map("{:.3f}".format),
                       "CV AUC (fold mean)": t.cv_auc_fold_mean.map("{:.3f}".format),
                       "public AUC": t.public_auc.map("{:.3f}".format),
                       "private AUC": t.private_auc.map(lambda v: "" if pd.isna(v) else f"{v:.3f}")})
    text = (md.to_markdown(index=False, disable_numparse=True) + f"\n\nCV vs public over {len(log)} submissions: Pearson {r_p:.2f}, "
            f"Spearman {r_s:.2f}; over the {len(ns)} submissions below 1.000: Spearman {r_ns:.2f}. "
            f"Mean public − CV for those: {(ns.public_auc - ns.cv_auc_oof_ensemble).mean():+.3f}.")
    (TAB / "lb.md").write_text(text)
    print(text)
    if "private_auc" in log and log.private_auc.notna().sum() > 2:
        z = log.dropna(subset=["private_auc"])
        print("private vs CV  spearman", spearmanr(z.cv_auc_oof_ensemble, z.private_auc)[0],
              " private vs public spearman", spearmanr(z.public_auc, z.private_auc)[0])


def _fold(root, enc, run):
    f = root / enc / run / "fold_metrics.csv"
    return pd.read_csv(f) if f.exists() else None


def _oof_mean(root, enc, run):
    o = pd.read_csv(root / enc / run / "oof.csv")
    return o.groupby("slide_id").agg(label=("label", "first"), center=("center", "first"), prob=("prob", "mean"))


def paired(enc, a, b, root=RUNS, n_boot=2000):
    """a minus b on the same (seed, fold) pairs, plus a paired slide bootstrap of the seed-ensemble OOF AUC."""
    from scipy.stats import wilcoxon
    from sklearn.metrics import roc_auc_score
    fa, fb = _fold(root, enc, a), _fold(root, enc, b)
    if fa is None or fb is None:
        return None
    m = fa.merge(fb, on=["seed", "fold"], suffixes=("_a", "_b"))
    d = m.auc_a - m.auc_b
    try:
        p_w = wilcoxon(d).pvalue if (d != 0).any() else 1.0
    except ValueError:
        p_w = np.nan
    oa, ob = _oof_mean(root, enc, a), _oof_mean(root, enc, b).reindex(_oof_mean(root, enc, a).index)
    y, pa, pb = oa.label.values, oa.prob.values, ob.prob.values
    rng = np.random.default_rng(0)
    boots = [np.nan]
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        boots.append(roc_auc_score(y[i], pa[i]) - roc_auc_score(y[i], pb[i]))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5]) if n_boot else (np.nan, np.nan)
    fold_std = m.groupby("seed").auc_a.std().mean()  # fold-to-fold std of a, averaged over seeds
    return {"delta_auc": d.mean(), "delta_sd": d.std(), "se": d.std() / np.sqrt(len(d)), "wins": int((d > 0).sum()),
            "ties": int((d == 0).sum()), "losses": int((d < 0).sum()), "wilcoxon_p": p_w, "fold_std_a": fold_std,
            "exceeds_fold_std": abs(d.mean()) > fold_std, "oof_delta": roc_auc_score(y, pa) - roc_auc_score(y, pb),
            "boot_lo": lo, "boot_hi": hi}


def _row(root, enc, run):
    f = root / enc / run / "summary.json"
    if not f.exists():
        return None
    s = json.load(open(f))
    return {"cv_auc": s["cv_auc_mean"], "seed_std": s["cv_auc_std_seeds"], "fold_std": s["cv_auc_std_folds"],
            "pr_auc": s["oof_pr_auc_mean"], "spec@sens95": s["oof_spec_at_sens95_mean"], "brier": s["oof_brier_mean"],
            "nll": s["oof_nll_mean"], "auc_c0": s["oof_auc_c0_mean"], "auc_c1": s["oof_auc_c1_mean"],
            "time_s": s["train_time_s_per_fold"], "params": s.get("n_params")}


def ablation_figure():
    """Paired AUC differences of every ablation variant vs ABMIL: one dot per (seed, fold), bar = mean."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for ax, enc in zip(axes, ("resnet50", "uni")):
        base = _fold(RUNS, enc, "abmil")
        labels = []
        for i, (run, label) in enumerate([r for r in ABLATION if r[0] != "abmil"]):
            f = _fold(RUNS, enc, run)
            if f is None:
                continue
            d = f.merge(base, on=["seed", "fold"], suffixes=("", "_b"))
            dd = (d.auc - d.auc_b).values
            y = len(labels)
            jitter = np.random.default_rng(i).uniform(-0.18, 0.18, len(dd))
            ax.scatter(dd, y + jitter, s=22, color="#257de0", alpha=0.75, edgecolor="white", linewidth=0.6, zorder=3)
            ax.plot([dd.mean()] * 2, [y - 0.32, y + 0.32], color="#191919", lw=2.5, zorder=4)
            ax.text(1.01, y, f"{dd.mean():+.3f}", fontsize=8, color="#191919", ha="left", va="center",
                    transform=ax.get_yaxis_transform())  # mean, in a column right of the plot
            labels.append(label)
        ax.axvline(0, color="#999999", lw=1, zorder=1)
        ax.axhline(3.5, color="#dddddd", lw=1, zorder=1)
        ax.set_yticks(range(len(labels)), labels, fontsize=8)
        ax.invert_yaxis()
        ax.grid(axis="x", color="#eeeeee", lw=0.8, zorder=0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_xlabel("fold AUC minus ABMIL fold AUC (same seed and fold)")
        ax.set_title(f"{enc}: 15 paired differences per variant (bar and number = mean)", fontsize=10)
    fig.tight_layout(w_pad=4)
    (FIG / "task3").mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "task3" / "ablation_paired.png", dpi=130)
    plt.close(fig)


def task3():
    TAB.mkdir(parents=True, exist_ok=True)
    out = []
    # 1. ablation table, deltas paired against ABMIL and against the full model
    rows = []
    for enc in ("resnet50", "uni"):
        for run, label in ABLATION:
            r = _row(RUNS, enc, run)
            if r is None:
                continue
            pa, pf = paired(enc, run, "abmil", n_boot=0), paired(enc, run, "ours", n_boot=0)
            rows.append({"encoder": enc, "run": run, "variant": label, **r,
                         "d_vs_abmil": pa["delta_auc"] if pa and run != "abmil" else np.nan,
                         "w/t/l_vs_abmil": f"{pa['wins']}/{pa['ties']}/{pa['losses']}" if pa and run != "abmil" else "",
                         "d_vs_full": pf["delta_auc"] if pf and run != "ours" else np.nan})
    abl = pd.DataFrame(rows)
    abl.to_csv(TAB / "task3_ablation.csv", index=False)
    md = abl.copy()
    md["CV AUC"] = [pm(a, b) for a, b in zip(abl.cv_auc, abl.seed_std)]
    for c in ("fold_std", "pr_auc", "spec@sens95", "brier", "auc_c0", "d_vs_abmil", "d_vs_full"):
        md[c] = abl[c].map(lambda v: "" if pd.isna(v) else f"{v:+.3f}" if c.startswith("d_") else f"{v:.3f}")
    md["time/fold (s)"] = abl.time_s.map("{:.0f}".format)
    cols = ["encoder", "variant", "CV AUC", "fold_std", "d_vs_abmil", "w/t/l_vs_abmil", "d_vs_full", "pr_auc",
            "spec@sens95", "brier", "auc_c0", "time/fold (s)"]
    out.append("### Ablation\n\n" + md[cols].to_markdown(index=False, disable_numparse=True))

    # 2. ours vs ASMIL vs best Task 2 method (and vs ABMIL), paired
    rows = []
    for enc in ("resnet50", "uni"):
        best = BEST_T2[enc]
        pairs = [("ours", "asmil"), ("ours", best), ("ours", "abmil"), (best, "asmil"),  # pre-registered (H13)
                 ("abmil_norm", "abmil"), ("abmil_norm", best), ("abmil_norm", "asmil"),  # the component that works
                 ("ours_no_spatial", "ours"), ("abmil_spatial", "abmil"), ("asmil_norm", "asmil"),
                 ("asmil_ln", "asmil"),
                 ("abmil_gstd", "abmil"), ("abmil_ln", "abmil"),  # H16: normalisation controls
                 ("abmil_norm", "abmil_gstd"), ("abmil_norm", "abmil_ln"),
                 ("maxmil_gstd", "maxmil"), ("clam_sb_gstd", "clam_sb"), ("dsmil_gstd", "dsmil"),  # H17
                 ("transmil_gstd", "transmil"), ("transmil_gstd", "abmil_gstd"), ("maxmil_gstd", "abmil_gstd")]
        for a_, b_ in pairs:
            p = paired(enc, a_, b_)
            if p:
                rows.append({"encoder": enc, "comparison": f"{a_} − {b_}", **p})
    cmp_ = pd.DataFrame(rows)
    cmp_.to_csv(TAB / "task3_comparison.csv", index=False)
    if len(cmp_):
        md = cmp_.copy()
        md["Δ AUC (15 seed×fold pairs)"] = [f"{a:+.4f} ± {b:.4f}" for a, b in zip(cmp_.delta_auc, cmp_.se)]
        md["fold std"] = cmp_.fold_std_a.map("{:.4f}".format)
        md["w/t/l"] = [f"{a}/{b}/{c}" for a, b, c in zip(cmp_.wins, cmp_.ties, cmp_.losses)]
        md["Wilcoxon p"] = cmp_.wilcoxon_p.map("{:.3f}".format)
        md["OOF Δ [95% bootstrap CI]"] = [f"{a:+.4f} [{lo:+.4f}, {hi:+.4f}]" for a, lo, hi in
                                          zip(cmp_.oof_delta, cmp_.boot_lo, cmp_.boot_hi)]
        md["Δ beyond fold std"] = cmp_.exceeds_fold_std.map({True: "yes", False: "no"})
        out.append("### Paired comparisons (Δ = first − second; ± is the standard error over the 15 pairs; fold std ="
                   " std of the first run's fold AUCs within a seed, averaged over seeds)\n\n" + md[
            ["encoder", "comparison", "Δ AUC (15 seed×fold pairs)", "fold std", "Δ beyond fold std", "w/t/l",
             "Wilcoxon p", "OOF Δ [95% bootstrap CI]"]].to_markdown(index=False, disable_numparse=True))

    # 3. leave-one-center-out: fold f = trained on the other center, evaluated on center f
    loco = Path("results/runs_loco")
    rows = []
    for f in sorted(loco.glob("*/*/fold_metrics.csv")):
        enc, run = f.parts[-3], f.parts[-2]
        d = pd.read_csv(f)
        g = d.groupby("fold")
        r = {"encoder": enc, "run": run}
        for c in (0, 1):
            if c in g.groups:
                x = g.get_group(c)
                r[f"test_c{c}_auc"] = x.auc.mean()
                r[f"test_c{c}_sd"] = x.auc.std()
                r[f"test_c{c}_bal_acc"] = x.bal_acc.mean()
                r[f"test_c{c}_brier"] = x.brier.mean()
        std_cv = _row(RUNS, enc, run)
        if std_cv:
            r["cv_auc_c0"], r["cv_auc_c1"] = std_cv["auc_c0"], std_cv["auc_c1"]
        rows.append(r)
    if rows:
        lo_ = pd.DataFrame(rows)
        lo_["order"] = lo_.run.map({r: i for i, r in enumerate(ORDER)}).fillna(99)
        lo_ = lo_.sort_values(["encoder", "order"]).drop(columns="order")
        lo_.to_csv(TAB / "task3_loco.csv", index=False)
        md = lo_.copy()
        for c in (0, 1):
            md[f"train c{1 - c} → test c{c}"] = [pm(a, b) for a, b in zip(lo_[f"test_c{c}_auc"], lo_[f"test_c{c}_sd"])]
            md[f"in-distribution c{c}"] = lo_.get(f"cv_auc_c{c}", pd.Series(np.nan, index=lo_.index)).map(
                lambda v: "" if pd.isna(v) else f"{v:.3f}")
            md[f"bal acc c{c}"] = lo_[f"test_c{c}_bal_acc"].map("{:.3f}".format)
        cols = ["encoder", "run", "train c1 → test c0", "in-distribution c0", "bal acc c0", "train c0 → test c1",
                "in-distribution c1", "bal acc c1"]
        out.append("### Leave-one-center-out (AUC mean ± std over 3 seeds; in-distribution = per-center OOF AUC of "
                   "the stratified CV)\n\n" + md[cols].to_markdown(index=False, disable_numparse=True))
        # paired by (seed, test center): the same 3 seeds x 2 centers for both runs
        rows = []
        for enc in sorted(lo_.encoder.unique()):
            for a_, b_ in [("abmil_norm", "abmil"), ("abmil_gstd", "abmil"), ("abmil_ln", "abmil"),
                           ("abmil_norm", "abmil_gstd"), ("abmil_norm", "abmil_ln"), ("ours", "ours_no_norm"),
                           ("abmil_norm", "transmil"), ("asmil_norm", "asmil"), ("maxmil_gstd", "maxmil"),
                           ("clam_sb_gstd", "clam_sb"), ("dsmil_gstd", "dsmil"), ("transmil_gstd", "transmil"),
                           ("maxmil_gstd", "abmil_gstd")]:
                fa, fb = loco / enc / a_ / "fold_metrics.csv", loco / enc / b_ / "fold_metrics.csv"
                if not (fa.exists() and fb.exists()):
                    continue
                m = pd.read_csv(fa).merge(pd.read_csv(fb), on=["seed", "fold"], suffixes=("_a", "_b"))
                d = m.auc_a - m.auc_b
                r = {"encoder": enc, "comparison": f"{a_} − {b_}", "pairs": len(d), "w/t/l": f"{(d > 1e-4).sum()}/"
                     f"{(d.abs() <= 1e-4).sum()}/{(d < -1e-4).sum()}"}
                for c in (0, 1):
                    dc = d[m.fold == c]
                    r[f"Δ test c{c}"] = f"{dc.mean():+.3f} ± {dc.std():.3f}" if len(dc) else ""
                rows.append(r)
        if rows:
            out.append("### Leave-one-center-out, paired (Δ = first − second, mean ± std over 3 seeds)\n\n"
                       + pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True))

    # 4. ASMIL diagnostics
    rows = []
    for enc in ("resnet50", "uni"):
        for run in ("abmil", "asmil", "asmil_frozen_anchor", "asmil_no_kd", "asmil_norm", "asmil_ln"):
            r = _row(RUNS, enc, run)
            if r:
                dev = json.load(open(RUNS / enc / run / "summary.json")).get("gpu", "")
                rows.append({"encoder": enc, "run": run, "CV AUC": pm(r["cv_auc"], r["seed_std"]),
                             "fold std": f"{r['fold_std']:.3f}", "brier": f"{r['brier']:.3f}",
                             "time/fold (s)": f"{r['time_s']:.0f}", "device": dev})
    if rows:
        out.append("### ASMIL diagnostics\n\n" + pd.DataFrame(rows).to_markdown(index=False, disable_numparse=True))
    ablation_figure()
    text = "\n\n".join(out)
    (TAB / "task3.md").write_text(text)
    print(text)


def calib():
    """H18: label-free threshold for an unseen center. On each leave-one-center-out test center the threshold is set
    so that the predicted positive rate equals the tumour prevalence of the training center (no test labels used).
    Compared with the fixed threshold 0.5 and with the best possible threshold (oracle, uses the labels)."""
    from sklearn.metrics import balanced_accuracy_score as bacc
    loco = Path("results/runs_loco")
    rows = []
    for f in sorted(loco.glob("*/*/oof.csv")):
        enc, run = f.parts[-3], f.parts[-2]
        d = pd.read_csv(f)
        for (seed, c), g in d.groupby(["seed", "fold"]):
            y, p = g.label.values, g.prob.values
            tr = d[(d.seed == seed) & (d.fold != c)]
            prev = tr.label.mean() if len(tr) else np.nan  # training center = the other fold's test set
            t = np.quantile(p, 1 - prev)
            ts = np.unique(np.concatenate([p, [0.5]]))
            rows.append({"encoder": enc, "run": run, "seed": seed, "test_center": c, "prev_train": prev,
                         "pos_rate_05": (p > 0.5).mean(), "bal_acc_05": bacc(y, p > 0.5),
                         "bal_acc_prior": bacc(y, p > t) if np.isfinite(t) else np.nan,
                         "bal_acc_oracle": max(bacc(y, p >= u) for u in ts)})
    r = pd.DataFrame(rows)
    r.to_csv(TAB / "loco_calibration_folds.csv", index=False)
    agg = r.groupby(["encoder", "run", "test_center"])[["pos_rate_05", "bal_acc_05", "bal_acc_prior",
                                                         "bal_acc_oracle"]].mean().reset_index()
    agg["gain"] = agg.bal_acc_prior - agg.bal_acc_05
    agg["order"] = agg.run.map({x: i for i, x in enumerate(ORDER)}).fillna(99)
    agg = agg.sort_values(["encoder", "order", "test_center"]).drop(columns="order")
    agg.to_csv(TAB / "loco_calibration.csv", index=False)
    md = agg.copy()
    for c in ("pos_rate_05", "bal_acc_05", "bal_acc_prior", "bal_acc_oracle"):
        md[c] = agg[c].map("{:.3f}".format)
    md["gain"] = agg.gain.map("{:+.3f}".format)
    tot = r.assign(g=r.bal_acc_prior - r.bal_acc_05).groupby(["encoder"]).g.agg(["mean", "min", "max"])
    text = ("### Label-free threshold on the unseen center (mean over 3 seeds; the true positive rate is 0.40-0.42)\n\n"
            + md.to_markdown(index=False, disable_numparse=True)
            + "\n\nGain of the prior threshold over 0.5, per (run, seed, center):\n\n" + tot.round(3).to_markdown())
    (TAB / "loco_calibration.md").write_text(text)
    print(text)


ENSEMBLES = {
    "uni": [["maxmil"], ["abmil"], ["maxmil", "abmil"], ["maxmil", "abmil", "clam_sb"], ["maxmil", "abmil_gstd"],
            ["maxmil", "ours"], ["maxmil", "transmil", "asmil", "abmil"]],
    "resnet50": [["abmil_norm"], ["abmil_gstd"], ["abmil_ln"], ["abmil_norm", "abmil_gstd"],
                 ["abmil_norm", "abmil_gstd", "abmil_ln"], ["abmil_norm", "abmil_gstd", "abmil_ln", "ours"],
                 ["transmil_gstd"], ["abmil_gstd", "transmil_gstd"], ["abmil_norm", "abmil_gstd", "transmil_gstd"],
                 ["abmil_norm", "abmil_gstd", "abmil_ln", "transmil_gstd"], ["transmil"],
                 ["maxmil_gstd"], ["clam_sb_gstd"], ["maxmil_gstd", "abmil_gstd"], ["maxmil_gstd", "abmil_norm"],
                 ["maxmil_gstd", "abmil_norm", "abmil_gstd"], ["maxmil_gstd", "clam_sb_gstd"],
                 ["maxmil_gstd", "abmil_norm", "abmil_gstd", "clam_sb_gstd"]],
}


def ens():
    """Candidate submissions: CV AUC of the rank-averaged OOF predictions (as scripts/submit.py computes it) and the
    leave-one-center-out AUC of the same rank average, per seed and test center."""
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    loco = Path("results/runs_loco")
    rows = []
    for enc, cands in ENSEMBLES.items():
        for runs in cands:
            if not all((RUNS / enc / r / "oof.csv").exists() for r in runs):
                continue
            oofs = [pd.read_csv(RUNS / enc / r / "oof.csv").groupby("slide_id").agg(
                label=("label", "first"), prob=("prob", "mean")).sort_index() for r in runs]
            score = sum(rankdata(o.prob) / len(o) for o in oofs) / len(oofs)
            row = {"encoder": enc, "runs": " + ".join(runs), "CV AUC (OOF)": roc_auc_score(oofs[0].label, score)}
            if all((loco / enc / r / "oof.csv").exists() for r in runs):
                ds = [pd.read_csv(loco / enc / r / "oof.csv") for r in runs]
                for c in (0, 1):
                    aucs = []
                    for seed in sorted(ds[0].seed.unique()):
                        parts = [d[(d.seed == seed) & (d.fold == c)].set_index("slide_id").sort_index() for d in ds]
                        sc = sum(rankdata(x.prob) for x in parts) / len(parts)
                        aucs.append(roc_auc_score(parts[0].label, sc))
                    row[f"LOCO test c{c}"] = np.mean(aucs)
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(TAB / "ensembles.csv", index=False)
    text = "### Candidate submissions (rank average of the runs)\n\n" + r.round(3).to_markdown(index=False)
    (TAB / "ensembles.md").write_text(text)
    print(text)


PSEUDO_RUNS = ["maxmil", "abmil", "clam_sb", "dsmil", "transmil", "abmil_norm", "abmil_gstd", "abmil_ln", "ours",
               "maxmil_gstd", "clam_sb_gstd", "dsmil_gstd", "transmil_gstd", "abmil_norm+abmil_gstd",
               "maxmil_gstd+abmil_norm"]


def pseudo():
    """ResNet-50 test AUC per test center against pseudo-labels from the UNI models (mean of the UNI MaxMIL and ABMIL
    test predictions > 0.5; both score 1.000 on the public part). A proxy for the hidden labels on all 129 test
    slides, including the center-1 slides of the new scan batch (section 2.2); it is checked against the public AUC."""
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score
    t = pd.read_csv("data/test.csv").set_index("slide_id")

    def tp(enc, r):
        return pd.read_csv(RUNS / enc / r / "test_pred.csv").groupby("slide_id").prob.mean().reindex(t.index)

    u = (tp("uni", "maxmil") + tp("uni", "abmil")) / 2
    y = (u > 0.5).astype(int)
    rows = []
    for name in PSEUDO_RUNS:
        parts = [tp("resnet50", r) for r in name.split("+")]
        p = pd.Series(sum(rankdata(x) for x in parts) / len(parts), index=t.index)
        row = {"run": name.replace("+", " + "), "test AUC (all 129)": roc_auc_score(y, p)}
        for c in (0, 1):
            m = t.center == c
            row[f"test c{c}"] = roc_auc_score(y[m], p[m])
            row[f"sens@0.5 c{c}"] = (parts[0][m & (y == 1)] > 0.5).mean() if len(parts) == 1 else np.nan
        rows.append(row)
    r = pd.DataFrame(rows)
    lb_ = pd.read_csv("results/submissions/log.csv")
    lb_ = lb_[lb_.runs.str.startswith("resnet50") & lb_.public_auc.notna()]
    key = lb_.runs.str.replace("resnet50/", "").str.replace("+", " + ")
    m = lb_.assign(run=key).merge(r, on="run")
    rho, rr = spearmanr(m["test AUC (all 129)"], m.public_auc)[0], pearsonr(m["test AUC (all 129)"], m.public_auc)[0]
    r = r.merge(lb_.assign(run=key)[["run", "public_auc"]], on="run", how="left")
    r.to_csv(TAB / "test_pseudo.csv", index=False)
    text = (f"### ResNet-50 test AUC against UNI pseudo-labels ({y.sum()} of {len(y)} positive; "
            f"{int(((u > 0.2) & (u < 0.8)).sum())} with a UNI score in 0.2-0.8)\n\n"
            + r.round(3).to_markdown(index=False)
            + f"\n\nAgreement with the public AUC over {len(m)} ResNet-50 submissions: Spearman {rho:.2f}, "
              f"Pearson {rr:.2f}.\n")
    (TAB / "test_pseudo.md").write_text(text)
    print(text)


if __name__ == "__main__":
    {"summary": summary, "curves": curves, "lb": lb, "task3": task3, "calib": calib, "ens": ens, "pseudo": pseudo}[sys.argv[1]]()
