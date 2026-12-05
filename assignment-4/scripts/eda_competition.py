"""Task 1 EDA of the competition data (labels of train only; test is used without labels).

    python scripts/eda_competition.py

Needs data/{train,test}.csv and results/cache/pooled_<encoder>.npz (scripts/prep_features.py).
Writes results/tables/eda_*.csv and results/figures/eda/*.png and prints a summary.

Center shift is measured with "domain classifiers": if a logistic regression can tell the hospital from the slide
features, the features carry scanner/stain information that a slide classifier could exploit or be confused by.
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
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from camil.data import read_tables  # noqa: E402

FIG, TAB = Path("results/figures/eda"), Path("results/tables")
CENTER = {0: "center 0 (0.243 um/px)", 1: "center 1 (0.226 um/px)"}


def cv_auc(X, y, groups=None, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000))
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    p = cross_val_predict(clf, X, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p)


def batch_shift(train, test):
    """Scanner calibrations (patch side in level-0 px) inside center 1, their label rates, the train-vs-test shift
    inside one calibration, and the effect of per-slide feature standardisation on center separability."""
    z = np.load("results/cache/pooled_uni.npz")
    ps = pd.Series(z["patch_size_level0"].round(2), index=z["slide_ids"], name="patch_side")
    a = pd.concat([train.assign(split="train"), test.assign(split="test")]).join(ps, on="slide_id")
    tab = a.pivot_table(index=["split", "center", "patch_side"], columns="label", values="slide_id", aggfunc="count",
                        fill_value=0, dropna=False)
    tab.to_csv(TAB / "eda_scanner_batches.csv")
    print("scanner calibration x split x label (label -1 = test)\n", tab)
    rows = []
    for enc in ("resnet50", "uni"):
        z = np.load(f"results/cache/pooled_{enc}.npz")
        idx = {s: i for i, s in enumerate(z["slide_ids"])}
        M, S, SD = z["mean"], z["sample"].astype(np.float32), z["std"]
        t1 = [idx[s] for s in train.slide_id if ps[s] == 565.57]
        e1 = [idx[s] for s in test.slide_id if ps[s] == 565.57]
        c1 = train[train.center == 1]
        nrm = c1[c1.label == 0]
        r = {"encoder": enc,
             "train_vs_test_auc_batch_565.57": cv_auc(np.r_[M[t1], M[e1]], np.r_[np.zeros(len(t1)), np.ones(len(e1))]),
             "batch_auc_center1_normals": cv_auc(M[[idx[s] for s in nrm.slide_id]], (ps[nrm.slide_id] == 565.57).values.astype(int))}
        ti = np.array([idx[s] for s in train.slide_id])
        yc = train.center.values
        for name, X in (("raw", S[ti]), ("slide_standardised", (S[ti] - M[ti][:, None]) / (SD[ti][:, None] + 1e-6))):
            Xp = X.reshape(-1, X.shape[-1])
            yp = np.repeat(yc, X.shape[1])
            g = np.repeat(np.arange(len(ti)) % 5, X.shape[1])
            p = np.zeros(len(yp))
            for f in range(5):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=2000)).fit(Xp[g != f], yp[g != f])
                p[g == f] = clf.predict_proba(Xp[g == f])[:, 1]
            r[f"center_auc_patch_{name}"] = roc_auc_score(yp, p)
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    train, test = read_tables("data")
    out = {}

    # ---- labels, centers, bag sizes
    bal = pd.crosstab(train.center, train.label, margins=True)
    bal["pos_rate"] = bal[1] / bal["All"]
    bal.to_csv(TAB / "eda_label_balance.csv")
    print("label balance per center\n", bal, "\ntest slides per center\n", test.center.value_counts())
    sizes = pd.concat([train.assign(split="train"), test.assign(split="test", label=-1)])
    desc = sizes.groupby(["split", "center", "label"]).n_patches.describe()
    desc.to_csv(TAB / "eda_bag_sizes.csv")
    print(desc.round(0))
    out["auc_npatches_label"] = roc_auc_score(train.label, train.n_patches)
    for c in (0, 1):
        t = train[train.center == c]
        out[f"auc_npatches_label_c{c}"] = roc_auc_score(t.label, t.n_patches)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    bins = np.logspace(np.log10(sizes.n_patches.min()), np.log10(sizes.n_patches.max()), 30)
    for c in (0, 1):
        for lab, ls in ((0, "-"), (1, "--")):
            v = train[(train.center == c) & (train.label == lab)].n_patches
            ax[0].hist(v, bins, histtype="step", lw=2, ls=ls, color=f"C{c}",
                       label=f"{CENTER[c]}, {'tumour' if lab else 'normal'} (n={len(v)})")
    ax[0].set_xscale("log")
    ax[0].set_xlabel("bag size (patches per slide)")
    ax[0].set_ylabel("slides")
    ax[0].legend(fontsize=8)
    ax[0].set_title("train bag sizes by center and label")
    for c in (0, 1):
        ax[1].hist(train[train.center == c].n_patches, bins, histtype="step", lw=2, color=f"C{c}", label=f"train {CENTER[c]}")
        ax[1].hist(test[test.center == c].n_patches, bins, histtype="step", lw=2, ls=":", color=f"C{c}",
                   label=f"test {CENTER[c]}")
    ax[1].set_xscale("log")
    ax[1].legend(fontsize=8)
    ax[1].set_title("train vs test bag sizes")
    fig.tight_layout()
    fig.savefig(FIG / "bag_sizes.png", dpi=120)
    plt.close(fig)

    # ---- feature shift between centers and between train/test
    rows = []
    for enc in ("resnet50", "uni"):
        z = np.load(f"results/cache/pooled_{enc}.npz")
        idx = {s: i for i, s in enumerate(z["slide_ids"])}
        tr_i = np.array([idx[s] for s in train.slide_id])
        te_i = np.array([idx[s] for s in test.slide_id])
        M = z["mean"]
        yc = train.center.values
        r = {"encoder": enc,
             "center_auc_slide_mean": cv_auc(M[tr_i], yc),
             "center_auc_normal_slides_only": cv_auc(M[tr_i][train.label.values == 0], yc[train.label.values == 0]),
             "label_auc_slide_mean": cv_auc(M[tr_i], train.label.values)}
        # patch level: 64 random patches per slide, grouped split by slide (fold = slide fold)
        S = z["sample"].astype(np.float32)
        Xp = S[tr_i].reshape(-1, S.shape[-1])
        yp = np.repeat(yc, S.shape[1])
        grp = np.repeat(np.arange(len(tr_i)) % 5, S.shape[1])
        p = np.zeros(len(yp))
        for f in range(5):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
            clf.fit(Xp[grp != f], yp[grp != f])
            p[grp == f] = clf.predict_proba(Xp[grp == f])[:, 1]
        r["center_auc_patch"] = roc_auc_score(yp, p)
        # train vs test (adversarial validation) within each center, slide means
        for c in (0, 1):
            a = M[tr_i][yc == c]
            b = M[te_i][test.center.values == c]
            r[f"train_vs_test_auc_c{c}"] = cv_auc(np.r_[a, b], np.r_[np.zeros(len(a)), np.ones(len(b))])
        # standardised mean difference between centers, averaged over dimensions (normal slides only)
        n0, n1 = M[tr_i][(yc == 0) & (train.label.values == 0)], M[tr_i][(yc == 1) & (train.label.values == 0)]
        smd = np.abs(n0.mean(0) - n1.mean(0)) / np.sqrt(0.5 * (n0.var(0) + n1.var(0)) + 1e-8)
        r["center_smd_mean"] = float(smd.mean())
        r["center_smd_frac_gt_0.5"] = float((smd > 0.5).mean())
        rows.append(r)

        # PCA of slide means (train + test) coloured by center / label; patch PCA by center
        fig, ax = plt.subplots(1, 3, figsize=(17, 5))
        P = PCA(2, random_state=0).fit(StandardScaler().fit_transform(M)).transform(StandardScaler().fit_transform(M))
        for c in (0, 1):
            for lab, mk in ((0, "o"), (1, "^")):
                m = (yc == c) & (train.label.values == lab)
                ax[0].scatter(*P[tr_i][m].T, s=14, marker=mk, c=f"C{c}", alpha=0.7,
                              label=f"{CENTER[c]} {'tumour' if lab else 'normal'}")
            ax[0].scatter(*P[te_i][test.center.values == c].T, s=14, marker="x", c=f"C{c}", alpha=0.5,
                          label=f"test {CENTER[c]}")
        ax[0].set_title(f"{enc}: PCA of slide-mean features")
        ax[0].legend(fontsize=7)
        sub = np.random.default_rng(0).choice(len(Xp), 8000, replace=False)
        Q = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(Xp[sub]))
        for c in (0, 1):
            ax[1].scatter(*Q[yp[sub] == c].T, s=2, c=f"C{c}", alpha=0.3, label=CENTER[c])
        ax[1].legend(markerscale=5, fontsize=8)
        ax[1].set_title(f"{enc}: PCA of random patches, by center")
        ax[2].hist(smd, 50, color="gray")
        ax[2].set_title(f"{enc}: |standardised mean difference| per feature\n(normal slides, center 0 vs 1)")
        fig.tight_layout()
        fig.savefig(FIG / f"center_shift_{enc}.png", dpi=120)
        plt.close(fig)

    shift = pd.DataFrame(rows)
    shift = shift.merge(batch_shift(train, test), on="encoder")
    shift.to_csv(TAB / "eda_feature_shift.csv", index=False)
    print(shift.round(3).T)
    print(json.dumps({k: round(v, 3) for k, v in out.items()}, indent=1))
    json.dump(out, open(TAB / "eda_bag_size_auc.json", "w"), indent=1)


if __name__ == "__main__":
    main()
