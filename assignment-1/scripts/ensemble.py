import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.metric import COLS, DLOG
from soilgs.train import score

EXPS = ROOT / "results/exps"


def load_all():
    out = {}
    for path in sorted(EXPS.glob("*/metrics.json")):
        m = json.loads(path.read_text())
        exp_dir = path.parent
        name = m["name"]
        if name.startswith(("ens_", "mix_")) or name.endswith("_tth"):
            continue
        if not (exp_dir / "oof.csv").exists():
            continue
        m["oof"] = pd.read_csv(exp_dir / "oof.csv").sort_values("sample_id").reset_index(drop=True)
        m["test"] = pd.read_csv(exp_dir / "test.csv") if (exp_dir / "test.csv").exists() else None
        out[name] = m
    return out


def residual(m, labels):
    y = labels.set_index("sample_id").loc[m["oof"].sample_id, COLS].to_numpy(float)
    diff = m["oof"][COLS].to_numpy(float) - y
    return diff[:, :-1] * DLOG


def blend(members, weights=None):
    if weights is None:
        w = np.ones(len(members)) / len(members)
    else:
        w = np.asarray(weights) / np.sum(weights)

    oof = members[0]["oof"][["sample_id", "fold"]].copy()
    oof[COLS] = sum(wi * m["oof"][COLS].to_numpy(float) for wi, m in zip(w, members))

    test = None
    if all(m["test"] is not None for m in members):
        tests = [m["test"].sort_values("sample_id").reset_index(drop=True) for m in members]
        test = tests[0][["sample_id"]].copy()
        test[COLS] = sum(wi * t[COLS].to_numpy(float) for wi, t in zip(w, tests))
        test[COLS[-1]] = 100.0
    return oof, test


def save(name, members, oof, test, labels):
    out = EXPS / name
    out.mkdir(parents=True, exist_ok=True)
    oof.to_csv(out / "oof.csv", index=False)
    if test is not None:
        test.to_csv(out / "test.csv", index=False)
    metrics = score(oof, labels)
    metrics.update(name=name, family="ensemble", members=members, gpu="-", gpu_hours=0.0, peak_mem_gb=0.0)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    return metrics


def main():
    labels = pd.read_csv(ROOT / "results/data/labels.csv")
    labels.columns = ["sample_id"] + COLS
    all_exps = load_all()
    families = {"cnn", "vit", "ssl"}
    cands = {n: m for n, m in all_exps.items() if m.get("family") in families}

    best = {}
    for fam in families:
        in_family = [m for m in cands.values() if m["family"] == fam]
        if in_family:
            best[fam] = min(in_family, key=lambda m: m["cv_mean"])["name"]
    top = sorted(cands, key=lambda n: cands[n]["cv_mean"])[:12]

    def corr_table(residuals):
        names = list(residuals)
        return pd.DataFrame(np.corrcoef(np.stack(list(residuals.values()))), index=names, columns=names)

    corr = corr_table({n: residual(cands[n], labels).ravel() for n in top})
    corr.round(3).to_csv(ROOT / "results/oof_error_corr.csv")
    fam_corr = corr_table({f: residual(cands[n], labels).ravel() for f, n in best.items()})

    single = min(cands.values(), key=lambda m: m["cv_mean"])
    rows = [{"ensemble": "best single", "members": [single["name"]], "cv_mean": single["cv_mean"],
             "cv_std": single["cv_std"]}]

    def mean_corr(combo):
        return np.mean([corr.loc[a, b] for a, b in combinations(combo, 2)])

    def pair_corr(a, b):
        if a in corr.index and b in corr.index:
            return corr.loc[a, b]
        return fam_corr.loc[cands[a]["family"], cands[b]["family"]]

    plans = {"ens_best_per_family": list(best.values()), "ens_top3": top[:3], "ens_top5": top[:5]}
    for r in (2, 3):
        combos = sorted(combinations(top, r), key=mean_corr)
        plans[f"ens_diverse{r}"] = list(combos[0])

    results = {}
    for name, members in plans.items():
        oof, test = blend([cands[n] for n in members])
        m = save(name, members, oof, test, labels)
        results[name] = m
        rows.append({
            "ensemble": name,
            "members": members,
            "cv_mean": m["cv_mean"],
            "cv_std": m["cv_std"],
            "mean_pair_corr": float(np.mean([pair_corr(a, b) for a, b in combinations(members, 2)])),
        })

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results/ensembles.csv", index=False)

    choice = min(results.values(), key=lambda m: m["cv_mean"])
    final = choice if choice["cv_mean"] < single["cv_mean"] else single
    final_choice = {
        "chosen_by": "CV mean EMD",
        "name": final["name"],
        "cv_mean": final["cv_mean"],
        "cv_std": final["cv_std"],
        "best_single": single["name"],
        "best_single_cv": single["cv_mean"],
        "family_best": best,
        "family_error_corr": fam_corr.round(3).to_dict(),
    }
    (ROOT / "results/final_choice.json").write_text(json.dumps(final_choice, indent=1))

    print(table.to_string())
    print("family error correlation\n", fam_corr.round(3))
    print("final:", final["name"])


if __name__ == "__main__":
    main()
