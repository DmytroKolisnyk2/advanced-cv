"""Build a submission from one or more runs, submit it to Kaggle, and keep a log of CV vs public AUC.

    python scripts/submit.py make uni/abmil [uni/transmil ...] --name uni_abmil      # writes the csv only
    python scripts/submit.py submit uni_abmil                                       # uploads results/submissions/uni_abmil.csv
    python scripts/submit.py scores                                                 # fills public scores into the log

Test probability of a run = mean over its 5 fold models x seeds; several runs are averaged with equal weight
(rank-averaging is unnecessary for AUC of one model; for ensembles we average ranks to put runs on one scale).
The CV score of the submission is computed the same way from the OOF predictions.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs"
SUB = ROOT / "results" / "submissions"
API = "https://api.kaggle.com/v1/competitions.CompetitionApiService"
COMP = "multi-instance-learning-on-camelyon-16"
HEADERS = {"Content-Type": "application/json",
           "Authorization": f"Bearer {os.environ.get('KAGGLE_API_TOKEN', 'proxy-injected')}"}


def run_preds(run: str) -> tuple[pd.Series, pd.DataFrame]:
    d = RUNS / run
    te = pd.read_csv(d / "test_pred.csv").groupby("slide_id").prob.mean()
    oof = pd.read_csv(d / "oof.csv").groupby("slide_id").agg(label=("label", "first"), prob=("prob", "mean"))
    return te, oof


def make(runs: list[str], name: str) -> dict:
    tes, oofs = zip(*(run_preds(r) for r in runs))
    if len(runs) == 1:
        te, oof_p, label = tes[0], oofs[0].prob, oofs[0].label
    else:  # rank average, each run's ranks scaled to [0, 1]
        te = sum(pd.Series(rankdata(t) / len(t), index=t.index) for t in tes) / len(tes)
        oof_p = sum(pd.Series(rankdata(o.prob) / len(o), index=o.index) for o in oofs) / len(oofs)
        label = oofs[0].label
    sample = pd.read_csv(ROOT / "data" / "sample_submission.csv") if (ROOT / "data" / "sample_submission.csv").exists() \
        else pd.DataFrame({"slide_id": te.index})
    sub = pd.DataFrame({"slide_id": sample.slide_id, "target": te.reindex(sample.slide_id).values})
    assert sub.target.notna().all() and len(sub) == 129
    SUB.mkdir(parents=True, exist_ok=True)
    sub.to_csv(SUB / f"{name}.csv", index=False)
    fold_aucs = []
    for r in runs:
        s = json.load(open(RUNS / r / "summary.json"))
        fold_aucs.append(s["cv_auc_mean"])
    info = {"name": name, "runs": "+".join(runs), "cv_auc_oof_ensemble": float(roc_auc_score(label, oof_p)),
            "cv_auc_fold_mean": float(np.mean(fold_aucs))}
    print(info)
    return info


def submit(name: str, info: dict | None = None) -> None:
    path = SUB / f"{name}.csv"
    data = path.read_bytes()
    r = requests.post(f"{API}/StartSubmissionUpload", headers=HEADERS, timeout=60,
                      json={"competitionName": COMP, "fileName": path.name, "contentLength": len(data),
                            "lastModifiedEpochSeconds": int(path.stat().st_mtime)}).json()
    up = requests.put(r["createUrl"], data=data, timeout=120,
                      headers={"Content-Length": str(len(data)), "Content-Range": f"bytes 0-{len(data) - 1}/{len(data)}"})
    assert up.status_code in (200, 201), up.text[:300]
    info = info or {}
    desc = f"{name} | CV {info.get('cv_auc_oof_ensemble', float('nan')):.4f}"
    s = requests.post(f"{API}/CreateSubmission", headers=HEADERS, timeout=60,
                      json={"competitionName": COMP, "blobFileTokens": r["token"], "submissionDescription": desc}).json()
    print(s)
    log = SUB / "log.csv"
    row = pd.DataFrame([{**info, "name": name, "description": desc, "submitted_at": pd.Timestamp.now("UTC").isoformat(),
                         "ref": s.get("ref", "")}])
    pd.concat([pd.read_csv(log), row]).to_csv(log, index=False) if log.exists() else row.to_csv(log, index=False)


def scores() -> pd.DataFrame:
    r = requests.post(f"{API}/ListSubmissions", headers=HEADERS, timeout=60,
                      json={"competitionName": COMP, "pageSize": 100}).json()
    subs = pd.DataFrame(r.get("submissions", []))
    log = pd.read_csv(SUB / "log.csv")
    if len(subs):
        subs["name"] = subs.description.str.split(" | ", regex=False).str[0]
        for c in ("publicScore", "privateScore"):
            subs[c] = pd.to_numeric(subs.get(c), errors="coerce") if c in subs else np.nan
        score = subs.groupby("name").agg(public_auc=("publicScore", "first"), private_auc=("privateScore", "first"),
                                         status=("status", "first"))
        log = log.drop(columns=[c for c in ("public_auc", "private_auc", "status") if c in log], errors="ignore")
        log = log.merge(score, left_on="name", right_index=True, how="left")
        log.to_csv(SUB / "log.csv", index=False)
    print(log.to_string())
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["make", "submit", "both", "scores"])
    ap.add_argument("items", nargs="*")
    ap.add_argument("--name")
    a = ap.parse_args()
    if a.action == "make":
        make(a.items, a.name)
    elif a.action == "submit":
        submit(a.items[0])
    elif a.action == "both":
        submit(a.name, make(a.items, a.name))
    else:
        scores()


if __name__ == "__main__":
    sys.exit(main())
