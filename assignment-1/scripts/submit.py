import io
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from soilgs.metric import COLS, is_valid

COMP = "soil-grain-size-from-photos"
LB = ROOT / "results/lb.csv"


def kaggle(*args):
    result = subprocess.run(["kaggle", *args], check=True, capture_output=True, text=True)
    return result.stdout


def to_submission(src, dst):
    pred = pd.read_csv(src)
    template = pd.read_csv(ROOT / "results/data/sample_submission.csv")
    ids = template.iloc[:, 0]
    pred = pred.set_index("sample_id").loc[ids.astype(str), COLS]
    assert is_valid(pred.to_numpy(float)), f"{src} is not a valid set of curves"

    out = pd.DataFrame(pred.to_numpy().round(4), columns=template.columns[1:])
    out.insert(0, template.columns[0], ids.to_numpy())
    dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    return dst


def refresh():
    raw = kaggle("competitions", "submissions", "-c", COMP, "--csv")
    if "fileName" in raw:
        raw = raw[raw.index("fileName"):]
    subs = pd.read_csv(io.StringIO(raw))

    rows = []
    for _, r in subs.iterrows():
        rows.append({
            "name": str(r.get("description", "")),
            "file": r.get("fileName"),
            "date": r.get("date"),
            "status": r.get("status"),
            "public": pd.to_numeric(r.get("publicScore"), errors="coerce"),
            "private": pd.to_numeric(r.get("privateScore"), errors="coerce"),
        })
    df = pd.DataFrame(rows)
    LB.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(LB, index=False)
    print(df.to_string(index=False))
    return df


def main():
    args = sys.argv[1:]
    if args == ["--refresh"]:
        refresh()
        return

    if args == ["--final"]:
        name = json.loads((ROOT / "results/final_choice.json").read_text())["name"]
        jobs = [(name, ROOT / "results/submissions/final.csv")]
    else:
        jobs = [(n, ROOT / "results/exps" / n / "test.csv") for n in args]

    for name, src in jobs:
        dst = to_submission(src, ROOT / "results/submissions" / f"{name}.csv")
        print(kaggle("competitions", "submit", "-c", COMP, "-f", str(dst), "-m", name))
    time.sleep(20)
    refresh()


if __name__ == "__main__":
    main()
