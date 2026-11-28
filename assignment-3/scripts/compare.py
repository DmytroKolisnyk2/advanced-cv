import argparse
import json

import numpy as np

from ownvlm.data import read_jsonl
from ownvlm.metrics import cluster_bootstrap, mcnemar_exact
from ownvlm.runs import RESULTS


def load(run, name):
    return {row["sent_id"]: row for row in read_jsonl(RESULTS / run / f"{name}.jsonl")}


def paired(run_a, run_b, name, n_boot=2000):
    a, b = load(run_a, name), load(run_b, name)
    ids = sorted(set(a) & set(b))
    hits_a = np.array([a[i]["hit"] for i in ids])
    hits_b = np.array([b[i]["hit"] for i in ids])
    images = [a[i]["image"] for i in ids]
    test = mcnemar_exact(hits_a, hits_b)
    difference = hits_a.astype(float) - hits_b.astype(float)
    return {"a": run_a, "b": run_b, "split": name, "n": len(ids), "acc_a": float(hits_a.mean()),
            "acc_b": float(hits_b.mean()), "difference": float(difference.mean()),
            "difference_ci_images": list(cluster_bootstrap(difference, images, n_boot)),
            "both": int((hits_a & hits_b).sum()), "neither": int((~hits_a & ~hits_b).sum()), **test}


def main():
    parser = argparse.ArgumentParser(description="McNemar's exact test and a paired bootstrap over images for two runs")
    parser.add_argument("--pairs", nargs="+", required=True, help="runA:runB")
    parser.add_argument("--files", nargs="+", default=["refcoco_val_find"])
    parser.add_argument("--out", default="paired_tests")
    args = parser.parse_args()
    rows = [paired(*pair.split(":"), name) for pair in args.pairs for name in args.files]
    out = RESULTS / "tables"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.out}.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(f"{row['split']}: {row['a']} {100 * row['acc_a']:.1f} vs {row['b']} {100 * row['acc_b']:.1f}  "
              f"only a {row['only_a']}, only b {row['only_b']}, p = {row['p']:.2e}")


if __name__ == "__main__":
    main()
