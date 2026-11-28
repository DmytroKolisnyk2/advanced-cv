import argparse
import json

from ownvlm.runs import RESULTS


def score(run, metric):
    if metric == "val_loss":
        return json.loads((RESULTS / run / "train.json").read_text())["final"]["val_loss"]
    return json.loads((RESULTS / run / "refcoco_val_find.json").read_text())["acc"]


def main():
    parser = argparse.ArgumentParser(description="choose a hyperparameter value from sweep runs by a val metric")
    parser.add_argument("--key", required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="run=value pairs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--metric", default="val_loss", choices=["val_loss", "find_acc"])
    args = parser.parse_args()
    table = {}
    for pair in args.runs:
        run, value = pair.split("=")
        table[value] = score(run, args.metric)
    best = (min if args.metric == "val_loss" else max)(table, key=table.get)
    out = RESULTS / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.out}.json").write_text(json.dumps({"key": args.key, args.metric: table, "chosen": best}, indent=1))
    (out / f"{args.out}.args").write_text(f"{args.key}={best}\n")
    print(json.dumps(table), "->", best)


if __name__ == "__main__":
    main()
