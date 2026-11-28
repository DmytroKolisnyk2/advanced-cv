import argparse
import json

from ownvlm.runs import RESULTS


def main():
    parser = argparse.ArgumentParser(description="choose a hyperparameter value by the final val loss of sweep runs")
    parser.add_argument("--key", required=True)
    parser.add_argument("--runs", nargs="+", required=True, help="run=value pairs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    table = {}
    for pair in args.runs:
        run, value = pair.split("=")
        table[value] = json.loads((RESULTS / run / "train.json").read_text())["final"]["val_loss"]
    best = min(table, key=table.get)
    out = RESULTS / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.out}.json").write_text(json.dumps({"key": args.key, "val_loss": table, "chosen": best}, indent=1))
    (out / f"{args.out}.args").write_text(f"{args.key}={best}\n")
    print(json.dumps(table), "->", best)


if __name__ == "__main__":
    main()
