import argparse
import json

import torch

from ownvlm import evaluate as ev
from ownvlm.config import load_config
from ownvlm.data import write_jsonl
from ownvlm.grpo import before_after, train_grpo
from ownvlm.runs import RESULTS, restore


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="grpo")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(args.config, args.set)
    train_grpo(cfg, log=lambda message: print(message, flush=True))

    out = RESULTS / cfg["name"]
    parent = RESULTS / cfg["model"]["init_from"] / "refcoco_val_find.jsonl"
    examples = ev.refcoco_examples(cfg, "val")["find"]
    model = restore(cfg).to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    metrics, rows = ev.find_eval(model, cfg, examples)
    metrics["slices"] = ev.error_slices(rows, examples)
    (out / "refcoco_val_find.json").write_text(json.dumps(metrics, indent=1))
    write_jsonl(out / "refcoco_val_find.jsonl", rows)
    before = [json.loads(line) for line in open(parent)]
    report = before_after(before, rows, examples)
    (out / "before_after.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1), flush=True)


if __name__ == "__main__":
    main()
