import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from ownvlm import evaluate as ev
from ownvlm.config import ROOT, load_config, parse_value, set_path
from ownvlm.data import write_jsonl
from ownvlm.model import load_lm
from ownvlm.runs import CHECKPOINTS, RESULTS, restore


def run_config(name, overrides):
    saved = CHECKPOINTS / name / "config.yaml"
    cfg = yaml.safe_load(saved.read_text()) if saved.exists() else load_config(name)
    live = load_config()
    cfg["eval"], cfg["data"] = live["eval"], live["data"]
    for pair in overrides:
        key, _, value = pair.partition("=")
        set_path(cfg, key, parse_value(value))
    return cfg


TAG = ""


def save(out, name, metrics, rows=None):
    out.mkdir(parents=True, exist_ok=True)
    name += TAG
    (out / f"{name}.json").write_text(json.dumps(metrics, indent=1))
    if rows is not None:
        write_jsonl(out / f"{name}.jsonl", rows)
    print(f"{out.name}/{name}: " + json.dumps({k: v for k, v in metrics.items() if isinstance(v, (int, float))}), flush=True)


def flickr_suite(model, cfg, args, out):
    per_caption, per_image = ev.flickr_examples(cfg, args.split)
    per_caption, per_image = per_caption[:args.limit], per_image[:args.limit]
    if "loss" in args.parts:
        metrics, rows = ev.caption_gaps(model, cfg, per_caption, "flickr")
        save(out, f"flickr_{args.split}_loss", metrics, rows)
    if "captions" in args.parts:
        for beams in args.beams:
            metrics, rows = ev.caption_generation(model, cfg, per_image, "flickr", num_beams=beams)
            save(out, f"flickr_{args.split}_captions" + (f"_beam{beams}" if beams > 1 else ""), metrics, rows)
    if "captions_blind" in args.parts:
        for variant in ("other", "none"):
            metrics, rows = ev.caption_generation(model, cfg, per_image, "flickr", variant=variant)
            save(out, f"flickr_{args.split}_captions_{variant}", metrics, rows)
    if "kl" in args.parts:
        prompts = (ROOT / "src" / "ownvlm" / "text_prompts.txt").read_text().strip().splitlines()
        base = load_lm(cfg["model"]["lm"]).to(model.device).eval()
        save(out, "text_kl", ev.text_kl(model, base, prompts))


def ground_suite(model, cfg, args, out):
    examples = {task: rows[:args.limit] for task, rows in ev.refcoco_examples(cfg, args.split).items()}
    tag = f"refcoco_{args.split}"
    plain = None
    if "find" in args.parts or "flip" in args.parts:
        metrics, plain = ev.find_eval(model, cfg, examples["find"])
        metrics["slices"] = ev.error_slices(plain, examples["find"])
        save(out, f"{tag}_find", metrics, plain)
    if "gaps" in args.parts:
        for variant in ("other", "permuted", "zeros"):
            metrics, rows = ev.find_eval(model, cfg, examples["find"], variant=variant)
            save(out, f"{tag}_find_{variant}", metrics, rows)
    if "flip" in args.parts:
        metrics_m, mirrored = ev.find_eval(model, cfg, examples["find"], flip=True, swap_text=True)
        metrics_p, photo = ev.find_eval(model, cfg, examples["find"], flip=True, swap_text=False)
        save(out, f"{tag}_find_mirrored", metrics_m, mirrored)
        save(out, f"{tag}_find_mirrored_photo_only", metrics_p, photo)
        save(out, f"{tag}_flip", ev.flip_report(plain, mirrored, photo, cfg["eval"]["bootstrap"]))
    if "scene" in args.parts:
        metrics, rows = ev.caption_generation(model, cfg, examples["scene"], "refcoco")
        save(out, f"{tag}_scene", metrics, rows)
    if "describe" in args.parts:
        phrases = ev.describe_generation(model, cfg, examples["describe"])
        rows = [{"ref_id": e["ref_id"], "image": e["image"], "phrase": p, "refs": e["refs"]}
                for e, p in zip(examples["describe"], phrases)]
        write_jsonl(out / f"{tag}_describe.jsonl", rows)
    if "listen" in args.parts:
        speaker_rows = [json.loads(line) for line in open(out / f"{tag}_describe.jsonl")]
        phrases = [r["phrase"] for r in speaker_rows]
        listener_cfg = run_config(args.listener, args.set)
        listener = model if args.listener == cfg["name"] else restore(listener_cfg).to(model.device)
        _, listened = ev.find_eval(listener, listener_cfg, ev.listener_examples(examples["describe"], phrases))
        metrics = ev.describe_metrics(examples["describe"], phrases, listened, cfg["eval"]["bootstrap"])
        metrics["listener"] = args.listener
        rows = [dict(s, listener_box=l["box"], listener_iou=l["iou"], listener_hit=l["hit"])
                for s, l in zip(speaker_rows, listened)]
        save(out, f"{tag}_describe", metrics, rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--suite", required=True, choices=["flickr", "ground"])
    parser.add_argument("--split", default="val")
    parser.add_argument("--parts", nargs="+", required=True)
    parser.add_argument("--beams", nargs="*", type=int, default=[1])
    parser.add_argument("--listener")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--tag", default="", help="suffix for the output files of a variant (prompt, decoding)")
    args = parser.parse_args()
    global TAG
    TAG = args.tag
    cfg = run_config(args.run, args.set)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    model = restore(cfg).to(device)
    out = RESULTS / cfg["name"]
    (flickr_suite if args.suite == "flickr" else ground_suite)(model, cfg, args, out)
    print(f"{cfg['name']} {args.suite} {args.split} {args.parts} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
