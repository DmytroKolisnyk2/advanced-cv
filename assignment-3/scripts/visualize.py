import argparse
import io

import matplotlib
import numpy as np
import requests
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from ownvlm.config import load_config
from ownvlm.data import load_refs, read_jsonl
from ownvlm.runs import RESULTS

COLOURS = ["#1f77b4", "#d62728", "#ff7f0e", "#9467bd"]


def rows_by_phrase(run, split):
    return {row["sent_id"]: row for row in read_jsonl(RESULTS / run / f"refcoco_{split}_find.jsonl")}


def draw(ax, box, colour, style="-"):
    if box is not None:
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, edgecolor=colour,
                               linewidth=2.2, linestyle=style))


def main():
    parser = argparse.ArgumentParser(description="true and predicted boxes of several runs on random val phrases")
    parser.add_argument("--runs", nargs="+", required=True, help="run=label pairs")
    parser.add_argument("--split", default="val")
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="examples")
    args = parser.parse_args()
    cfg = load_config()
    runs = [pair.split("=", 1) for pair in args.runs]
    predictions = {run: rows_by_phrase(run, args.split) for run, _ in runs}
    refs = load_refs(cfg, args.split)
    files = {}
    for item in refs.itertuples():
        for sent_id in item.sent_ids:
            files[int(sent_id)] = item.file_name
    ids = sorted(set.intersection(*(set(p) for p in predictions.values())))
    chosen = np.random.default_rng(args.seed).choice(ids, size=args.count, replace=False)
    columns = 4
    fig, axes = plt.subplots(int(np.ceil(args.count / columns)), columns, figsize=(4.2 * columns, 3.6 * np.ceil(args.count / columns)))
    for ax, sent_id in zip(axes.ravel(), chosen):
        first = predictions[runs[0][0]][sent_id]
        raw = requests.get(cfg["data"]["coco_image_url"].format(name=files[int(sent_id)]), timeout=60).content
        ax.imshow(Image.open(io.BytesIO(raw)).convert("RGB"))
        draw(ax, first["target"], "#2ca02c", "--")
        for (run, label), colour in zip(runs, COLOURS):
            draw(ax, predictions[run][sent_id]["box"], colour)
        scores = ", ".join(f"{label} {predictions[run][sent_id]['iou']:.2f}" for run, label in runs)
        ax.set_title(f'"{first["phrase"]}"\nIoU: {scores}', fontsize=8)
        ax.axis("off")
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    handles = [plt.Line2D([], [], color="#2ca02c", linestyle="--", label="true box")]
    handles += [plt.Line2D([], [], color=colour, label=label) for (_, label), colour in zip(runs, COLOURS)]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS / "figures" / f"{args.out}.jpg", dpi=90, pil_kwargs={"quality": 85})


if __name__ == "__main__":
    main()
