import argparse
import itertools
import json

import numpy as np

from ownvlm.boxes import has_left_right, has_spatial_word, iou
from ownvlm.config import load_config
from ownvlm.data import load_refs
from ownvlm.metrics import IOU_THRESHOLD, binomial_ci, cluster_bootstrap
from ownvlm.runs import RESULTS


def phrase_table(refs):
    scale = np.stack([refs["width"], refs["height"], refs["width"], refs["height"]], axis=1)
    boxes = np.stack(refs["box"].to_numpy()) / scale
    repeat = refs["phrases"].map(len).to_numpy()
    return np.repeat(boxes, repeat, axis=0), np.repeat(refs["image_id"].to_numpy(), repeat)


def accuracy(candidates, boxes, chunk=256):
    out = np.empty(len(candidates))
    for start in range(0, len(candidates), chunk):
        part = candidates[start:start + chunk]
        out[start:start + chunk] = (iou(part[:, None, :], boxes[None, :, :]) >= IOU_THRESHOLD).mean(1)
    return out


def grid_boxes(values_x, values_y):
    xs = [(a, b) for a, b in itertools.combinations(values_x, 2)]
    ys = [(a, b) for a, b in itertools.combinations(values_y, 2)]
    return np.array([[x1, y1, x2, y2] for (x1, x2) in xs for (y1, y2) in ys])


def fit_constant_box(boxes):
    coarse = grid_boxes(np.linspace(0, 1, 21), np.linspace(0, 1, 21))
    best = coarse[accuracy(coarse, boxes).argmax()]
    for step in (0.02, 0.01):
        around = lambda v: np.clip(v + step * np.arange(-3, 4), 0, 1)
        fine = np.array([[x1, y1, x2, y2] for x1 in around(best[0]) for y1 in around(best[1])
                         for x2 in around(best[2]) for y2 in around(best[3]) if x1 < x2 and y1 < y2])
        best = fine[accuracy(fine, boxes).argmax()]
    return best


def evaluate(box, boxes, images, n_boot):
    ious = iou(box[None, :], boxes)
    hits = ious >= IOU_THRESHOLD
    return {"acc": float(hits.mean()), "mean_iou": float(ious.mean()), "n": int(len(hits)),
            "acc_ci_images": list(cluster_bootstrap(hits, images, n_boot)), "acc_ci_binomial": list(binomial_ci(hits))}


def split_statistics(refs):
    phrases = [p for group in refs["phrases"] for p in group]
    area = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b in refs["box"]]) / (refs["width"] * refs["height"]).to_numpy()
    return {"images": int(refs["image_id"].nunique()), "objects": len(refs), "phrases": len(phrases),
            "phrases_per_image": len(phrases) / refs["image_id"].nunique(),
            "spatial_word_share": float(np.mean([has_spatial_word(p) for p in phrases])),
            "left_right_share": float(np.mean([has_left_right(p) for p in phrases])),
            "person_share": float((refs["category_id"] == 1).mean()),
            "median_box_area_share": float(np.median(area)),
            "mean_words_per_phrase": float(np.mean([len(p.split()) for p in phrases]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--splits", nargs="+", default=["val"])
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    cfg = load_config(overrides=args.set)
    out = RESULTS / "blind"
    out.mkdir(parents=True, exist_ok=True)
    train = load_refs(cfg, "train")
    train_boxes, train_images = phrase_table(train)
    box = fit_constant_box(train_boxes)
    report = {"box": box.tolist(), "area_share": float((box[2] - box[0]) * (box[3] - box[1])),
              "train": evaluate(box, train_boxes, train_images, cfg["eval"]["bootstrap"])}
    stats = {"train": split_statistics(train)}
    for split in args.splits:
        refs = load_refs(cfg, split)
        boxes, images = phrase_table(refs)
        report[split] = evaluate(box, boxes, images, cfg["eval"]["bootstrap"])
        stats[split] = split_statistics(refs)
    previous = json.loads((out / "constant_box.json").read_text()) if (out / "constant_box.json").exists() else {}
    (out / "constant_box.json").write_text(json.dumps({**previous, **report}, indent=1))
    previous = json.loads((out / "split_statistics.json").read_text()) if (out / "split_statistics.json").exists() else {}
    (out / "split_statistics.json").write_text(json.dumps({**previous, **stats}, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
