import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from alseg.config import load_config
from alseg.voc import CLASSES, IGNORE, VOC, n_instances, outline_length


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    voc = VOC(cfg["data"]["root"])
    rows = []
    for i, image_id in enumerate(voc.ids("train")):
        mask = voc.mask(image_id)
        inst = voc.instances(image_id)
        counts = np.bincount(mask[mask != IGNORE].ravel(), minlength=len(CLASSES))
        row = {"index": i, "id": image_id, "height": mask.shape[0], "width": mask.shape[1],
               "instances": n_instances(inst), "outline_px": outline_length(inst),
               "void_px": int((mask == IGNORE).sum()), "fg_classes": int((counts[1:] > 0).sum())}
        row.update({f"px_{c}": int(n) for c, n in zip(CLASSES, counts)})
        rows.append(row)
    out = Path("results/pool_stats.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(df[["instances", "outline_px", "fg_classes"]].describe().round(1).to_string())
    present = (df[[f"px_{c}" for c in CLASSES]] > 0).sum()
    print("images per class:", present.to_dict())


if __name__ == "__main__":
    main()
