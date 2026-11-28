import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ownvlm.runs import RESULTS

TABLES, FIGURES = RESULTS / "tables", RESULTS / "figures"


def read(run, name):
    path = RESULTS / run / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def pct(value, digits=1):
    return "" if value is None else f"{100 * value:.{digits}f}"


def interval(pair, scale=100, digits=1):
    return "" if pair is None else f"[{scale * pair[0]:.{digits}f}, {scale * pair[1]:.{digits}f}]"


def write(name, frame):
    TABLES.mkdir(parents=True, exist_ok=True)
    text = frame.to_markdown(index=False)
    (TABLES / f"{name}.md").write_text(text + "\n")
    print(f"\n## {name}\n{text}")


def alignment_row(run, split="val", label=None):
    train, loss = read(run, "train"), read(run, f"flickr_{split}_loss")
    captions, kl = read(run, f"flickr_{split}_captions"), read(run, "text_kl")
    if loss is None:
        return None
    params = (train or {}).get("parameters", {})
    row = {"run": label or run, "image tokens": params.get("image_tokens", 64),
           "trainable, M": f"{params['trainable'] / 1e6:.1f}" if params else "0",
           "GPU-min": f"{train['gpu_minutes']:.1f}" if train else "0",
           "loss": f"{loss['loss_true']:.3f}", "loss 95% CI": interval(loss["loss_true_ci"], 1, 3),
           "gap other": f"{loss['gap_other']:.3f}", "gap permuted": f"{loss['gap_permuted']:.3f}",
           "gap none": f"{loss['gap_none']:.3f}"}
    if captions:
        row.update({"BLEU-4": pct(captions["bleu4"]), "CIDEr": f"{captions['cider']:.3f}",
                    "words": f"{captions['mean_len']:.1f}"})
    beam = read(run, f"flickr_{split}_captions_beam3")
    if beam:
        row.update({"BLEU-4 beam 3": pct(beam["bleu4"]), "CIDEr beam 3": f"{beam['cider']:.3f}"})
    if kl:
        row.update({"text KL": f"{kl['kl']:.4f}", "top-1 agree": pct(kl["top1_agreement"])})
    return row


def alignment_table(name, runs, split="val"):
    rows = [alignment_row(run, split, label) for run, label in runs.items()]
    rows = [r for r in rows if r]
    if rows:
        write(name, pd.DataFrame(rows).fillna(""))


def sweep_table():
    rows = []
    for path in sorted((RESULTS / "sweep").glob("*.json")):
        data = json.loads(path.read_text())
        for value, loss in data["val_loss"].items():
            rows.append({"hyperparameter": data["key"], "value": value, "val loss": f"{loss:.4f}",
                         "chosen": "yes" if value == data["chosen"] else ""})
    if rows:
        write("sweeps", pd.DataFrame(rows))


def curves(name, runs, column="val_loss", title=""):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    drawn = False
    for run, label in runs.items():
        path = RESULTS / run / "curve.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        smooth = frame["train_loss"].rolling(10, min_periods=1).mean()
        axes[0].plot(frame["examples"] / 1000, smooth, label=label)
        val = frame.dropna(subset=[column])
        axes[1].plot(val["examples"] / 1000, val[column], marker="o", markersize=3, label=label)
        drawn = True
    if not drawn:
        plt.close(fig)
        return
    axes[0].set_title(f"{title}train loss (mean of 10 logs)")
    axes[1].set_title(f"{title}{column.replace('_', ' ')}")
    for ax in axes:
        ax.set_xlabel("examples, thousands")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=130)
    plt.close(fig)


SCREEN = {"scr_base": "pixel shuffle 4 + linear (baseline)", "scr_base_seed1": "baseline, seed 1",
          "scr_mlp": "pixel shuffle 4 + MLP", "scr_pool": "average pool 4 + MLP", "scr_tok256": "pixel shuffle 2 + MLP",
          "scr_resampler": "resampler, 64 queries", "scr_resampler_lr3e-4": "resampler, lr 3e-4",
          "scr_lora": "baseline + LoRA", "scr_mlp_lora": "MLP + LoRA", "scr_mlp_full": "MLP + full LM"}


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    sweep_table()
    alignment_table("screening", SCREEN)
    curves("screening", SCREEN, title="Screening, ")
    alignment_table("ready_val", {"ready": "ready model (nanoVLM-460M-8k)"})


if __name__ == "__main__":
    main()
