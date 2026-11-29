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
        metric = "find_acc" if "find_acc" in data else "val_loss"
        for value, score in data[metric].items():
            rows.append({"hyperparameter": data["key"], "chosen by": path.stem, "value": value,
                         "val caption loss": f"{score:.4f}" if metric == "val_loss" else "",
                         "val find Acc@0.5": pct(score) if metric == "find_acc" else "",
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
    handles, labels = axes[1].get_legend_handles_labels()
    rows = (len(labels) + 1) // 2
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06 * rows, 1, 1))
    fig.savefig(FIGURES / f"{name}.png", dpi=130)
    plt.close(fig)


def find_row(run, label, split="val", variant=""):
    data = read(run, f"refcoco_{split}_find{variant}")
    if data is None:
        return None
    width = lambda pair: pair[1] - pair[0]
    return {"run": label, "Acc@0.5": pct(data["acc"]), "95% CI, images": interval(data["acc_ci_images"]),
            "95% CI, binomial": interval(data["acc_ci_binomial"]),
            "CI ratio": f"{width(data['acc_ci_images']) / width(data['acc_ci_binomial']):.2f}",
            "mean IoU": f"{data['mean_iou']:.3f}", "unparsed, %": pct(data["parse_fail"], 2), "phrases": data["n"]}


def find_table(name, runs, split="val"):
    rows = [find_row(run, label, split) for run, label in runs.items()]
    rows = [r for r in rows if r]
    if rows:
        write(name, pd.DataFrame(rows))


def tasks_table(name, runs, split="val"):
    rows = []
    for run, label in runs.items():
        find, scene, describe = (read(run, f"refcoco_{split}_{part}") for part in ("find", "scene", "describe"))
        if find is None:
            continue
        row = {"run": label, "find Acc@0.5": pct(find["acc"]), "find mean IoU": f"{find['mean_iou']:.3f}"}
        if describe:
            row.update({"describe: listener Acc@0.5": pct(describe["listener_acc"]), "describe BLEU-4": pct(describe["bleu4"])})
        if scene:
            row.update({"scene BLEU-4": pct(scene["bleu4"]), "scene CIDEr": f"{scene['cider']:.3f}"})
        rows.append(row)
    if rows:
        write(name, pd.DataFrame(rows).fillna(""))


def gaps_table(name, runs, split="val"):
    blind = json.loads((RESULTS / "blind" / "constant_box.json").read_text())
    rows = []
    for run, label in runs.items():
        cells = {"true image": read(run, f"refcoco_{split}_find")}
        for variant in ("other", "permuted", "zeros"):
            cells[{"other": "another image", "permuted": "permuted tokens", "zeros": "zero image"}[variant]] = read(
                run, f"refcoco_{split}_find_{variant}")
        if cells["true image"] is None or cells["zero image"] is None:
            continue
        rows.append({"run": label, **{k: f"{pct(v['acc'])} {interval(v['acc_ci_images'])}" for k, v in cells.items() if v},
                     "constant box": pct(blind[split]["acc"])})
    if rows:
        write(name, pd.DataFrame(rows))


def flip_table(name, runs, split="val"):
    rows = []
    for run, label in runs.items():
        data = read(run, f"refcoco_{split}_flip")
        if data is None:
            continue
        for group, title in (("left_right", "with left/right"), ("no_left_right", "without left/right")):
            g = data[group]
            rows.append({"run": label, "phrases": f"{title} ({g['n']})", "Acc plain": pct(g["acc_plain"]),
                         "Acc mirrored, words swapped": pct(g["acc_mirrored_with_swapped_words"]),
                         "Acc mirrored, photo only": pct(g["acc_mirrored_photo_only"]),
                         "consistent, %": pct(g["consistent"])})
        rows.append({"run": label, "phrases": "all", "consistent, %": f"{pct(data['consistent'])} {interval(data['consistent_ci'])}"})
    if rows:
        write(name, pd.DataFrame(rows).fillna(""))


def slices_table(name, runs, split="val"):
    rows = []
    for run, label in runs.items():
        data = read(run, f"refcoco_{split}_find")
        if data is None or "slices" not in data:
            continue
        for slicer, groups in data["slices"].items():
            for key, g in groups.items():
                rows.append({"slice": slicer.replace("_", " "), "group": key, "phrases": g["n"], label: pct(g["acc"])})
    if not rows:
        return
    frame = pd.DataFrame(rows).groupby(["slice", "group", "phrases"], sort=False).first().reset_index()
    write(name, frame.fillna(""))


def forgetting_table(name, pairs):
    rows = []
    for label, runs in pairs.items():
        for stage, run in runs.items():
            loss, captions = read(run, "flickr_test_loss"), read(run, "flickr_test_captions")
            if loss is None:
                continue
            rows.append({"model": label, "stage": stage, "caption loss": f"{loss['loss_true']:.3f}",
                         "gap other": f"{loss['gap_other']:.3f}", "BLEU-4": pct(captions["bleu4"]) if captions else "",
                         "CIDEr": f"{captions['cider']:.3f}" if captions else "",
                         "words": f"{captions['mean_len']:.1f}" if captions else ""})
    if rows:
        write(name, pd.DataFrame(rows))


def loss_jump(run):
    path = RESULTS / run / "curve.csv"
    if not path.exists():
        return None
    curve = pd.read_csv(path)
    curve = curve[curve["step"] > 100]
    return float((curve["train_loss"] - curve["train_loss"].cummin().shift(1)).max())


def probe_table(name, runs):
    rows = []
    for run, (label, parent) in runs.items():
        find, train = read(run, "refcoco_val_find"), read(run, "train")
        if find is None:
            continue
        loss = read(parent, "flickr_val_loss") if parent else None
        rows.append({"start": label, "caption val loss of the start": f"{loss['loss_true']:.3f}" if loss else "",
                     "find Acc@0.5": pct(find["acc"]), "95% CI, images": interval(find["acc_ci_images"]),
                     "mean IoU": f"{find['mean_iou']:.3f}", "unparsed, %": pct(find["parse_fail"], 2),
                     "largest loss jump": f"{loss_jump(run):.2f}", "GPU-min": f"{train['gpu_minutes']:.1f}" if train else ""})
    if rows:
        write(name, pd.DataFrame(rows))


def stability_table(name, runs):
    rows = []
    for run, label in runs.items():
        find, cfg = read(run, "refcoco_val_find"), RESULTS / run / "config.yaml"
        if find is None or not (RESULTS / run / "curve.csv").exists():
            continue
        curve = pd.read_csv(RESULTS / run / "curve.csv")
        rows.append({"run": label, "steps": int(curve["step"].max()), "largest loss jump": f"{loss_jump(run):.2f}",
                     "largest gradient norm": f"{curve[curve['step'] > 100]['grad_norm'].max():.1f}",
                     "val Acc@0.5": pct(find["acc"])})
    if rows:
        write(name, pd.DataFrame(rows))


def grpo_figure(runs):
    runs = {run: label for run, label in runs.items() if (RESULTS / run / "val_curve.csv").exists()}
    if not runs:
        return
    fig, axes = plt.subplots(1, 4, figsize=(19, 4))
    for run, label in runs.items():
        val, train = pd.read_csv(RESULTS / run / "val_curve.csv"), pd.read_csv(RESULTS / run / "train_curve.csv")
        smooth = lambda column: train[column].rolling(20, min_periods=1).mean()
        axes[0].plot(val["step"], 100 * val["acc"], marker="o", label=label)
        axes[1].plot(val["step"], val["mean_iou"], marker="o", label=f"val mean IoU, {label}")
        axes[1].plot(train["step"], smooth("reward"), linestyle="--", label=f"reward of the samples, {label}")
        axes[2].plot(train["step"], 100 * smooth("skipped_groups"), label=label)
        axes[3].plot(val["step"], val["median_area_ratio"], marker="o", label=label)
    axes[0].set_title("val Acc@0.5 on 1,500 phrases, %")
    axes[1].set_title("mean IoU: greedy on val, samples in training")
    axes[2].set_title("groups with equal rewards (skipped), %")
    axes[3].set_title("median predicted / true box area, val")
    for ax in axes:
        ax.set_xlabel("GRPO step (32 phrases x 8 samples)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "grpo.png", dpi=130)
    plt.close(fig)


def grpo_table(name, parent, runs):
    rows = []
    for run, label in runs.items():
        report, train = read(run, "before_after"), read(run, "train")
        if report is None:
            continue
        if not rows:
            rows.append({"model": "before GRPO", **grpo_row(report["before"]), "right only after / only before": "", "McNemar p": "",
                         "GPU-min": ""})
        test = report["mcnemar_after_vs_before"]
        rows.append({"model": label, **grpo_row(report["after"]),
                     "right only after / only before": f"{test['only_a']} / {test['only_b']}", "McNemar p": f"{test['p']:.1e}",
                     "GPU-min": f"{train['gpu_minutes']:.1f}"})
    if rows:
        write(name, pd.DataFrame(rows))


def grpo_row(stats):
    return {"Acc@0.5": pct(stats["acc"]), "mean IoU": f"{stats['mean_iou']:.3f}", "unparsed, %": pct(stats["parse_fail"], 2),
            "extra text, %": pct(stats["extra_text"], 2), "median area ratio": f"{stats['median_area_ratio']:.3f}",
            "whole-image boxes, %": pct(stats["whole_image_boxes"], 2), "IoU 0.3-0.5, %": pct(stats["iou_0.3_0.5"]),
            "IoU 0.5-0.6, %": pct(stats["iou_0.5_0.6"])}


SCREEN = {"scr_base": "pixel shuffle 4 + linear, connector only (baseline)", "scr_base_seed1": "baseline, seed 1",
          "scr_mlp": "pixel shuffle 4 + MLP", "scr_pool": "average pool 4 + MLP",
          "scr_tok256": "pixel shuffle 2 + MLP (256 tokens)",
          "scr_resampler": "resampler, 64 queries, lr 3e-3", "scr_resampler_lr3e-4": "resampler, 64 queries, lr 3e-4",
          "scr_lora_lr1e-4": "baseline + LoRA, lr 1e-4", "scr_lora_lr3e-4": "baseline + LoRA, lr 3e-4",
          "scr_lora_lr1e-3": "baseline + LoRA, lr 1e-3", "scr_lora": "baseline + LoRA, lr 3e-3",
          "scr_mlp_lora": "MLP + LoRA, lr 3e-3", "scr_mlp_full": "MLP + full LM, lr 5e-5",
          "scr_lora_img_lr1e-3": "baseline + LoRA at image positions, lr 1e-3",
          "scr_lora_img_lr3e-3": "baseline + LoRA at image positions, lr 3e-3",
          "scr_lora_img_lr1e-2": "baseline + LoRA at image positions, lr 1e-2",
          "scr_lora_img_mlp": "baseline + LoRA at image positions, attention and MLP, lr 3e-3"}
CURVES = ["scr_base", "scr_mlp", "scr_pool", "scr_tok256", "scr_resampler_lr3e-4", "scr_lora", "scr_mlp_full",
          "scr_lora_img_lr3e-3"]
ALIGN = {"align_base": "baseline: linear, connector only", "align_mlp": "MLP, connector only",
         "align_lora": "linear + LoRA", "align_mine": "ours", "ready": "ready model (no training here)"}
MAIN = {"ft_mine": "ours, three tasks", "ft_ready": "ready model, three tasks",
        "ft_base": "baseline alignment, three tasks"}
STABLE = {"ft_mine_find_lr1e-3": "ours, find only, LoRA lr 1e-3", "ft_mine_lr1e-3": "ours, three tasks, LoRA lr 1e-3"}
COLLAPSED = {"ft_mine_find": "ours, find only, LoRA lr 3e-3 (collapsed)"}
GRPO = {"grpo_lr1e-4": "ours, three tasks + GRPO, lr 1e-4", "grpo_lr3e-4": "ours, three tasks + GRPO, lr 3e-4"}
GRPO_FIND = {"grpo_find": "ours, find only + GRPO, lr 1e-4"}
TRANSFER = {"tp_none": ("no alignment (random linear connector)", None),
            "ftlr_3e-3": ("pixel shuffle 4 + linear, connector only (baseline)", "scr_base"),
            "ftlr_3e-3_s1": ("baseline, seed 1", "scr_base"),
            "tp_scr_mlp": ("pixel shuffle 4 + MLP", "scr_mlp"),
            "tp_scr_pool": ("average pool 4 + MLP (collapsed)", "scr_pool"),
            "tp_scr_pool_s1": ("average pool 4 + MLP, seed 1", "scr_pool"),
            "tp_scr_resampler": ("resampler, 64 queries", "scr_resampler_lr3e-4"),
            "tp_scr_tok256": ("pixel shuffle 2 + MLP (256 tokens)", "scr_tok256"),
            "tp_scr_lora": ("baseline + LoRA", "scr_lora"),
            "tp_scr_lora_img": ("baseline + LoRA at image positions (ours)", "scr_lora_img_lr3e-3"),
            "tp_scr_lora_img_s1": ("baseline + LoRA at image positions (ours), seed 1", "scr_lora_img_lr3e-3"),
            "tp_img_no_adapters": ("ours, image-position adapters removed before fine-tuning", "scr_lora_img_lr3e-3")}
PROBES = {"ftlr_3e-4": ("digits, LoRA lr 3e-4", None), "ftlr_1e-3": ("digits, LoRA lr 1e-3", None),
          "ftlr_3e-3": ("digits, LoRA lr 3e-3", None), "ftlr_1e-2": ("digits, LoRA lr 1e-2", None),
          "ftconn_3e-3": ("digits, LoRA lr 3e-3, connector lr 3e-3", None),
          "probe_flip": ("digits, LoRA lr 1e-3, flip augmentation", None),
          "probe_loc": ("location tokens, LoRA lr 1e-3", None),
          "probe_loc_3e-3": ("location tokens, LoRA lr 3e-3 (collapsed)", None),
          "probe_loc_3e-3_s1": ("location tokens, LoRA lr 3e-3, seed 1", None),
          "ftlr_3e-3_s1": ("digits, LoRA lr 3e-3, seed 1", None)}


def flags_table(name, runs, split="val"):
    rows = []
    for run, label in runs.items():
        data = read(run, f"refcoco_{split}_find")
        if data is None:
            continue
        flags = data.get("flags", {})
        rows.append({"run": label, **{flag: pct(flags.get(flag, 0.0), 2) for flag in
                                      ("extra_text", "extra_numbers", "missing", "out_of_range", "swapped", "empty")}})
    if rows:
        write(name, pd.DataFrame(rows))


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    sweep_table()
    alignment_table("screening", SCREEN)
    curves("screening", {run: SCREEN[run] for run in CURVES}, title="Screening, ")
    alignment_table("alignment_val", ALIGN)
    alignment_table("alignment_test", ALIGN, split="test")
    curves("alignment", {k: v for k, v in ALIGN.items() if k != "ready"}, title="Alignment, ")
    curves("finetune", {**MAIN, **STABLE, **COLLAPSED}, column="val_find", title="Fine-tuning, ")
    probe_table("probes", PROBES)
    probe_table("transfer", TRANSFER)
    everything = {**MAIN, **STABLE, **COLLAPSED, **GRPO, **GRPO_FIND}
    stability_table("stability", {**MAIN, **COLLAPSED, **STABLE})
    tasks_table("finetune_val", everything)
    find_table("find_val", everything)
    flags_table("parser_val", everything)
    gaps_table("visual_gaps_val", {**MAIN, **STABLE, **COLLAPSED})
    flip_table("flip_val", {**MAIN, **STABLE})
    slices_table("error_slices_val", {**MAIN, "ft_mine_find_lr1e-3": STABLE["ft_mine_find_lr1e-3"],
                                      "grpo_lr1e-4": GRPO["grpo_lr1e-4"]})
    for split in ("testA", "testB"):
        find_table(f"find_{split}", everything, split)
        tasks_table(f"finetune_{split}", MAIN, split)
    forgetting_table("forgetting", {"ours": {"after alignment": "align_mine", "after three tasks": "ft_mine",
                                             "after find only, lr 1e-3": "ft_mine_find_lr1e-3",
                                             "after find only, lr 3e-3 (collapsed)": "ft_mine_find"},
                                    "baseline": {"after alignment": "align_base", "after three tasks": "ft_base"},
                                    "ready model": {"as released": "ready", "after three tasks": "ft_ready"}})
    grpo_table("grpo_val", "ft_mine", {**GRPO, "ctrl_sup_find": "supervised control: the same 400 steps, lr 1e-4"})
    grpo_table("grpo_find_val", "ft_mine_find_lr1e-3", GRPO_FIND)
    grpo_figure({"grpo_lr1e-4": "three tasks, lr 1e-4", "grpo_lr3e-4": "three tasks, lr 3e-4", "grpo_find": "find only, lr 1e-4"})


if __name__ == "__main__":
    main()
