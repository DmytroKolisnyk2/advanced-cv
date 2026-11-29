import json
import time

import numpy as np
import pandas as pd
import torch

from ownvlm.boxes import decode_answer, iou
from ownvlm.data import ExampleDataset, epoch_batches, load_refs, object_examples, store_path, train_loader
from ownvlm.evaluate import find_eval
from ownvlm.metrics import mcnemar_exact
from ownvlm.runs import CHECKPOINTS, RESULTS, save_config, start, trainable_state
from ownvlm.train import atomic_save, autocast, parameter_groups, parameter_report


def advantages(rewards, kind="grpo", eps=1e-6):
    rewards = np.asarray(rewards, dtype=np.float64)
    centred = rewards - rewards.mean(axis=-1, keepdims=True)
    if kind == "dr_grpo":
        return centred
    return centred / (rewards.std(axis=-1, keepdims=True) + eps)


def informative(rewards, tolerance=1e-6):
    rewards = np.asarray(rewards)
    return rewards.max(axis=-1) - rewards.min(axis=-1) > tolerance


def rewards_for(examples, answers, style, group):
    rewards, parsed, area_ratio = [], [], []
    for i, text in enumerate(answers):
        example = examples[i // group]
        box, _ = decode_answer(text, style, example["width"], example["height"])
        rewards.append(float(iou(box, example["box"])) if box is not None else 0.0)
        parsed.append(box is not None)
        if box is not None:
            target = example["box"]
            area_ratio.append((box[2] - box[0]) * (box[3] - box[1]) / ((target[2] - target[0]) * (target[3] - target[1])))
    return np.array(rewards).reshape(-1, group), np.array(parsed), area_ratio


def behaviour(rows, examples):
    by_id = {e["sent_id"]: e for e in examples}
    ratios, whole = [], []
    for row in rows:
        if row["box"] is None:
            continue
        e, box = by_id[row["sent_id"]], row["box"]
        area = (box[2] - box[0]) * (box[3] - box[1])
        target = (e["box"][2] - e["box"][0]) * (e["box"][3] - e["box"][1])
        ratios.append(area / target)
        whole.append(area / (e["width"] * e["height"]) > 0.9)
    ious = np.array([r["iou"] for r in rows])
    return {"acc": float(np.mean([r["hit"] for r in rows])), "mean_iou": float(ious.mean()),
            "parse_fail": float(np.mean([not r["parsed"] for r in rows])),
            "extra_text": float(np.mean(["extra_text" in r["flags"] for r in rows])),
            "median_area_ratio": float(np.median(ratios)), "mean_area_ratio": float(np.mean(ratios)),
            "whole_image_boxes": float(np.mean(whole)), "iou_0.3_0.5": float(np.mean((ious >= 0.3) & (ious < 0.5))),
            "iou_0.5_0.6": float(np.mean((ious >= 0.5) & (ious < 0.6)))}


def train_grpo(cfg, log=print):
    name, spec, rl = cfg["name"], cfg["train"], cfg["grpo"]
    ckpt_dir, out_dir = CHECKPOINTS / name, RESULTS / name
    save_config(cfg)
    if (ckpt_dir / "final.pt").exists():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.manual_seed(spec["seed"])
    style, group = cfg["box_format"], rl["group"]

    model = start(cfg).to(device)
    groups = parameter_groups(model, spec)
    report = parameter_report(model, groups)
    optimizer = torch.optim.AdamW(groups, weight_decay=0.0)
    trainable = [p for g in groups for p in g["params"]]

    examples = object_examples(load_refs(cfg, "train"), "find")
    dataset = ExampleDataset(examples, store_path(cfg, "refcoco"), cfg["prompts"], style)
    loader = train_loader(dataset, epoch_batches(len(examples), rl["prompts"], spec["seed"], 0, rl["steps"]), spec["workers"])
    val_all = object_examples(load_refs(cfg, "val"), "find")
    val_examples = val_all[::max(1, len(val_all) // rl["val_examples"])][:rl["val_examples"]]

    def validate(step):
        model.eval()
        _, rows = find_eval(model, cfg, val_examples)
        model.train()
        return {"step": step, **behaviour(rows, val_examples)}

    curve, history = [validate(0)], []
    log(f"[{name}] step 0 val {curve[-1]} parameters {report}")
    model.train()
    seconds, tick = 0.0, time.time()
    for step, batch in enumerate(loader, start=1):
        chunk = [examples[i] for i in batch["index"].tolist()]
        with torch.no_grad(), autocast(device):
            tokens = model.encode_images(batch["image"])
            model.eval()
            answers, _ = model.generate(None, batch["prompt"], cfg["eval"]["box_max_new_tokens"], sample=True,
                                        temperature=rl["temperature"], num_return=group, image_tokens=tokens)
            model.train()
        rewards, parsed, ratios = rewards_for(chunk, answers, style, group)
        keep = informative(rewards)
        advantage = advantages(rewards, rl["advantage"])
        row = {"step": step, "reward": float(rewards.mean()), "best_of_group": float(rewards.max(1).mean()),
               "skipped_groups": float(1 - keep.mean()), "sample_parse_fail": float(1 - parsed.mean()),
               "sample_area_ratio": float(np.median(ratios)) if ratios else float("nan"),
               "distinct_answers": float(np.mean([len(set(answers[i * group:(i + 1) * group])) for i in range(len(chunk))]))}
        if keep.any():
            index = np.flatnonzero(np.repeat(keep, group))
            repeated = tokens.repeat_interleave(group, 0)
            loss_sum, nll_sum = 0.0, 0.0
            for begin in range(0, len(index), rl["update_batch"]):
                part = index[begin:begin + rl["update_batch"]]
                weights = torch.tensor(advantage.reshape(-1)[part], dtype=torch.float32, device=device)
                with autocast(device):
                    _, nll, length = model.nll(None, [batch["prompt"][i // group] for i in part], [answers[i] for i in part],
                                               image_tokens=repeated[torch.as_tensor(part, device=device)])
                log_prob = -nll / length if rl["length_normalised"] else -nll
                loss = -(weights * log_prob).sum() / len(answers)
                loss.backward()
                loss_sum += loss.item()
                nll_sum += nll.sum().item()
            torch.nn.utils.clip_grad_norm_(trainable, spec["grad_clip"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            row["loss"] = loss_sum
            row["sample_nll"] = nll_sum / len(index)
        history.append(row)
        if step % rl["eval_every"] == 0 or step == rl["steps"]:
            seconds += time.time() - tick
            curve.append({**validate(step), "gpu_minutes": seconds / 60})
            recent = pd.DataFrame(history[-rl["eval_every"]:]).mean().to_dict()
            log(f"[{name}] step {step}/{rl['steps']} val acc {curve[-1]['acc']:.4f} iou {curve[-1]['mean_iou']:.4f} "
                f"reward {recent['reward']:.3f} skipped {recent['skipped_groups']:.3f}")
            tick = time.time()

    atomic_save(trainable_state(model), ckpt_dir / "final.pt")
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve).to_csv(out_dir / "val_curve.csv", index=False)
    pd.DataFrame(history).to_csv(out_dir / "train_curve.csv", index=False)
    (out_dir / "train.json").write_text(json.dumps({"name": name, "steps": rl["steps"], "gpu_minutes": seconds / 60,
                                                    "samples": rl["steps"] * rl["prompts"] * group, "parameters": report,
                                                    "first": curve[0], "final": curve[-1]}, indent=1))


def before_after(before_rows, after_rows, examples):
    before = {r["sent_id"]: r for r in before_rows}
    after_rows = [r for r in after_rows if r["sent_id"] in before]
    before_rows = [before[r["sent_id"]] for r in after_rows]
    hits_before = [r["hit"] for r in before_rows]
    hits_after = [r["hit"] for r in after_rows]
    return {"n": len(after_rows), "before": behaviour(before_rows, examples), "after": behaviour(after_rows, examples),
            "mcnemar_after_vs_before": mcnemar_exact(hits_after, hits_before)}
