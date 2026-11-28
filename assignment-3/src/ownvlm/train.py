import json
import math
import os
import time

import pandas as pd
import torch

from ownvlm.data import (ExampleDataset, caption_examples, epoch_batches, eval_loader, load_flickr, load_refs,
                         load_scenes, object_examples, store_path, train_loader, training_examples)
from ownvlm.lora import lora_parameters
from ownvlm.model import count_parameters
from ownvlm.runs import CHECKPOINTS, RESULTS, load_trainable, partial_embedding, save_config, start, trainable_state


def autocast(device):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def parameter_groups(model, spec):
    connector = [p for p in model.connector.parameters() if p.requires_grad]
    embedding = model.lm.get_input_embeddings().weight
    groups = [{"params": connector, "lr": spec["lr_connector"], "name": "connector"}] if connector else []
    if spec["regime"] in ("lora", "lora_image"):
        groups.append({"params": lora_parameters(model.lm), "lr": spec["lr_lm"], "name": "lora"})
    elif spec["regime"] == "full":
        groups.append({"params": [p for p in model.lm.parameters() if p.requires_grad], "lr": spec["lr_lm"], "name": "lm"})
    if partial_embedding(model):
        groups.append({"params": [embedding], "lr": spec["lr_new_tokens"], "weight_decay": 0.0, "name": "loc_tokens"})
    return groups


def parameter_report(model, groups):
    report = {g["name"]: sum(p.numel() for p in g["params"]) for g in groups}
    if "loc_tokens" in report:
        report["loc_tokens"] = (model.lm.get_input_embeddings().weight.shape[0] - model.loc_start) * model.lm.config.hidden_size
    report["trainable"] = sum(report.values())
    report["vision"] = count_parameters(model.vision)
    report["lm"] = count_parameters(model.lm) - report.get("lora", 0)
    report["image_tokens"] = model.connector.num_tokens
    return report


def learning_rate_scale(step, total, warmup):
    warm = max(1, int(total * warmup))
    if step < warm:
        return (step + 1) / warm
    return 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))


def validation_examples(cfg):
    spec = cfg["train"]
    if spec["dataset"] == "flickr":
        examples = caption_examples(load_flickr(cfg, "val"), per_caption=True)
    else:
        refs = load_refs(cfg, "val")
        examples = []
        if "find" in spec["tasks"]:
            examples += object_examples(refs, "find")
        if "describe" in spec["tasks"]:
            examples += object_examples(refs, "describe")
        if "caption" in spec["tasks"]:
            examples += caption_examples(load_scenes(cfg, "val"), per_caption=True)
    stride = max(1, len(examples) // spec["eval_examples"])
    return examples[::stride][:spec["eval_examples"]]


@torch.no_grad()
def validation_loss(model, loader, examples, max_answer_tokens):
    model.eval()
    totals, counts = {}, {}
    for batch in loader:
        with autocast(model.device):
            _, nll, tokens = model.nll(batch["image"], batch["prompt"], batch["answer"], max_answer_tokens=max_answer_tokens)
        for index, value, n in zip(batch["index"].tolist(), nll.tolist(), tokens.tolist()):
            task = examples[index]["task"]
            totals[task] = totals.get(task, 0.0) + value
            counts[task] = counts.get(task, 0) + n
    model.train()
    losses = {f"val_{task}": totals[task] / counts[task] for task in totals}
    losses["val_loss"] = sum(totals.values()) / sum(counts.values())
    return losses


def atomic_save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(cfg, log=print):
    name, spec = cfg["name"], cfg["train"]
    ckpt_dir, out_dir = CHECKPOINTS / name, RESULTS / name
    save_config(cfg)
    if spec["examples"] == 0 or (ckpt_dir / "final.pt").exists():
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(spec["seed"])

    model = start(cfg).to(device).train()
    groups = parameter_groups(model, spec)
    report = parameter_report(model, groups)
    optimizer = torch.optim.AdamW(groups, weight_decay=spec["weight_decay"])
    base_lrs = [g["lr"] for g in groups]
    trainable = [p for g in groups for p in g["params"]]
    total_steps = spec["examples"] // spec["batch_size"]
    accumulate = spec.get("accumulate", 1)
    micro_batch = spec["batch_size"] // accumulate

    step, seconds, curve = 0, 0.0, []
    if (ckpt_dir / "last.pt").exists():
        saved = torch.load(ckpt_dir / "last.pt", map_location="cpu")
        load_trainable(model, saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        step, seconds, curve = saved["step"], saved["seconds"], saved["curve"]
        log(f"[{name}] resumed at step {step}/{total_steps}")

    examples = training_examples(cfg)
    style = cfg["box_format"]
    dataset = ExampleDataset(examples, store_path(cfg, spec["dataset"]), cfg["prompts"], style, flip_aug=spec["flip_aug"])
    loader = train_loader(dataset, epoch_batches(len(examples), micro_batch, spec["seed"], step * accumulate,
                                                 total_steps * accumulate), spec["workers"])
    val_examples = validation_examples(cfg)
    val_data = ExampleDataset(val_examples, store_path(cfg, spec["dataset"]), cfg["prompts"], style)
    val_loader = eval_loader(val_data, spec["batch_size"], min(4, spec["workers"]))
    log(f"[{name}] {len(examples)} train examples, {total_steps} steps of {spec['batch_size']}, parameters {report}")

    window = []
    tick = time.time()
    for micro, batch in enumerate(loader, start=1):
        scales = learning_rate_scale(step, total_steps, spec["warmup"])
        for group, lr in zip(optimizer.param_groups, base_lrs):
            group["lr"] = lr * scales
        with autocast(device):
            loss, _, _ = model.nll(batch["image"], batch["prompt"], batch["answer"],
                                   max_answer_tokens=spec["max_answer_tokens"])
        (loss / accumulate).backward()
        window.append(loss.item())
        if micro % accumulate:
            continue
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, spec["grad_clip"])
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        step += 1
        if not math.isfinite(window[-1]):
            raise RuntimeError(f"[{name}] loss is {window[-1]} at step {step}")

        last = step == total_steps
        if step % spec["log_every"] == 0 or last:
            seconds += time.time() - tick
            row = {"step": step, "examples": step * spec["batch_size"], "train_loss": sum(window) / len(window),
                   "lr_scale": scales, "grad_norm": float(grad_norm), "gpu_minutes": seconds / 60}
            window = []
            if step % spec["eval_every"] == 0 or last:
                row.update(validation_loss(model, val_loader, val_examples, spec["max_answer_tokens"]))
                log(f"[{name}] step {step}/{total_steps} " + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "step"))
            curve.append(row)
            tick = time.time()
        if step % spec["ckpt_every"] == 0 and not last:
            seconds += time.time() - tick
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            atomic_save({"model": trainable_state(model), "optimizer": optimizer.state_dict(), "step": step,
                         "seconds": seconds, "curve": curve}, ckpt_dir / "last.pt")
            tick = time.time()

    atomic_save(trainable_state(model), ckpt_dir / "final.pt")
    (ckpt_dir / "last.pt").unlink(missing_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(curve).to_csv(out_dir / "curve.csv", index=False)
    summary = {"name": name, "steps": total_steps, "examples": total_steps * spec["batch_size"],
               "gpu_minutes": seconds / 60, "gpu": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
               "parameters": report, "final": curve[-1] if curve else {}}
    (out_dir / "train.json").write_text(json.dumps(summary, indent=1))
    log(f"[{name}] done in {seconds / 60:.1f} GPU-minutes")
