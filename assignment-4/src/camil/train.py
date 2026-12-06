"""Training of one (method, encoder, seed, fold) run with a fixed budget.

Every method gets the same budget: AdamW, cosine schedule over a fixed number of epochs, one bag per step,
gradient clipping. There is no early stopping and no checkpoint selection on the validation fold: the model
after the last epoch is evaluated, so the out-of-fold predictions are an unbiased CV estimate.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .models import build_model
from .own import uses_grid


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-4
    clip: float = 5.0
    warmup_epochs: int = 1
    patch_drop: float = 0.0  # max fraction of patches removed from a training bag (uniform in [0, patch_drop])
    max_patches: int | None = None  # random subsample of very large training bags
    attn_epochs: list[int] = field(default_factory=list)  # epochs (1-based) at which val attention is recorded
    amp: bool = True  # float16 autocast on CUDA (tensor cores); the Nystrom pseudo-inverse always runs in float32


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _auc(y, p) -> float:
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


@torch.no_grad()
def predict(model, bags: dict, ids: list[str], labels=None, keep_attn: bool = False, amp: bool = False):
    model.eval()
    probs, losses, attn = [], [], {}
    for i, sid in enumerate(ids):
        x = bags[sid].float()
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out = model(x)
            p = out["prob"] if "prob" in out else torch.sigmoid(out["logit"])
            if labels is not None:
                losses.append(float(model.loss(out, torch.tensor(labels[i], device=x.device))))
        probs.append(float(p))
        if keep_attn:
            attn[sid] = out["attn"].float().cpu().numpy().astype(np.float16)
    return np.array(probs), (float(np.mean(losses)) if losses else float("nan")), attn


def train_fold(method: str, mkw: dict, cfg: TrainConfig, bags: dict, train_ids, y_train, val_ids, y_val,
               test_ids, seed: int, device) -> dict:
    set_seed(seed)
    d_in = next(iter(bags.values())).shape[1] - (2 if uses_grid(method) else 0)
    model = build_model(method, d_in, **mkw).to(device)
    if getattr(model, "needs_input_stats", False):  # global standardisation from the training slides only
        model.set_input_stats(bags[i] for i in train_ids)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = cfg.epochs * len(train_ids)
    warm = cfg.warmup_epochs * len(train_ids)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    rng = np.random.default_rng(seed)
    amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if device.type == "cuda":
        torch.cuda.synchronize()
        base_mem = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()
    history, attn_hist = [], {}
    y_train = np.asarray(y_train)
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = rng.permutation(len(train_ids))
        tr_loss, tr_p = [], np.zeros(len(train_ids))
        for j in order:
            x = bags[train_ids[j]]
            n = x.shape[0]
            keep = None
            if cfg.patch_drop > 0 and n > 16:
                frac = 1.0 - rng.uniform(0, cfg.patch_drop)
                keep = rng.choice(n, max(16, int(n * frac)), replace=False)
            if cfg.max_patches and n > cfg.max_patches:
                keep = rng.choice(n if keep is None else keep, cfg.max_patches, replace=False)
            if keep is not None:
                x = x[torch.as_tensor(np.sort(keep), device=x.device)]
            y = torch.tensor(y_train[j], device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                out = model(x.float())
                loss = model.loss(out, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.clip)
            scaler.step(opt)
            scaler.update()
            sched.step()
            model.after_step()
            tr_loss.append(loss.item())
            tr_p[j] = float((out["prob"] if "prob" in out else torch.sigmoid(out["logit"])).detach())
        keep_attn = epoch in cfg.attn_epochs
        va_p, va_loss, va_attn = predict(model, bags, val_ids, y_val, keep_attn=keep_attn, amp=amp)
        if keep_attn:
            attn_hist[epoch] = va_attn
        history.append({"epoch": epoch, "train_loss": float(np.mean(tr_loss)), "train_auc": _auc(y_train, tr_p),
                        "val_loss": va_loss, "val_auc": _auc(y_val, va_p), "lr": sched.get_last_lr()[0]})
    train_time = time.time() - t0
    peak_mb = float("nan")
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak_mb = (torch.cuda.max_memory_allocated(device) - base_mem) / 2 ** 20
    va_p, va_loss, va_attn = predict(model, bags, val_ids, y_val, keep_attn=True, amp=amp)
    te_p, _, _ = predict(model, bags, test_ids, amp=amp) if test_ids else (np.array([]), None, None)
    return {"model": model, "history": history, "val_prob": va_p, "val_attn": va_attn, "test_prob": te_p,
            "attn_hist": attn_hist, "train_time_s": train_time, "peak_mem_mb": peak_mb,
            "n_params": sum(p.numel() for p in params)}
