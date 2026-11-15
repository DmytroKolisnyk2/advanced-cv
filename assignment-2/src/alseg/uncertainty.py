import numpy as np
import torch

from alseg.head import upsample
from alseg.voc import IGNORE, NUM_CLASSES


def entropy(p, dim):
    return -(p * torch.log(p.clamp_min(1e-12))).sum(dim)


@torch.no_grad()
def ensemble_maps(heads, patches, size, tau):
    p = (upsample(heads.logits(patches), size) / tau).softmax(dim=2)
    p_bar = p.mean(1)
    total = entropy(p_bar, 1)
    aleatoric = entropy(p, 2).mean(1)
    return p_bar, total, aleatoric, (total - aleatoric).clamp_min(0)


def aggregate(u, pred, mode, topq=0.05, num_classes=NUM_CLASSES):
    n = u.shape[0]
    flat = u.reshape(n, -1)
    if mode == "mean":
        return flat.mean(1)
    if mode == "topq":
        k = max(1, int(round(topq * flat.shape[1])))
        return flat.topk(k, dim=1).values.mean(1)
    if mode == "classbal":
        idx = (pred.reshape(n, -1) + torch.arange(n, device=u.device)[:, None] * num_classes).ravel()
        sums = torch.bincount(idx, weights=flat.ravel().double(), minlength=n * num_classes).view(n, num_classes)
        counts = torch.bincount(idx, minlength=n * num_classes).view(n, num_classes)
        present = counts > 0
        means = sums / counts.clamp_min(1)
        return ((means * present).sum(1) / present.sum(1)).float()
    raise ValueError(mode)


SCORES = {
    "ent": ("total", "classbal"),
    "bald": ("epistemic", "topq"),
    "entmean": ("total", "mean"),
    "margin": ("margin", "classbal"),
}


@torch.no_grad()
def pool_scores(heads, patches, size, tau, topq, chunk=32):
    out = {name: [] for name in list(SCORES) + ["total_mean", "aleatoric_mean", "epistemic_mean"]}
    for i in range(0, len(patches), chunk):
        p_bar, total, aleatoric, epistemic = ensemble_maps(heads, patches[i : i + chunk], size, tau)
        top2 = p_bar.topk(2, dim=1).values
        maps = {"total": total, "aleatoric": aleatoric, "epistemic": epistemic, "margin": 1 - (top2[:, 0] - top2[:, 1])}
        pred = p_bar.argmax(1)
        for name, (m, agg) in SCORES.items():
            out[name].append(aggregate(maps[m], pred, agg, topq))
        for m in ("total", "aleatoric", "epistemic"):
            out[f"{m}_mean"].append(maps[m].mean((1, 2)))
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def oof_logits(heads, patches, masks, fold, per_image=4096, seed=0):
    gen = torch.Generator(device=patches.device).manual_seed(seed)
    size = masks.shape[1:]
    logits_all, target_all = [], []
    for i in range(len(patches)):
        lg = upsample(heads.member(int(fold[i])).logits(patches[i : i + 1]), size)[0, 0]
        t = masks[i].long()
        valid = (t != IGNORE).nonzero(as_tuple=True)
        if len(valid[0]) == 0:
            continue
        pick = torch.randperm(len(valid[0]), generator=gen, device=patches.device)[:per_image]
        logits_all.append(lg[:, valid[0][pick], valid[1][pick]].T)
        target_all.append(t[valid[0][pick], valid[1][pick]])
    return torch.cat(logits_all), torch.cat(target_all)


def ece(prob, target, bins=15):
    conf, pred = prob.max(1)
    b = (conf * bins).long().clamp_(max=bins - 1)
    count = torch.bincount(b, minlength=bins).double()
    s_conf = torch.bincount(b, weights=conf.double(), minlength=bins)
    s_acc = torch.bincount(b, weights=(pred == target).double(), minlength=bins)
    return float((s_acc - s_conf).abs().sum() / count.sum().clamp_min(1))


@torch.no_grad()
def fit_temperature(heads, patches, masks, fold, grid, bins=15, seed=0):
    logits, target = oof_logits(heads, patches, masks, fold, seed=seed)
    taus = np.geomspace(grid[0], grid[1], int(grid[2]))
    eces = [ece((logits / t).softmax(1), target, bins) for t in taus]
    best = int(np.argmin(eces))
    return float(taus[best]), {"ece_oof_tau1": ece(logits.softmax(1), target, bins), "ece_oof": float(eces[best])}
