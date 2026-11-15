import math

import torch
import torch.nn.functional as F

from alseg.voc import IGNORE, NUM_CLASSES


class Heads:
    def __init__(self, weight, bias, mean, std):
        self.weight, self.bias = weight, bias
        self.mean, self.std = mean, std

    @property
    def members(self):
        return self.weight.shape[0]

    def logits(self, patches):
        x = (patches.float() - self.mean) / self.std
        out = torch.einsum("bhwd,kcd->bkchw", x, self.weight)
        return out + self.bias[None, :, :, None, None]

    def member(self, k):
        return Heads(self.weight[k : k + 1], self.bias[k : k + 1], self.mean, self.std)


def feature_stats(patches, chunk=256):
    d = patches.shape[-1]
    s = torch.zeros(d, dtype=torch.double, device=patches.device)
    s2 = torch.zeros(d, dtype=torch.double, device=patches.device)
    n = 0
    for i in range(0, len(patches), chunk):
        x = patches[i : i + chunk].double().reshape(-1, d)
        s += x.sum(0)
        s2 += (x * x).sum(0)
        n += x.shape[0]
    mean = s / n
    std = (s2 / n - mean * mean).clamp_min(1e-12).sqrt()
    return mean.float(), std.float()


def upsample(logits, size):
    b, k, c, h, w = logits.shape
    out = F.interpolate(logits.reshape(b, k * c, h, w), size=size, mode="bilinear", align_corners=False)
    return out.reshape(b, k, c, *size)


def train_heads(patches, masks, cfg, seed, stats, member_mask=None):
    device = patches.device
    n, _, _, d = patches.shape
    if member_mask is None:
        member_mask = torch.ones(1, n, dtype=torch.bool, device=device)
    member_mask = member_mask.to(device)
    k = member_mask.shape[0]
    hc = cfg["head"]
    steps = max(hc["min_steps"], math.ceil(hc["epochs"] * n / hc["batch"]))
    gen = torch.Generator(device=device).manual_seed(seed)
    weight = (torch.randn(k, NUM_CLASSES, d, generator=gen, device=device) * 0.01).requires_grad_()
    bias = torch.zeros(k, NUM_CLASSES, device=device, requires_grad=True)
    opt = torch.optim.AdamW([weight, bias], lr=hc["lr"], weight_decay=hc["wd"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    heads = Heads(weight, bias, *stats)
    size = masks.shape[1:]
    batch = min(hc["batch"], n)
    for _ in range(steps):
        idx = torch.randint(n, (batch,), generator=gen, device=device)
        logits = upsample(heads.logits(patches[idx]), size)
        target = masks[idx].long()
        ce = F.cross_entropy(
            logits.flatten(0, 1), target[:, None].expand(-1, k, -1, -1).flatten(0, 1),
            ignore_index=IGNORE, reduction="none",
        ).view(batch, k, *size)
        valid = (target != IGNORE)[:, None].float()
        w = member_mask[:, idx].T.float()[:, :, None, None]
        loss = ((ce * w).sum((0, 2, 3)) / (valid * w).sum((0, 2, 3)).clamp_min(1)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    return Heads(weight.detach(), bias.detach(), *stats)


def kfold_members(n, k, seed, device):
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=gen)
    fold = torch.empty(n, dtype=torch.long)
    fold[perm] = torch.arange(n) % k
    mask = torch.stack([fold != j for j in range(k)])
    return mask.to(device), fold.to(device)
