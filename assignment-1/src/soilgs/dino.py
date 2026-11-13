import copy
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import build_model, gpu_augment
from .train import gpu_name, normalize, peak_gb, reset_peak


class DINOHead(nn.Module):
    def __init__(self, dim, out=4096, hidden=1024, bottleneck=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, bottleneck),
        )
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(bottleneck, out, bias=False))
        self.last.parametrizations.weight.original0.data.fill_(1)
        self.last.parametrizations.weight.original0.requires_grad = False

    def forward(self, x):
        return self.last(F.normalize(self.mlp(x), dim=-1))


class Wrap(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x):
        feats = self.backbone.forward_features(x)
        return self.head(self.backbone.forward_head(feats, pre_logits=True))


def local_crops(x, n, size):
    crops = []
    for _ in range(n):
        y0, x0 = np.random.randint(0, x.shape[-1] - size + 1, 2)
        crops.append(x[:, :, y0:y0 + size, x0:x0 + size])
    return crops


def dino_adapt(cfg, store, out_dir, probe=None):
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = store.x.device
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed)
    np.random.seed(seed)

    out_dim = cfg.get("out_dim", 4096)
    backbone = build_model({**cfg, "pretrained": True})
    backbone.reset_classifier(0)
    student = Wrap(backbone, DINOHead(backbone.num_features, out_dim)).to(dev)
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad = False
    center = torch.zeros(1, out_dim, device=dev)

    steps = cfg["steps"]
    bs = cfg["batch"]
    n_local = cfg.get("n_local", 4)
    head_only = cfg.get("head_warmup", 200)
    head_params = [p for p in student.head.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": student.backbone.parameters(), "lr": cfg["lr"], "name": "backbone"},
        {"params": head_params, "lr": cfg.get("head_lr", 5e-4), "name": "head"},
    ], weight_decay=0.04)
    for group in opt.param_groups:
        group["base_lr"] = group["lr"]

    tr_ids = np.where(store.index.split == "train")[0]
    student_temp = 0.1
    teacher_temp = cfg.get("teacher_temp", 0.04)
    log = []
    start_time = time.time()
    reset_peak()
    if probe is not None:
        log.append({"step": 0, **probe(teacher.backbone)})

    for step in range(steps):
        cos = 0.5 * (1 + math.cos(math.pi * step / steps))
        momentum = 1 - (1 - cfg.get("momentum", 0.996)) * cos
        warm = min(1.0, (step + 1) / max(1, int(0.1 * steps)))
        for group in opt.param_groups:
            group["lr"] = group["base_lr"] * warm * (0.1 + 0.9 * cos)
            if group["name"] == "backbone" and step < head_only:
                group["lr"] = 0.0

        x = store.batch(np.random.choice(tr_ids, bs))
        g1 = gpu_augment(x.clone(), "basic")
        g2 = gpu_augment(x.clone(), "basic")
        crops = local_crops(x, n_local, cfg.get("local_px", 98))
        locs = [gpu_augment(c.contiguous(), "basic") for c in crops]

        with torch.autocast("cuda", dtype=torch.bfloat16):
            global_views = normalize(torch.cat([g1, g2]))
            t_out = teacher(global_views).float()
            s_glob = student(global_views).float()
            s_loc = student(normalize(torch.cat(locs))).float() if locs else None

        t_prob = F.softmax((t_out - center) / teacher_temp, -1).chunk(2)
        s_views = list(s_glob.chunk(2))
        if locs:
            s_views += list(s_loc.chunk(n_local))

        loss = 0.0
        n_terms = 0
        for ti, tp in enumerate(t_prob):
            for si, sv in enumerate(s_views):
                if si == ti:
                    continue
                loss = loss + torch.sum(-tp * F.log_softmax(sv / student_temp, -1), -1).mean()
                n_terms += 1
        loss = loss / n_terms

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 3.0)
        opt.step()

        with torch.no_grad():
            for ps, pt in zip(student.parameters(), teacher.parameters()):
                pt.mul_(momentum).add_(ps.detach(), alpha=1 - momentum)
            center.mul_(0.9).add_(t_out.mean(0, keepdim=True), alpha=0.1)

        if step % 25 == 0 or step == steps - 1:
            entropy = float(-(t_prob[0] * torch.log(t_prob[0] + 1e-9)).sum(-1).mean())
            log.append({"step": step + 1, "loss": float(loss), "teacher_entropy": entropy, "momentum": momentum})
        if probe is not None and (step + 1) % cfg.get("probe_every", 500) == 0:
            log.append({"step": step + 1, **probe(teacher.backbone)})

    state = {k: v for k, v in teacher.backbone.state_dict().items() if not k.startswith("head")}
    torch.save(state, out_dir / "backbone.pt")
    info = {
        "gpu_hours": (time.time() - start_time) / 3600,
        "peak_mem_gb": peak_gb(),
        "gpu": gpu_name(),
        "log": log,
        "config": cfg,
    }
    (out_dir / "dino_log.json").write_text(json.dumps(info, indent=1))
    return info
