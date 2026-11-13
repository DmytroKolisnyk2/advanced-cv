import math

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.vision_transformer import Block

from .metric import DLOG

N_BINS = 11
_DLOG = torch.tensor(DLOG, dtype=torch.float32)


def logits_to_curve(logits):
    probs = logits.float().softmax(-1)
    return 100 * torch.cumsum(probs, -1)


def emd_loss(curve, target):
    diff = (curve[:, :-1] - target[:, :-1]).abs()
    return (diff * _DLOG.to(curve.device)).sum(-1).mean()


class TinyViT(nn.Module):
    def __init__(self, img=224, patch=16, dim=192, depth=6, heads=3, mlp=4, drop_path=0.1, num_classes=N_BINS):
        super().__init__()
        num_patches = (img // patch) ** 2
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, num_patches + 1, dim) * 0.02)

        drop_rates = [drop_path * i / max(1, depth - 1) for i in range(depth)]
        self.blocks = nn.ModuleList([
            Block(dim, heads, mlp, qkv_bias=True, drop_path=rate) for rate in drop_rates
        ])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        self.num_features = dim
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)
        cls = self.cls.expand(len(x), -1, -1)
        x = torch.cat([cls, x], 1) + self.pos
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward_head(self, x, pre_logits=False):
        x = x[:, 0]
        if pre_logits:
            return x
        return self.head(x)

    def forward(self, x):
        return self.forward_head(self.forward_features(x))


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad = False
        self.A = nn.Parameter(torch.empty(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        self.scale = alpha / r

    def forward(self, x):
        update = x @ self.A.t() @ self.B.t()
        return self.base(x) + update * self.scale


def add_lora(model, r=8, alpha=16):
    for p in model.parameters():
        p.requires_grad = False

    n_params = 0
    for block in model.blocks:
        block.attn.qkv = LoRALinear(block.attn.qkv, r, alpha)
        block.attn.proj = LoRALinear(block.attn.proj, r, alpha)
        for layer in (block.attn.qkv, block.attn.proj):
            n_params += layer.A.numel() + layer.B.numel()

    for p in model.get_classifier().parameters():
        p.requires_grad = True
    return n_params


def bn_to_gn(module, groups=32):
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_groups = math.gcd(groups, child.num_features)
            gn = nn.GroupNorm(num_groups, child.num_features, affine=True)
            gn.weight.data.copy_(child.weight.data)
            gn.bias.data.copy_(child.bias.data)
            setattr(module, name, gn)
        else:
            bn_to_gn(child, groups)
    return module


def freeze_bn(model):
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


def build_model(cfg):
    arch = cfg["arch"]
    if arch == "tiny_vit":
        return TinyViT(**cfg.get("arch_kwargs", {}))

    kwargs = {
        "pretrained": cfg.get("pretrained", True),
        "num_classes": N_BINS,
        "drop_path_rate": cfg.get("drop_path", 0.0),
    }
    if "vit_" in arch or "deit_" in arch or "eva" in arch:
        kwargs["img_size"] = cfg.get("img") or 224
        if cfg.get("dynamic_img_size"):
            kwargs["dynamic_img_size"] = True
    model = timm.create_model(arch, **kwargs)

    if cfg.get("init_ckpt"):
        state = torch.load(cfg["init_ckpt"], map_location="cpu")
        missing, _ = model.load_state_dict(state, strict=False)
        assert all(k.startswith("head") for k in missing), missing
    if cfg.get("norm") == "groupnorm":
        bn_to_gn(model)
    return model


def head_bias_init(model, prior_curve):
    curve = np.asarray(prior_curve, float)
    bins = np.diff(np.concatenate([[0.0], curve])) / 100
    if hasattr(model, "get_classifier"):
        head = model.get_classifier()
    else:
        head = model.head

    log_mass = np.log(np.clip(bins, 1e-4, None))
    with torch.no_grad():
        head.bias.copy_(torch.tensor(log_mass, dtype=head.bias.dtype))
        head.weight.mul_(0.1)


def features(model, x):
    return model.forward_head(model.forward_features(x), pre_logits=True)


def is_vit(model):
    return hasattr(model, "blocks") and hasattr(model, "patch_embed")


def gpu_augment(x, strength="basic"):
    if strength == "none":
        return x

    b = len(x)
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    flip = torch.rand(b, device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)

    if strength in ("basic", "strong"):
        amp = 0.15 if strength == "basic" else 0.3
        brightness = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * amp
        contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * amp
        saturation = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * amp
        mean = x.mean((1, 2, 3), keepdim=True)
        gray = x.mean(1, keepdim=True)
        x = ((x - mean) * contrast + mean) * brightness
        x = gray + (x - gray) * saturation

    if strength == "strong":
        x = x + torch.randn_like(x) * 0.02
        blur = torch.rand(b, device=x.device) < 0.2
        blurred = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="reflect"), 3, 1)
        x = torch.where(blur[:, None, None, None], blurred, x)
    return x.clamp(0, 1)
