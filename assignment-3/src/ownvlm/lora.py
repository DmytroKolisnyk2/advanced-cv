import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout=0.0, context=None):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.context = context
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    @property
    def weight(self):
        return self.base.weight

    def position_mask(self, x):
        mask = self.context.get("image_mask")
        if mask is None or x.dim() != 3 or mask.shape[1] != x.shape[1]:
            return None
        if mask.shape[0] != x.shape[0]:
            mask = mask.repeat_interleave(x.shape[0] // mask.shape[0], dim=0)
        return mask.unsqueeze(-1).to(x.dtype)

    def forward(self, x):
        out = self.base(x)
        mask = None
        if self.context is not None:
            mask = self.position_mask(x)
            if mask is None:
                return out
        update = F.linear(F.linear(self.dropout(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        if mask is not None:
            update = update * mask
        return out + self.scale * update

    @torch.no_grad()
    def merge(self):
        weight = self.base.weight
        weight += (self.scale * (self.lora_b @ self.lora_a)).to(weight.dtype)
        return self.base


def add_lora(model, targets, r, alpha, dropout=0.0, context=None):
    wrapped = []
    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            continue
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, (nn.Linear, LoRALinear)):
                child.requires_grad_(False)
                layer = LoRALinear(child, r, alpha, dropout, context).to(child.weight.device)
                setattr(module, child_name, layer)
                wrapped.append(f"{name}.{child_name}")
    return wrapped


def merge_lora(model):
    for module in list(model.modules()):
        if isinstance(module, LoRALinear):
            continue
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear) and child.context is None:
                setattr(module, child_name, child.merge())


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if n.endswith(("lora_a", "lora_b")) and p.requires_grad]


def strip_lora(model):
    for module in list(model.modules()):
        if isinstance(module, LoRALinear):
            continue
        for child_name, child in list(module.named_children()):
            while isinstance(child, LoRALinear):
                child = child.base
                setattr(module, child_name, child)
