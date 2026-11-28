import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha, dropout=0.0):
        super().__init__()
        self.base = base
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.empty(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        update = F.linear(F.linear(self.dropout(x), self.lora_a.to(x.dtype)), self.lora_b.to(x.dtype))
        return self.base(x) + self.scale * update

    @torch.no_grad()
    def merge(self):
        delta = self.scale * (self.lora_b @ self.lora_a)
        self.base.weight += delta.to(self.base.weight.dtype)
        return self.base


def add_lora(model, targets, r, alpha, dropout=0.0):
    wrapped = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                child.weight.requires_grad_(False)
                layer = LoRALinear(child, r, alpha, dropout).to(child.weight.device)
                setattr(module, child_name, layer)
                wrapped.append(f"{name}.{child_name}")
    return wrapped


def merge_lora(model):
    for module in list(model.modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.merge())


def lora_parameters(model):
    return [p for n, p in model.named_parameters() if n.endswith(("lora_a", "lora_b"))]
