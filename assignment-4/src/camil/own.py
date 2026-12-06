"""Our MIL modification (Task 3), built from switchable components on top of gated ABMIL so that every
component can be ablated on its own:

  spatial  - spatial context on the real patch grid: patch embeddings are scattered to the slide grid
             (coords / patch_size_level0), a depthwise 3x3 convolution averages each patch with its tissue
             neighbours, and the result is added back (residual). Metastases are contiguous regions, while many
             false-positive patches are isolated (artefacts, single atypical cells).
  topk     - a bag-size-invariant instance branch: a linear patch classifier, slide score = mean of its top-k
             patch logits, trained with its own BCE; the slide logit is the mean of the attention and top-k
             logits. Softmax attention dilutes a small tumour as the bag grows; the top-k mean does not.
  slide_norm - standardise every feature dimension within the slide (subtract the slide mean, divide by the slide
             std over its patches) before the network. Scanner/stain/batch effects are mostly slide-level offsets
             and scales of the features; after this the two centers are no longer separable at patch level
             (center AUC 1.00 -> 0.50, EDA), while a tumour patch still differs from its own slide's background.
  patch_drop (in the train config) - random removal of up to a fraction of the patches of every training bag,
             against over-concentration of attention on a few memorised patches.
  in_norm  - controls for slide_norm (analysis of why it works, H16): "global" standardises every dimension with
             the mean/std over all patches of the training slides of the fold (fixes the scale, keeps slide-level
             offsets), "layernorm" applies a learnable LayerNorm to every patch (fixes the scale of each patch).

Bags of models that use the grid get two extra columns (grid col, grid row) appended to the features.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import GatedAttention, MILModel, bce


class SpatialContext(nn.Module):
    def __init__(self, dim: int, kernel: int = 3):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim, kernel, padding=kernel // 2, groups=dim, bias=False)
        self.proj = nn.Linear(dim, dim)
        self.k = kernel
        nn.init.constant_(self.conv.weight, 1.0 / kernel ** 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, h, grid):
        col, row = grid[:, 0], grid[:, 1]
        H, W = int(row.max()) + 1, int(col.max()) + 1
        dense = h.new_zeros(h.shape[1], H, W)
        dense[:, row, col] = h.T
        mask = h.new_zeros(1, 1, H, W)
        mask[0, 0, row, col] = 1
        count = F.conv2d(mask, h.new_ones(1, 1, self.k, self.k), padding=self.k // 2)[0, 0, row, col]
        ctx = self.conv(dense[None])[0][:, row, col].T * (self.k ** 2 / count[:, None])  # mean over tissue neighbours
        return h + self.proj(F.relu(ctx))


class OursMIL(MILModel):
    uses_grid = True

    def __init__(self, d_in: int, hidden: int = 512, attn_dim: int = 256, dropout: float = 0.25,
                 spatial: bool = True, topk: int = 0, kernel: int = 3, slide_norm: bool = False,
                 in_norm: str = "none"):
        super().__init__()
        assert in_norm in ("none", "global", "layernorm")
        self.slide_norm, self.in_norm = slide_norm, in_norm
        self.needs_input_stats = in_norm == "global"
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.ln = nn.LayerNorm(d_in) if in_norm == "layernorm" else nn.Identity()
        self.fc = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.spatial = SpatialContext(hidden, kernel) if spatial else None
        self.attention = GatedAttention(hidden, attn_dim, dropout, gated=True)
        self.classifier = nn.Linear(hidden, 1)
        self.k = topk
        self.inst = nn.Linear(hidden, 1) if topk > 0 else None

    def forward(self, x):
        x, grid = x[:, :-2], x[:, -2:].round().long()
        if self.slide_norm:
            x = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True, unbiased=False) + 1e-3)
        if self.in_norm == "global":
            x = (x - self.mu) / (self.sd + 1e-3)
        h = self.fc(self.ln(x))
        if self.spatial is not None:
            h = self.spatial(h, grid)
        u = self.attention(h)
        a = torch.softmax(u, 0)
        bag_logit = self.classifier(a @ h).squeeze()
        out = {"attn": a, "bag_logit": bag_logit, "logit": bag_logit}
        if self.inst is not None:
            s = self.inst(h).squeeze(-1)
            inst_logit = torch.topk(s, min(self.k, len(s))).values.mean()
            out.update(inst_logit=inst_logit, logit=0.5 * (bag_logit + inst_logit), inst_score=s)
        return out

    @torch.no_grad()
    def set_input_stats(self, bags):
        """Mean and std of every feature dimension over all patches of the given (training) bags."""
        n, s1, s2 = 0, 0.0, 0.0
        for x in bags:
            x = x[:, :-2].float()
            n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + (x * x).sum(0)
        mu = s1 / n
        self.mu.copy_(mu)
        self.sd.copy_((s2 / n - mu * mu).clamp_min(0).sqrt())

    def loss(self, out, y):
        loss = bce(out["bag_logit"], y)
        if "inst_logit" in out:
            loss = loss + bce(out["inst_logit"], y)
        return loss


MODELS = {"ours": OursMIL}


def uses_grid(method: str) -> bool:
    return method in MODELS and getattr(MODELS[method], "uses_grid", False)
