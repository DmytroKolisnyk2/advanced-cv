"""MIL aggregators over frozen patch features. Every model maps one bag x of shape (N, D) to a dict with
    logit  slide logit (scalar tensor), sigmoid(logit) = P(metastasis); models that predict a probability
           directly put it in "prob" as well
    attn   (N,) non-negative per-patch weights that sum to 1, used for heat-maps and analysis
and implements loss(out, y). Binary task, so all models have a single output logit.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def bce(logit: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logit.reshape(()), y.reshape(()).float())


class MILModel(nn.Module):
    def loss(self, out: dict, y: torch.Tensor) -> torch.Tensor:
        return bce(out["logit"], y)

    def after_step(self) -> None:  # hook for EMA-style updates
        pass


# --------------------------------------------------------------------------------------------- instance level
class MaxMIL(MILModel):
    """Instance-level MIL: an MLP scores every patch, the slide logit is the maximum patch logit
    (the standard MIL assumption Y = max_k y_k)."""

    def __init__(self, d_in: int, hidden: int = 512, dropout: float = 0.25):
        super().__init__()
        self.inst = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        s = self.inst(x).squeeze(-1)
        p = torch.sigmoid(s)
        return {"logit": s.max(), "attn": p / p.sum(), "inst_logit": s}


# --------------------------------------------------------------------------------------------- ABMIL
class GatedAttention(nn.Module):
    """a_k = softmax_k( w^T (tanh(V h_k) * sigmoid(U h_k)) ), Ilse et al. 2018."""

    def __init__(self, dim: int, hidden: int, dropout: float = 0.0, gated: bool = True):
        super().__init__()
        self.V = nn.Sequential(nn.Linear(dim, hidden), nn.Tanh(), nn.Dropout(dropout))
        self.U = nn.Sequential(nn.Linear(dim, hidden), nn.Sigmoid(), nn.Dropout(dropout)) if gated else None
        self.w = nn.Linear(hidden, 1)

    def forward(self, h):
        a = self.V(h)
        if self.U is not None:
            a = a * self.U(h)
        return self.w(a).squeeze(-1)  # attention logits u_k


class ABMIL(MILModel):
    def __init__(self, d_in: int, hidden: int = 512, attn_dim: int = 256, dropout: float = 0.25, gated: bool = True):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.attention = GatedAttention(hidden, attn_dim, dropout, gated)
        self.classifier = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.fc(x)
        u = self.attention(h)
        a = torch.softmax(u, 0)
        z = a @ h
        return {"logit": self.classifier(z).squeeze(), "attn": a, "attn_logit": u, "h": h}


# --------------------------------------------------------------------------------------------- CLAM-SB
class CLAMSB(ABMIL):
    """CLAM single-branch (Lu et al. 2021): gated ABMIL plus an instance-level clustering loss. For the true
    class c, the k most attended patches are pseudo-labelled positive and the k least attended negative, and the
    instance classifier of class c is trained on them (subtyping=False, so no out-of-class branch)."""

    def __init__(self, d_in: int, hidden: int = 512, attn_dim: int = 256, dropout: float = 0.25, k_sample: int = 8,
                 bag_weight: float = 0.7):
        super().__init__(d_in, hidden, attn_dim, dropout, gated=True)
        self.inst_classifiers = nn.ModuleList([nn.Linear(hidden, 2) for _ in range(2)])
        self.k = k_sample
        self.bag_weight = bag_weight

    def loss(self, out, y):
        a, h = out["attn"], out["h"]
        k = min(self.k, len(a) // 2)
        bag_loss = bce(out["logit"], y)
        if k < 1:
            return bag_loss
        top_p = torch.topk(a, k).indices
        top_n = torch.topk(-a, k).indices
        inst = torch.cat([h[top_p], h[top_n]])
        target = torch.cat([torch.ones(k), torch.zeros(k)]).long().to(h.device)
        inst_loss = F.cross_entropy(self.inst_classifiers[int(y)](inst), target)
        return self.bag_weight * bag_loss + (1 - self.bag_weight) * inst_loss


# --------------------------------------------------------------------------------------------- TransMIL
def moore_penrose_pinv(x: torch.Tensor, iters: int = 6) -> torch.Tensor:
    abs_x = x.abs()
    z = x.transpose(-1, -2) / (abs_x.sum(-1).max() * abs_x.sum(-2).max())
    eye = torch.eye(x.shape[-1], device=x.device, dtype=x.dtype)
    for _ in range(iters):
        xz = x @ z
        z = 0.25 * z @ (13 * eye - xz @ (15 * eye - xz @ (7 * eye - xz)))
    return z


class NystromAttention(nn.Module):
    """Nystrom approximation of softmax self-attention (Xiong et al. 2021) as used by TransMIL: m landmarks
    (segment means of queries and keys) give O(N m) cost instead of O(N^2)."""

    def __init__(self, dim: int, heads: int = 8, dim_head: int = 64, landmarks: int = 256, pinv_iters: int = 6,
                 residual_kernel: int = 33, dropout: float = 0.1):
        super().__init__()
        inner = heads * dim_head
        self.h, self.m, self.iters = heads, landmarks, pinv_iters
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))
        self.res_conv = nn.Conv2d(heads, heads, (residual_kernel, 1), padding=(residual_kernel // 2, 0), groups=heads,
                                  bias=False)
        self.cls_attn = None  # exact attention row of token 0, filled when keep_cls_attn is set
        self.keep_cls_attn = False

    def forward(self, x):
        b, n, _ = x.shape
        pad = (self.m - n % self.m) % self.m
        if pad:
            x = F.pad(x, (0, 0, pad, 0))
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (t.reshape(b, -1, self.h, t.shape[-1] // self.h).transpose(1, 2) for t in (q, k, v))
        q = q * self.scale
        l = x.shape[1] // self.m
        q_l = q.reshape(b, self.h, self.m, l, -1).mean(3)
        k_l = k.reshape(b, self.h, self.m, l, -1).mean(3)
        with torch.autocast(x.device.type, enabled=False):  # the iterative pseudo-inverse needs float32
            q, k, v, q_l, k_l = (t.float() for t in (q, k, v, q_l, k_l))
            attn1 = torch.softmax(q @ k_l.transpose(-1, -2), -1)
            attn2 = torch.softmax(q_l @ k_l.transpose(-1, -2), -1)
            attn3 = torch.softmax(q_l @ k.transpose(-1, -2), -1)
            out = (attn1 @ moore_penrose_pinv(attn2, self.iters)) @ (attn3 @ v)
            out = out + self.res_conv(v)
            if self.keep_cls_attn:  # token 0 of the unpadded sequence is the class token
                self.cls_attn = torch.softmax(q[:, :, pad:pad + 1] @ k[:, :, pad:].transpose(-1, -2), -1)[0, :, 0].mean(0)
        out = out.transpose(1, 2).reshape(b, x.shape[1], -1)
        return self.to_out(out)[:, -n:]


class TransLayer(nn.Module):
    def __init__(self, dim: int = 512):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim, heads=8, dim_head=dim // 8, landmarks=dim // 2)

    def forward(self, x):
        return x + self.attn(self.norm(x))


class PPEG(nn.Module):
    """Pyramid position encoding generator: depthwise 7x7, 5x5 and 3x3 convolutions over the tokens laid out
    on a square grid, added to the tokens (the class token is passed through)."""

    def __init__(self, dim: int = 512):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, H, W):
        cls, feat = x[:, :1], x[:, 1:]
        f = feat.transpose(1, 2).reshape(x.shape[0], -1, H, W)
        f = self.proj(f) + f + self.proj1(f) + self.proj2(f)
        return torch.cat([cls, f.flatten(2).transpose(1, 2)], 1)


class TransMIL(MILModel):
    """TransMIL (Shao et al. 2021): two Nystrom self-attention layers with a PPEG between them; the class token
    is classified. Tokens are laid out on a square in bag order, padded by repeating the first tokens."""

    def __init__(self, d_in: int, hidden: int = 512, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
        self.layer1 = TransLayer(hidden)
        self.ppeg = PPEG(hidden)
        self.layer2 = TransLayer(hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.layer2.attn.keep_cls_attn = True

    def forward(self, x):
        h = self.fc1(x)[None]
        n = h.shape[1]
        side = math.ceil(math.sqrt(n))
        add = side * side - n
        h = torch.cat([h, h[:, :add]], 1)
        h = torch.cat([self.cls_token, h], 1)
        h = self.layer1(h)
        h = self.ppeg(h, side, side)
        h = self.layer2(h)
        cls = self.norm(h)[:, 0]
        a = self.layer2.attn.cls_attn[1:n + 1]  # class-token attention over the real patches (last layer)
        return {"logit": self.fc2(cls).squeeze(), "attn": a / a.sum()}


# --------------------------------------------------------------------------------------------- DSMIL
class DSMIL(MILModel):
    """DSMIL (Li et al. 2021). Stream 1: instance classifier, max-pooled. Stream 2: attention of every patch to
    the critical (top-scoring) patch, A_k = softmax_k(<q_k, q_m> / sqrt(d)), bag embedding b = sum_k A_k v_k,
    classified by a 1D convolution. Prediction = mean of the two streams' probabilities."""

    def __init__(self, d_in: int, q_dim: int = 128, dropout_v: float = 0.0):
        super().__init__()
        self.i_classifier = nn.Linear(d_in, 1)
        self.q = nn.Sequential(nn.Linear(d_in, q_dim), nn.ReLU(), nn.Linear(q_dim, q_dim), nn.Tanh())
        self.v = nn.Sequential(nn.Dropout(dropout_v), nn.Linear(d_in, d_in), nn.ReLU())
        self.fcc = nn.Conv1d(1, 1, kernel_size=d_in)

    def forward(self, x):
        c = self.i_classifier(x).squeeze(-1)
        m = torch.argmax(c.detach())
        Q = self.q(x)
        A = torch.softmax(Q @ Q[m] / math.sqrt(Q.shape[1]), 0)
        b = A @ self.v(x)
        bag_logit = self.fcc(b[None, None]).squeeze()
        max_logit = c.max()
        prob = 0.5 * (torch.sigmoid(bag_logit) + torch.sigmoid(max_logit))
        return {"logit": torch.logit(prob.clamp(1e-6, 1 - 1e-6)), "prob": prob, "attn": A,
                "bag_logit": bag_logit, "max_logit": max_logit}

    def loss(self, out, y):
        return 0.5 * bce(out["bag_logit"], y) + 0.5 * bce(out["max_logit"], y)


# --------------------------------------------------------------------------------------------- ASMIL
def sigmax(x: torch.Tensor, dim: int = -1, eps: float = 1e-8) -> torch.Tensor:
    """Normalised sigmoid: sigmoid(x_k) / sum_j sigmoid(x_j). Unlike softmax it saturates, so one large logit
    cannot take all the mass."""
    s = torch.sigmoid(x)
    return s / (s.sum(dim, keepdim=True) + eps)


class MHAPool(nn.Module):
    """Multi-head cross-attention of learned query tokens over the bag (as in ACMIL/ASMIL)."""

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.h = heads
        self.q_proj, self.k_proj, self.v_proj = (nn.Linear(dim, dim) for _ in range(3))
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, kv):
        """q: (T, dim) queries, kv: (N, dim). Returns pooled (T, dim) and attention logits (heads, T, N)."""
        T, N, dim = q.shape[0], kv.shape[0], q.shape[1]
        d = dim // self.h
        Q = self.q_proj(q).reshape(T, self.h, d).transpose(0, 1)
        K = self.k_proj(kv).reshape(N, self.h, d).transpose(0, 1)
        V = self.v_proj(kv).reshape(N, self.h, d).transpose(0, 1)
        logits = Q @ K.transpose(-1, -2) / math.sqrt(d)
        out = (torch.softmax(logits, -1) @ V).transpose(0, 1).reshape(T, dim)
        return self.norm(self.drop(self.out_proj(out))), logits


class _TokenAttention(nn.Module):
    """The part of ASMIL that produces patch attention: feature reduction + n_token query tokens."""

    def __init__(self, d_in: int, dim: int, n_token: int, heads: int):
        super().__init__()
        self.reduce = nn.Sequential(nn.Linear(d_in, dim, bias=False), nn.ReLU())
        self.attn = nn.ModuleList([MHAPool(dim, heads) for _ in range(n_token)])
        self.q = nn.Parameter(torch.randn(n_token, dim) * 1e-6)

    def forward(self, x):
        h = self.reduce(x)
        feats, logits = zip(*(m(self.q[i:i + 1], h) for i, m in enumerate(self.attn)))
        return h, torch.cat(feats, 0), torch.cat(logits, 1)  # (N, dim), (T, dim), (heads, T, N)


class ASMIL(MILModel):
    """ASMIL (Ye et al., ICLR 2026), adapted to one output logit.
    * multi-token attention: n_token query tokens each attend over the bag (8 heads); a class token attends over
      the token features to form the slide embedding;
    * token random dropping (TRD): during training n_drop token features are removed before the bag attention;
    * anchor model: an EMA copy of the attention part; its attention logits, normalised with the normalised
      sigmoid at temperature temp, are a soft target for the student's softmax attention,
      L_kd = -mean(A_anchor * log A_student).
    The released code only updates the EMA when the student weights contain NaN (so the anchor stays at its
    random initialisation); ``ema_update=False`` reproduces that, the default follows the paper.
    ``in_norm`` (diagnostic, not part of ASMIL): "slide" standardises every feature over the patches of the slide,
    "layernorm" applies a learnable LayerNorm to every patch; the anchor sees the same normalised input.
    """

    def __init__(self, d_in: int, dim: int = 128, n_token: int = 8, n_drop: int = 2, heads: int = 8,
                 temp: float = 0.5, ema_decay: float = 0.999, ema_update: bool = True, kd_weight: float = 1.0,
                 in_norm: str = "none"):
        super().__init__()
        assert in_norm in ("none", "slide", "layernorm")
        self.in_norm = in_norm
        self.ln = nn.LayerNorm(d_in) if in_norm == "layernorm" else nn.Identity()
        self.part = _TokenAttention(d_in, dim, n_token, heads)
        self.bag_attention = MHAPool(dim, heads)
        self.cls = nn.Parameter(torch.zeros(1, dim))
        self.classifier = nn.Linear(dim, 1)
        self.n_token, self.n_drop, self.temp = n_token, n_drop, temp
        self.ema_decay, self.ema_update, self.kd_weight = ema_decay, ema_update, kd_weight
        self.anchor = [copy.deepcopy(self.part)]  # in a list: not a registered submodule, not optimised
        for p in self.anchor[0].parameters():
            p.requires_grad_(False)

    def _apply(self, fn, *args, **kwargs):  # keep the anchor on the same device/dtype
        super()._apply(fn, *args, **kwargs)
        self.anchor[0]._apply(fn, *args, **kwargs)
        return self

    def forward(self, x):
        if self.in_norm == "slide":
            x = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True) + 1e-3)
        x = self.ln(x)
        _, feats, logits = self.part(x)
        if self.training and self.n_drop > 0:
            keep = torch.randperm(self.n_token, device=x.device)[self.n_drop:]
            feats = feats[keep]
        z, _ = self.bag_attention(self.cls, feats)
        a = torch.softmax(logits, -1).mean((0, 1))
        return {"logit": self.classifier(z).squeeze(), "attn": a / a.sum(), "attn_logit": logits, "x": x.detach()}

    def loss(self, out, y):
        loss = bce(out["logit"], y)
        if self.kd_weight > 0:
            with torch.no_grad():
                self.anchor[0].train(self.training)
                _, _, a_logits = self.anchor[0](out["x"])
                target = sigmax(a_logits / self.temp, -1)
            log_a = torch.log_softmax(out["attn_logit"], -1)
            loss = loss + self.kd_weight * -(target * log_a).mean()
        return loss

    @torch.no_grad()
    def after_step(self):
        if not self.ema_update:
            return
        for pa, ps in zip(self.anchor[0].parameters(), self.part.parameters()):
            pa.mul_(self.ema_decay).add_(ps.detach(), alpha=1 - self.ema_decay)


MODELS = {"maxmil": MaxMIL, "abmil": ABMIL, "clam_sb": CLAMSB, "transmil": TransMIL, "dsmil": DSMIL, "asmil": ASMIL}


class InputStd(MILModel):
    """Standardise the patch features in front of an unchanged aggregator (H17, Block 4 of HYPOTHESES.md).

    "global": every dimension with the mean / std of all training patches of the fold (set by set_input_stats
    from the training bags only); "slide": with the mean / std of the patches of the slide itself.
    """

    def __init__(self, inner: MILModel, d_in: int, mode: str = "global"):
        super().__init__()
        assert mode in ("global", "slide")
        self.inner, self.mode = inner, mode
        self.needs_input_stats = mode == "global"
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))

    def forward(self, x):
        if self.mode == "slide":
            x = (x - x.mean(0, keepdim=True)) / (x.std(0, keepdim=True, unbiased=False) + 1e-3)
        else:
            x = (x - self.mu) / (self.sd + 1e-3)
        return self.inner(x)

    def loss(self, out, y):
        return self.inner.loss(out, y)

    def after_step(self):
        self.inner.after_step()

    @torch.no_grad()
    def set_input_stats(self, bags):
        n, s1, s2 = 0, 0.0, 0.0
        for x in bags:
            x = x.float()
            n, s1, s2 = n + len(x), s1 + x.sum(0), s2 + (x * x).sum(0)
        mu = s1 / n
        self.mu.copy_(mu)
        self.sd.copy_((s2 / n - mu * mu).clamp_min(0).sqrt())


def build_model(name: str, d_in: int, **kwargs) -> MILModel:
    from . import own  # registers the own modification(s)
    if name in own.MODELS:
        return own.MODELS[name](d_in, **kwargs)
    input_std = kwargs.pop("input_std", None)
    model = MODELS[name](d_in, **kwargs)
    return InputStd(model, d_in, input_std) if input_std else model
