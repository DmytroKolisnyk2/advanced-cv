import torch
import torch.nn as nn
import torch.nn.functional as F


def pixel_shuffle(x, k):
    batch, n, dim = x.shape
    side = int(n ** 0.5)
    assert side * side == n and side % k == 0, (n, k)
    x = x.view(batch, side // k, k, side // k, k, dim).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(batch, (side // k) ** 2, dim * k * k)


def average_pool(x, k):
    batch, n, dim = x.shape
    side = int(n ** 0.5)
    grid = x.transpose(1, 2).reshape(batch, dim, side, side)
    return F.avg_pool2d(grid, k).flatten(2).transpose(1, 2)


class ShuffleLinear(nn.Module):
    def __init__(self, vision_dim, lm_dim, k=4, grid=32):
        super().__init__()
        self.k = k
        self.num_tokens = (grid // k) ** 2
        self.proj = nn.Linear(vision_dim * k * k, lm_dim, bias=False)
        nn.init.normal_(self.proj.weight, std=0.02)

    def forward(self, x):
        return self.proj(pixel_shuffle(x, self.k))


class ShuffleMLP(nn.Module):
    def __init__(self, vision_dim, lm_dim, k=4, grid=32):
        super().__init__()
        self.k = k
        self.num_tokens = (grid // k) ** 2
        self.net = nn.Sequential(nn.Linear(vision_dim * k * k, lm_dim), nn.GELU(), nn.Linear(lm_dim, lm_dim))

    def forward(self, x):
        return self.net(pixel_shuffle(x, self.k))


class PoolMLP(nn.Module):
    def __init__(self, vision_dim, lm_dim, k=4, grid=32):
        super().__init__()
        self.k = k
        self.num_tokens = (grid // k) ** 2
        self.net = nn.Sequential(nn.Linear(vision_dim, lm_dim), nn.GELU(), nn.Linear(lm_dim, lm_dim))

    def forward(self, x):
        return self.net(average_pool(x, self.k))


class ResamplerLayer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, queries, memory):
        kv = self.norm_kv(memory)
        queries = queries + self.attn(self.norm_q(queries), kv, kv, need_weights=False)[0]
        return queries + self.ff(self.norm_ff(queries))


class Resampler(nn.Module):
    def __init__(self, vision_dim, lm_dim, queries=64, depth=2, heads=8, grid=32):
        super().__init__()
        self.num_tokens = queries
        self.queries = nn.Parameter(torch.randn(queries, vision_dim) * 0.02)
        self.position = nn.Parameter(torch.zeros(grid * grid, vision_dim))
        self.layers = nn.ModuleList([ResamplerLayer(vision_dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(vision_dim)
        self.proj = nn.Linear(vision_dim, lm_dim)

    def forward(self, x):
        memory = x + self.position
        queries = self.queries.expand(len(x), -1, -1)
        for layer in self.layers:
            queries = layer(queries, memory)
        return self.proj(self.norm(queries))


CONNECTORS = {"shuffle_linear": ShuffleLinear, "shuffle_mlp": ShuffleMLP, "pool_mlp": PoolMLP, "resampler": Resampler}


def build_connector(spec, vision_dim, lm_dim, grid=32):
    spec = dict(spec)
    return CONNECTORS[spec.pop("type")](vision_dim, lm_dim, grid=grid, **spec)
