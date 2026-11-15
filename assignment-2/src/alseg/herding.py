import torch


def sq_dists(a, b):
    d = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return d.clamp_min_(0)


def gaussian_kernel(a, b, sigma):
    return torch.exp(-sq_dists(a, b) / sigma**2)


def median_sigma(x, max_points=4096, seed=0):
    if len(x) > max_points:
        idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(seed))[:max_points]
        x = x[idx.to(x.device)]
    d = sq_dists(x, x).sqrt()
    iu = torch.triu_indices(len(x), len(x), offset=1, device=x.device)
    return float(d[iu[0], iu[1]].median())


def min_labeled_sigma(x, labeled):
    if len(labeled) < 2:
        return None
    z = x[torch.as_tensor(labeled, device=x.device)]
    d = sq_dists(z, z).sqrt()
    d.fill_diagonal_(float("inf"))
    return float(d.min())


def labeled_nn_sigma(x, labeled, q=0.5):
    if len(labeled) < 2:
        return None
    z = x[torch.as_tensor(labeled, device=x.device)]
    d = sq_dists(z, z).sqrt()
    d.fill_diagonal_(float("inf"))
    return float(torch.quantile(d.min(dim=1).values, q))


class KernelColumns:
    def __init__(self, x, sigma, max_full=16384, chunk=2048):
        self.x, self.sigma, self.chunk = x, sigma, chunk
        self.full = None
        if len(x) <= max_full:
            self.full = gaussian_kernel(x, x, sigma)
            self.full.fill_diagonal_(1.0)

    def __call__(self, cols):
        if self.full is not None:
            return self.full[:, cols]
        k = gaussian_kernel(self.x, self.x[cols], self.sigma)
        k[cols, torch.arange(len(cols), device=k.device)] = 1.0
        return k


def coverage(kc, labeled, n, device):
    m = torch.zeros(n, device=device)
    labeled = torch.as_tensor(labeled, dtype=torch.long, device=device)
    for i in range(0, len(labeled), kc.chunk):
        m = torch.maximum(m, kc(labeled[i : i + kc.chunk]).max(dim=1).values)
    return m


def greedy_herding(x, labeled, budget, sigma, weights=None, max_full=16384, chunk=2048):
    n, device = len(x), x.device
    kc = KernelColumns(x, sigma, max_full=max_full, chunk=chunk)
    w = torch.ones(n, device=device) if weights is None else weights.to(device, torch.float32)
    m = coverage(kc, labeled, n, device)
    is_cand = torch.ones(n, dtype=torch.bool, device=device)
    if len(labeled):
        is_cand[torch.as_tensor(labeled, device=device)] = False
    selected = []
    for _ in range(budget):
        cand = is_cand.nonzero().squeeze(1)
        gains = torch.empty(len(cand), device=device)
        for i in range(0, len(cand), chunk):
            k = kc(cand[i : i + chunk])
            gains[i : i + chunk] = (w[:, None] * (k - m[:, None]).clamp_min(0)).sum(0)
        c = int(cand[torch.argmax(gains)])
        selected.append(c)
        is_cand[c] = False
        m = torch.maximum(m, kc(torch.tensor([c], device=device)).squeeze(1))
    return selected


def top_b(scores, labeled, budget):
    s = scores.clone().float()
    if len(labeled):
        s[torch.as_tensor(labeled, device=s.device)] = -float("inf")
    order = torch.argsort(-s, stable=True)
    return [int(i) for i in order[:budget]]
