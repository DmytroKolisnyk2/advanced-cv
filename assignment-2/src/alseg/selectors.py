from dataclasses import dataclass, field

import numpy as np
import torch
from sklearn.cluster import KMeans

from alseg.herding import greedy_herding, labeled_nn_sigma, median_sigma, min_labeled_sigma, sq_dists, top_b


@dataclass
class Context:
    x: torch.Tensor
    labeled: list
    rng: np.random.Generator
    cfg: dict
    seed: int
    model_out: dict | None = None
    cache: dict = field(default_factory=dict)


def is_ensemble_based(method):
    return method.startswith("unc_") or method.startswith("uherding_")


def is_model_based(method):
    return is_ensemble_based(method) or method == "badge"


def unlabeled(ctx):
    mask = np.ones(len(ctx.x), dtype=bool)
    mask[ctx.labeled] = False
    return np.flatnonzero(mask)


def select_random(ctx, budget):
    return [int(i) for i in ctx.rng.choice(unlabeled(ctx), size=budget, replace=False)], {}


def select_maxherding(ctx, budget):
    rule = ctx.cfg.get("al", {}).get("maxherding_sigma", "median")
    if rule != "median":
        sigma = float(rule)
    else:
        if "median_sigma" not in ctx.cache:
            ctx.cache["median_sigma"] = median_sigma(ctx.x)
        sigma = ctx.cache["median_sigma"]
    return greedy_herding(ctx.x, ctx.labeled, budget, sigma), {"sigma": sigma}


def select_uncertainty(ctx, budget, score):
    return top_b(ctx.model_out["scores"][score], ctx.labeled, budget), {}


def select_uherding(ctx, budget, score):
    rule = ctx.cfg.get("al", {}).get("uherding_sigma", "min")
    sigma = min_labeled_sigma(ctx.x, ctx.labeled) if rule == "min" else labeled_nn_sigma(ctx.x, ctx.labeled, 0.5)
    w = ctx.model_out["scores"][score].clone().float()
    w[torch.as_tensor(ctx.labeled, device=w.device)] = 0.0
    return greedy_herding(ctx.x, ctx.labeled, budget, sigma, weights=w), {"sigma": sigma}


def select_typiclust(ctx, budget):
    cfg = ctx.cfg["typiclust"]
    x = ctx.x.cpu().numpy()
    k = min(len(ctx.labeled) + budget, cfg["max_clusters"], len(x))
    labels = KMeans(n_clusters=k, n_init=1, random_state=ctx.seed).fit_predict(x)
    taken = np.zeros(len(x), dtype=bool)
    taken[ctx.labeled] = True
    sizes = np.bincount(labels, minlength=k)
    selected = []
    for _ in range(budget):
        covered = np.bincount(labels[taken], minlength=k)
        free = np.bincount(labels[~taken], minlength=k)
        ok = (sizes >= cfg["min_cluster"]) & (free > 0)
        if not ok.any():
            ok = free > 0
        order = np.lexsort((-sizes, covered))
        c = next(c for c in order if ok[c])
        pts = np.flatnonzero(labels == c)
        d = sq_dists(ctx.x[pts], ctx.x[pts]).sqrt()
        nn = min(cfg["knn"], len(pts) - 1)
        typ = 1.0 / (d.topk(nn + 1, dim=1, largest=False).values[:, 1:].mean(1) + 1e-8) if nn > 0 else torch.ones(len(pts))
        typ = typ.cpu().numpy()
        typ[taken[pts]] = -np.inf
        pick = int(pts[int(np.argmax(typ))])
        selected.append(pick)
        taken[pick] = True
    return selected, {"clusters": k}


def probcover_delta(ctx):
    cfg = ctx.cfg["probcover"]
    x = ctx.x
    pseudo = torch.as_tensor(KMeans(n_clusters=cfg["clusters"], n_init=3, random_state=0).fit_predict(x.cpu().numpy()),
                             device=x.device)
    d = sq_dists(x, x).sqrt()
    different = pseudo[:, None] != pseudo[None, :]
    best = None
    for delta in np.linspace(0.05, 1.0, 39):
        impure = (different & (d <= delta)).any(1)
        purity = 1.0 - impure.float().mean().item()
        if purity >= cfg["alpha"]:
            best = (float(delta), purity)
    return best or (0.05, None)


def select_probcover(ctx, budget):
    if "delta" not in ctx.cache:
        ctx.cache["delta"] = probcover_delta(ctx)
    delta, purity = ctx.cache["delta"]
    x = ctx.x
    adj = sq_dists(x, x).sqrt() <= delta
    covered = adj[:, ctx.labeled].any(1) if ctx.labeled else torch.zeros(len(x), dtype=torch.bool, device=x.device)
    taken = torch.zeros(len(x), dtype=torch.bool, device=x.device)
    taken[ctx.labeled] = True
    selected = []
    for _ in range(budget):
        gain = (adj & ~covered[None, :]).sum(1)
        gain[taken] = -1
        if gain.max() <= 0:
            pool = (~taken).nonzero().squeeze(1).cpu().numpy()
            c = int(ctx.rng.choice(pool))
        else:
            c = int(torch.argmax(gain))
        selected.append(c)
        taken[c] = True
        covered |= adj[c]
    return selected, {"delta": delta, "purity": purity, "coverage": covered.float().mean().item()}


def select_badge(ctx, budget):
    g = ctx.model_out["grad"]
    cand = torch.as_tensor(unlabeled(ctx), device=g.device)
    gc = g[cand]
    first = int(torch.argmax(gc.norm(dim=1)))
    chosen = [first]
    d2 = sq_dists(gc, gc[first : first + 1]).squeeze(1)
    for _ in range(budget - 1):
        p = (d2 / d2.sum()).double().cpu().numpy()
        p[chosen] = 0
        p = p / p.sum()
        nxt = int(ctx.rng.choice(len(p), p=p))
        chosen.append(nxt)
        d2 = torch.minimum(d2, sq_dists(gc, gc[nxt : nxt + 1]).squeeze(1))
    return [int(cand[i]) for i in chosen], {}


def select(method, ctx, budget):
    if is_model_based(method) and ctx.model_out is None:
        fallback = ctx.cfg.get("al", {}).get("cold_start", "maxherding")
        picked, info = {"maxherding": select_maxherding, "random": select_random}[fallback](ctx, budget)
        return picked, {**info, "fallback": fallback}
    if method == "random":
        return select_random(ctx, budget)
    if method == "maxherding":
        return select_maxherding(ctx, budget)
    if method.startswith("unc_"):
        return select_uncertainty(ctx, budget, method[4:])
    if method.startswith("uherding_"):
        return select_uherding(ctx, budget, method[9:])
    if method == "typiclust":
        return select_typiclust(ctx, budget)
    if method == "probcover":
        return select_probcover(ctx, budget)
    if method == "badge":
        return select_badge(ctx, budget)
    raise ValueError(method)
