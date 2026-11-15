import numpy as np
import pytest
import torch

from alseg.herding import greedy_herding, gaussian_kernel, labeled_nn_sigma, median_sigma, min_labeled_sigma, top_b
from alseg.selectors import Context, select


def unit_vectors(n=200, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n, d, generator=g), dim=1)


def test_exercise3_maxherding_by_hand():
    x = torch.tensor([[0.0], [1.0], [2.0], [6.0], [7.0], [9.0]])
    assert greedy_herding(x, [], 2, sigma=2.0) == [1, 4]
    gains = gaussian_kernel(x, x, 2.0).sum(0)
    assert torch.topk(gains, 2).indices.tolist() == [1, 2]


def test_exercise4_uherding_by_hand():
    x = torch.tensor([[0.0], [1.0], [2.0], [6.0], [7.0], [9.0]])
    u = torch.tensor([0.2, 0.0, 1.0, 0.2, 1.0, 0.2])
    assert greedy_herding(x, [1], 2, sigma=2.0, weights=u) == [4, 2]
    assert greedy_herding(x, [1], 2, sigma=2.0) == [4, 5]


@pytest.mark.parametrize("labeled", [[], [3, 17, 40]])
def test_constant_weights_equal_maxherding(labeled):
    x = unit_vectors()
    sigma = median_sigma(x)
    plain = greedy_herding(x, labeled, 25, sigma)
    assert greedy_herding(x, labeled, 25, sigma, weights=torch.ones(len(x))) == plain
    assert greedy_herding(x, labeled, 25, sigma, weights=torch.full((len(x),), 0.5)) == plain


@pytest.mark.parametrize("labeled", [[], [3, 17, 40]])
def test_tiny_sigma_equals_top_b(labeled):
    x = unit_vectors()
    u = torch.rand(len(x), generator=torch.Generator().manual_seed(1))
    u[labeled] = 0.0
    assert greedy_herding(x, labeled, 30, sigma=1e-4, weights=u) == top_b(u, labeled, 30)


def test_min_labeled_sigma():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 1.0], [10.0, 0.0]])
    assert min_labeled_sigma(x, [0, 1, 3]) == pytest.approx(5.0)
    assert min_labeled_sigma(x, [0]) is None
    assert labeled_nn_sigma(x, [0, 1, 3]) == pytest.approx(5.0)
    assert labeled_nn_sigma(x, [0, 1, 2, 3], q=0.0) == pytest.approx(min_labeled_sigma(x, [0, 1, 2, 3]))


def fake_context(method, labeled, n=120, seed=0):
    x = unit_vectors(n)
    g = torch.Generator().manual_seed(seed)
    cfg = {"typiclust": {"knn": 5, "min_cluster": 2, "max_clusters": 50}, "probcover": {"alpha": 0.95, "clusters": 5}}
    model_out = {"scores": {k: torch.rand(n, generator=g) for k in ("ent", "bald", "margin", "entmean")},
                 "grad": torch.randn(n, 32, generator=g)}
    return Context(x=x, labeled=list(labeled), rng=np.random.default_rng(seed), cfg=cfg, seed=seed, model_out=model_out)


METHODS = ["random", "maxherding", "unc_ent", "unc_bald", "unc_margin", "uherding_ent", "uherding_bald", "uherding_margin",
           "typiclust", "probcover", "badge"]


@pytest.mark.parametrize("method", METHODS)
def test_no_duplicates_or_labeled(method):
    ctx = fake_context(method, labeled=range(0, 40, 3))
    labeled = set(ctx.labeled)
    for budget in (1, 10, 30):
        picked, _ = select(method, ctx, budget)
        assert len(picked) == budget
        assert len(set(picked)) == budget
        assert not set(picked) & labeled
        ctx.labeled = ctx.labeled + picked
        labeled |= set(picked)


def test_cold_start_fallback_is_maxherding():
    for method in ["unc_ent", "uherding_ent", "badge"]:
        ctx = fake_context(method, labeled=[])
        ctx.model_out = None
        assert select(method, ctx, 21)[0] == select("maxherding", fake_context("maxherding", []), 21)[0]
