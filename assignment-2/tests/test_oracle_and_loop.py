import numpy as np
import pytest
import torch

from alseg.head import feature_stats
from alseg.loop import Store, run_al
from alseg.oracle import Oracle, OracleError

N_POOL, N_VAL, GRID, DIM, LABEL = 48, 6, 4, 16, 16


def test_oracle_logs_and_refuses_repeats():
    oracle = Oracle(torch.arange(10)[:, None].repeat(1, 4), ids=[f"img{i}" for i in range(10)])
    assert oracle.query([2, 5])[:, 0].tolist() == [2, 5]
    assert [e["id"] for e in oracle.log] == ["img2", "img5"]
    with pytest.raises(OracleError):
        oracle.query([5])
    with pytest.raises(OracleError):
        oracle.query([1, 1])
    with pytest.raises(OracleError):
        oracle.query([10])
    assert oracle.labels_of_labeled()[:, 0].tolist() == [2, 5]


def synthetic_store(pool_masks, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(21, DIM, generator=g) * 3
    cls = torch.randint(0, 21, (N_POOL + N_VAL,), generator=g)
    patches = (centers[cls][:, None, None, :] + torch.randn(N_POOL + N_VAL, GRID, GRID, DIM, generator=g)).half()
    val_masks = [torch.full((20, 24), int(c), dtype=torch.uint8) for c in cls[N_POOL:]]
    x = torch.nn.functional.normalize(patches[:N_POOL].float().mean((1, 2)), dim=1)
    return Store(encoder="synthetic", pool_patches=patches[:N_POOL], pool_masks=pool_masks,
                 val_patches=patches[N_POOL:], val_masks=val_masks, x=x, stats=feature_stats(patches[:N_POOL]),
                 ids_train=[f"p{i}" for i in range(N_POOL)], ids_val=[f"v{i}" for i in range(N_VAL)])


def true_masks(seed=0):
    g = torch.Generator().manual_seed(seed)
    cls = torch.randint(0, 21, (N_POOL + N_VAL,), generator=g)
    return cls[:N_POOL][:, None, None].repeat(1, LABEL, LABEL).to(torch.uint8)


CFG = {
    "head": {"epochs": 2, "min_steps": 20, "batch": 4, "lr": 1e-2, "wd": 1e-4},
    "al": {"budgets": [3, 6, 12]},
    "uncertainty": {"members": 3, "tau_grid": [0.5, 4.0, 5], "ece_bins": 15, "topq": 0.1},
    "typiclust": {"knn": 5, "min_cluster": 2, "max_clusters": 50},
    "probcover": {"alpha": 0.95, "clusters": 5},
}


@pytest.mark.parametrize("method", ["random", "maxherding", "unc_ent", "uherding_bald", "typiclust", "probcover", "badge"])
def test_selection_never_reads_unlabeled_masks(method):
    masks = true_masks()
    rows, picked, oracle_log, _ = run_al(synthetic_store(masks), CFG, method, seed=0, log=lambda m: None)
    queried = sorted(e["index"] for e in oracle_log)
    assert len(queried) == len(set(queried)) == CFG["al"]["budgets"][-1]

    poisoned = masks.clone()
    never = np.setdiff1d(np.arange(N_POOL), queried)
    poisoned[never] = torch.randint(0, 21, poisoned[never].shape, dtype=torch.uint8)
    _, picked2, _, _ = run_al(synthetic_store(poisoned), CFG, method, seed=0, log=lambda m: None)
    assert [p["indices"] for p in picked] == [p["indices"] for p in picked2]
    assert [r["n_labeled"] for r in rows] == CFG["al"]["budgets"]
