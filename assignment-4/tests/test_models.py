import json

import h5py
import numpy as np
import pandas as pd
import pytest
import torch

from camil.models import ASMIL, MODELS, build_model, sigmax
from camil.own import OursMIL

D = 32


def bag(n=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, D, generator=g)


@pytest.mark.parametrize("name", list(MODELS) + ["ours"])
def test_forward_backward(name):
    torch.manual_seed(0)
    kw = {"hidden": 64} if name in ("transmil",) else {}
    m = build_model(name, D, **kw)
    x = bag(37)
    if name == "ours":
        x = torch.cat([x, torch.randint(0, 9, (37, 2)).float()], 1)
    out = m(x)
    assert out["logit"].shape == ()
    assert out["attn"].shape == (37,)
    assert torch.isclose(out["attn"].sum(), torch.tensor(1.0), atol=1e-4)
    loss = m.loss(out, torch.tensor(1))
    loss.backward()
    assert torch.isfinite(loss)


@pytest.mark.parametrize("name", ["maxmil", "abmil", "clam_sb", "dsmil", "asmil"])
def test_permutation_invariance(name):
    torch.manual_seed(0)
    m = build_model(name, D).eval()
    x = bag(40)
    perm = torch.randperm(40)
    with torch.no_grad():
        a, b = m(x), m(x[perm])
    assert torch.allclose(a["logit"], b["logit"], atol=1e-5)
    assert torch.allclose(a["attn"][perm], b["attn"], atol=1e-5)


def test_abmil_exercise_dilution():
    """Exercise 1 of the assignment: softmax attention weight of one tumour patch shrinks as normal patches are added."""
    u = torch.tensor([0.0, 0.0, 0.0, float(np.log(5))])
    assert torch.allclose(torch.softmax(u, 0)[3], torch.tensor(5 / 8))
    u16 = torch.cat([torch.zeros(15), torch.tensor([float(np.log(5))])])
    assert torch.allclose(torch.softmax(u16, 0)[15], torch.tensor(5 / 20))


def test_sigmax_saturates():
    x = torch.tensor([0.0, 0.0, 0.0, 100.0])
    assert torch.softmax(x, 0)[3] > 0.999
    assert sigmax(x, 0)[3] < 0.41  # sigmoid saturates at 1, the others keep 0.5 each


def test_asmil_anchor_ema_and_frozen():
    torch.manual_seed(0)
    for ema in (True, False):
        m = ASMIL(D, dim=32, n_token=4, n_drop=1, heads=4, ema_update=ema)
        before = [p.clone() for p in m.anchor[0].parameters()]
        opt = torch.optim.SGD(m.parameters(), lr=0.1)
        out = m(bag(20))
        m.loss(out, torch.tensor(1)).backward()
        opt.step()
        m.after_step()
        moved = any(not torch.equal(a, b) for a, b in zip(before, m.anchor[0].parameters()))
        assert moved == ema
        assert not any(p is q for p in m.parameters() for q in m.anchor[0].parameters())


def test_asmil_input_norm_is_scale_invariant():
    torch.manual_seed(0)
    x = bag(30)
    s, t = torch.rand(D) + 0.5, torch.randn(D)  # a per-dimension affine change (scanner/stain-like)
    for norm in ("slide", "layernorm"):
        m = ASMIL(D, dim=32, n_token=4, n_drop=1, heads=4, in_norm=norm).eval()
        with torch.no_grad():
            assert torch.allclose(m(x)["logit"], m(0.5 * x + 3.0)["logit"], atol=1e-2)  # global scale and shift
            same = torch.allclose(m(x)["logit"], m(x * s + t)["logit"], atol=1e-2)
        assert same == (norm == "slide")  # only the per-slide standardisation removes a per-dimension change
        m.train()
        out = m(x)
        m.loss(out, torch.tensor(1)).backward()


def test_spatial_context_uses_neighbours():
    torch.manual_seed(0)
    m = OursMIL(D, hidden=16, spatial=True, topk=2).eval()
    torch.nn.init.normal_(m.spatial.proj.weight)
    x = bag(3)
    near = torch.cat([x, torch.tensor([[0, 0], [1, 0], [5, 5]]).float()], 1)
    far = torch.cat([x, torch.tensor([[0, 0], [3, 0], [5, 5]]).float()], 1)
    with torch.no_grad():
        h_near = m.spatial(m.fc(x), near[:, -2:].long())
        h_far = m.spatial(m.fc(x), far[:, -2:].long())
    assert not torch.allclose(h_near[0], h_far[0])  # patch 0 sees patch 1 only when adjacent
    assert torch.allclose(h_near[2], h_far[2])  # isolated patch unchanged by the move


def make_fake_data(tmp_path, n_train=30, n_test=8):
    rng = np.random.default_rng(0)
    rows, trows = [], []
    with h5py.File(tmp_path / "features_resnet50.h5", "w") as h:
        for i in range(n_train + n_test):
            sid = f"slide_{i}"
            n = int(rng.integers(20, 80))
            label = int(i % 2) if i < n_train else 0
            f = rng.normal(size=(n, D)).astype(np.float16)
            if label:
                f[:3, 0] += 4  # a few "tumour" patches
            g = h.create_group(sid)
            g.attrs["patch_size_level0"] = 512.0
            g["features"] = f
            g["coords"] = (np.stack([np.arange(n) % 10, np.arange(n) // 10], 1) * 512 + 1000).astype(np.int32)
            if i < n_train:
                rows.append({"slide_id": sid, "center": int(i % 3 == 0), "n_patches": n, "label": label})
            else:
                trows.append({"slide_id": sid, "center": 0, "n_patches": n})
    pd.DataFrame(rows).to_csv(tmp_path / "train.csv", index=False)
    pd.DataFrame(trows).to_csv(tmp_path / "test.csv", index=False)


def test_run_cv_end_to_end(tmp_path):
    from camil.runner import load_config, run_cv
    make_fake_data(tmp_path)
    cfg = load_config("config.yaml")
    cfg["data"]["root"] = str(tmp_path)
    cfg["cv"]["folds_file"] = str(tmp_path / "folds.csv")
    cfg["cv"]["k"] = 3
    cfg["train"]["epochs"] = 2
    cfg["record"]["attn_epochs"] = [1, 2]
    for run in ["abmil", "ours", "asmil", "transmil", "abmil_gstd", "abmil_ln", "asmil_norm"]:
        s = run_cv(cfg, "resnet50", run, tmp_path / "out", seeds=[0, 1], device=torch.device("cpu"))
        d = tmp_path / "out" / "resnet50" / run
        oof = pd.read_csv(d / "oof.csv")
        assert len(oof) == 60 and oof.groupby("seed").slide_id.nunique().eq(30).all()
        assert len(pd.read_csv(d / "test_pred.csv")) == 2 * 3 * 8
        assert json.load(open(d / "summary.json"))["n_seeds"] == 2
        assert 0 <= s["cv_auc_mean"] <= 1
        att = np.load(d / "attention_epochs.npz")
        assert any(k.startswith("s0/e2/") for k in att.files)


def test_global_input_stats():
    torch.manual_seed(0)
    m = OursMIL(D, hidden=16, spatial=False, in_norm="global")
    grid = torch.zeros(40, 2)
    bags = [torch.cat([3 + 0.1 * torch.randn(40, D), grid], 1) for _ in range(5)]
    m.set_input_stats(bags)
    allx = torch.cat([b[:, :-2] for b in bags])
    assert torch.allclose(m.mu, allx.mean(0), atol=1e-5)
    assert torch.allclose(m.sd, allx.std(0, unbiased=False), atol=1e-4)
    assert torch.isfinite(m(bags[0])["logit"])


@pytest.mark.parametrize("name", ["maxmil", "clam_sb", "dsmil", "transmil"])
def test_input_std_wrapper(name):
    torch.manual_seed(0)
    kw = {"hidden": 64} if name == "transmil" else {}
    m = build_model(name, D, input_std="global", **kw)
    assert m.needs_input_stats
    bags = [3 + 0.05 * torch.randn(30 + i, D) for i in range(4)]
    m.set_input_stats(bags)
    allx = torch.cat(bags)
    assert torch.allclose(m.mu, allx.mean(0), atol=1e-5)
    out = m(bags[0])
    assert out["attn"].shape == (30,)
    loss = m.loss(out, torch.tensor(1))
    loss.backward()
    assert torch.isfinite(loss)
    # the aggregator sees standardised features: the same bag at another scale gives the same output
    m.eval()
    m2 = build_model(name, D, input_std="slide", **kw).eval()
    m2.inner.load_state_dict(m.inner.state_dict())
    x = torch.randn(25, D)  # unit-scale bag, so the 1e-3 in the denominator is negligible
    with torch.no_grad():
        a, b = m2(x), m2(10 * x - 4)
    assert torch.allclose(a["logit"], b["logit"], atol=1e-2)
