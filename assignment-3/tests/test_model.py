import math

import numpy as np
import pytest
import torch
import torch.nn as nn

from ownvlm.connectors import PoolMLP, Resampler, ShuffleLinear, ShuffleMLP, average_pool, pixel_shuffle
from ownvlm.data import epoch_batches, other_rows, render
from ownvlm.grpo import advantages, informative
from ownvlm.lora import LoRALinear, add_lora, lora_parameters, merge_lora, strip_lora


def grid_tokens(side=32, dim=3):
    rows, cols = torch.meshgrid(torch.arange(side), torch.arange(side), indexing="ij")
    return torch.stack([rows, cols, rows * side + cols], dim=-1).reshape(1, side * side, dim).float()


@pytest.mark.parametrize("k,tokens,width", [(2, 256, 3072), (4, 64, 12288), (8, 16, 49152)])
def test_exercise1_pixel_shuffle_shapes_and_parameters(k, tokens, width):
    x = torch.zeros(2, 1024, 768)
    assert pixel_shuffle(x, k).shape == (2, tokens, width)
    connector = ShuffleLinear(768, 960, k)
    assert connector(x).shape == (2, tokens, 960) and connector.num_tokens == tokens
    assert sum(p.numel() for p in connector.parameters()) == width * 960


@pytest.mark.parametrize("k", [3, 5, 6])
def test_exercise1_factor_must_divide_the_grid(k):
    with pytest.raises(AssertionError):
        pixel_shuffle(torch.zeros(1, 1024, 8), k)


def test_exercise1_kv_cache_size():
    per_token = 2 * 32 * 5 * 64 * 2
    assert per_token == 40960
    assert 256 * per_token == 10485760 and 64 * per_token == 2621440


def test_pixel_shuffle_keeps_each_block_together_and_in_raster_order():
    x = grid_tokens()
    out = pixel_shuffle(x, 4).reshape(1, 8, 8, 16, 3)
    block = out[0, 2, 5]
    assert block[:, 0].tolist() == [8.0] * 4 + [9.0] * 4 + [10.0] * 4 + [11.0] * 4
    assert block[:, 1].tolist() == [20.0, 21.0, 22.0, 23.0] * 4
    assert torch.allclose(average_pool(x, 4).reshape(8, 8, 3)[2, 5], block.mean(0))


def test_connector_output_shapes():
    x = torch.randn(2, 1024, 768)
    assert ShuffleMLP(768, 960, 2)(x).shape == (2, 256, 960)
    assert PoolMLP(768, 960, 4)(x).shape == (2, 64, 960)
    assert Resampler(768, 960, queries=64, depth=1)(x).shape == (2, 64, 960)


def attention_layer():
    layer = nn.Module()
    layer.q_proj, layer.o_proj = nn.Linear(960, 960, bias=False), nn.Linear(960, 960, bias=False)
    layer.k_proj, layer.v_proj = nn.Linear(960, 320, bias=False), nn.Linear(960, 320, bias=False)
    return layer


def test_exercise3_lora_parameter_count():
    model = nn.ModuleList([attention_layer() for _ in range(32)])
    base = sum(p.numel() for p in model.parameters())
    add_lora(model, ["q_proj", "k_proj", "v_proj", "o_proj"], r=8, alpha=16)
    lora = sum(p.numel() for p in lora_parameters(model))
    assert lora == 32 * 51200 == 1638400
    assert base == 32 * 2457600
    assert lora / base == pytest.approx(0.0208, abs=1e-4)


def test_lora_is_identity_at_start_and_merges_exactly():
    torch.manual_seed(0)
    base = nn.Linear(16, 8, bias=False)
    reference = base.weight.detach().clone()
    layer = LoRALinear(base, r=4, alpha=8)
    x = torch.randn(5, 16)
    assert torch.equal(layer(x), x @ reference.T)
    nn.init.normal_(layer.lora_b)
    expected = layer(x)
    merged = layer.merge()
    assert isinstance(merged, nn.Linear) and torch.allclose(merged(x), expected, atol=1e-5)
    assert not torch.allclose(merged.weight, reference)


def test_merge_lora_restores_plain_linear_modules():
    model = nn.ModuleList([attention_layer()])
    add_lora(model, ["q_proj"], r=2, alpha=4)
    assert isinstance(model[0].q_proj, LoRALinear) and not model[0].q_proj.base.weight.requires_grad
    merge_lora(model)
    assert isinstance(model[0].q_proj, nn.Linear) and not lora_parameters(model)


def test_exercise6_advantages_and_empty_groups():
    rewards = [0.82, 0.10, 0.55, 0.00]
    assert advantages(rewards, "dr_grpo") == pytest.approx([0.4525, -0.2675, 0.1825, -0.3675])
    assert advantages(rewards, "grpo") == pytest.approx([1.3572, -0.8023, 0.5474, -1.1022], abs=1e-3)
    assert informative([rewards, [0.4, 0.4, 0.4, 0.4], [0, 0, 0, 0]]).tolist() == [True, False, False]
    empty = lambda p, g: p ** g + (1 - p) ** g
    assert empty(0.9, 4) == pytest.approx(0.6562) and empty(0.9, 8) == pytest.approx(0.4305, abs=1e-4)


def test_epoch_batches_resume_gives_the_same_order():
    full = epoch_batches(103, 8, seed=0, start_step=0, total_steps=30)
    assert len(full) == 30 and all(len(b) == 8 for b in full)
    assert epoch_batches(103, 8, seed=0, start_step=17, total_steps=30) == full[17:]
    assert sorted(i for b in full[:12] for i in b) == sorted(set(i for b in full[:12] for i in b))
    assert full[:12] != full[12:24]


def test_other_rows_never_returns_the_same_image():
    examples = [{"row": r} for r in [3, 3, 3, 7, 7, 9, 12, 12]]
    assert all(o != e["row"] for o, e in zip(other_rows(examples), examples))


def test_render_tasks_and_label_preserving_flip():
    prompts = {"caption": "Caption.", "find": "Find the object: {phrase}", "describe": "Describe the object in the box {box}."}
    example = {"task": "find", "phrase": "left zebra", "cells": [100, 200, 400, 900]}
    assert render(example, prompts, "digits") == ("Find the object: left zebra", "[100, 200, 400, 900]")
    assert render(example, prompts, "digits", flip=True) == ("Find the object: right zebra", "[599, 200, 899, 900]")
    assert render(example, prompts, "digits", flip=True, swap_text=False)[0] == "Find the object: left zebra"
    assert render(dict(example, task="describe"), prompts, "loc") == (
        "Describe the object in the box <loc100><loc200><loc400><loc900>.", "left zebra")
    assert render({"task": "caption", "answer": "A dog."}, prompts, "digits") == ("Caption.", "A dog.")


def test_image_position_lora_leaves_text_positions_untouched():
    torch.manual_seed(0)
    context = {"image_mask": None}
    base = nn.Linear(16, 8, bias=False)
    plain = LoRALinear(nn.Linear(16, 8, bias=False), r=4, alpha=8)
    plain.base.weight.data.copy_(base.weight)
    gated = LoRALinear(base, r=4, alpha=8, context=context)
    nn.init.normal_(gated.lora_b)
    plain.lora_a.data.copy_(gated.lora_a)
    plain.lora_b.data.copy_(gated.lora_b)
    x = torch.randn(2, 5, 16)
    assert torch.equal(gated(x), base(x))
    context["image_mask"] = torch.tensor([[0, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    out = gated(x)
    mask = context["image_mask"]
    assert torch.allclose(out[mask], plain(x)[mask], atol=1e-6) and torch.equal(out[~mask], base(x)[~mask])
    assert torch.equal(gated(x[:, :1]), base(x[:, :1]))
    assert torch.allclose(gated(x.repeat_interleave(3, 0)), out.repeat_interleave(3, 0), atol=1e-6)


def test_plain_lora_on_top_of_image_position_lora_merges_into_the_base_weight():
    torch.manual_seed(0)
    context = {"image_mask": torch.tensor([[1, 1, 0, 0]], dtype=torch.bool)}
    model = nn.ModuleList([attention_layer()])
    add_lora(model, ["q_proj"], r=2, alpha=4, context=context)
    nn.init.normal_(model[0].q_proj.lora_b)
    add_lora(model, ["q_proj"], r=2, alpha=4)
    outer = model[0].q_proj
    assert isinstance(outer.base, LoRALinear) and len(lora_parameters(model)) == 2
    nn.init.normal_(outer.lora_b)
    x = torch.randn(1, 4, 960)
    expected = outer(x)
    merge_lora(model)
    assert model[0].q_proj.context is context and isinstance(model[0].q_proj.base, nn.Linear)
    assert torch.allclose(model[0].q_proj(x), expected, atol=1e-4)


def test_strip_lora_returns_the_original_layers():
    model = nn.ModuleList([attention_layer()])
    original = model[0].q_proj
    add_lora(model, ["q_proj"], r=2, alpha=4, context={"image_mask": None})
    add_lora(model, ["q_proj"], r=2, alpha=4)
    strip_lora(model)
    assert model[0].q_proj is original
