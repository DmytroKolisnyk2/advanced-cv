import math

import numpy as np
import pytest

from ownvlm.metrics import (binomial_ci, bleu4, bleu_from_stats, caption_scores, cider_d, cluster_bootstrap,
                            mcnemar_exact, tokenize)


def exercise5_hits():
    a = np.array([1] * 150 + [1] * 12 + [0] * 5 + [0] * 33, dtype=bool)
    b = np.array([1] * 150 + [0] * 12 + [1] * 5 + [0] * 33, dtype=bool)
    return a, b


def test_exercise5_accuracy_and_binomial_interval():
    a, b = exercise5_hits()
    assert a.mean() == pytest.approx(0.81) and b.mean() == pytest.approx(0.775)
    lo, hi = binomial_ci(a)
    assert hi - 0.81 == pytest.approx(1.96 * math.sqrt(0.81 * 0.19 / 200), abs=1e-4)
    assert lo == pytest.approx(0.81 - (hi - 0.81))


def test_exercise5_mcnemar():
    a, b = exercise5_hits()
    result = mcnemar_exact(a, b)
    assert (result["only_a"], result["only_b"]) == (12, 5)
    assert result["p"] == pytest.approx(2 * sum(math.comb(17, k) for k in range(6)) / 2 ** 17)
    assert result["p"] == pytest.approx(0.1435, abs=1e-4)
    assert mcnemar_exact(a, a)["p"] == 1.0
    assert mcnemar_exact(b, a)["p"] == pytest.approx(result["p"])


def test_cluster_bootstrap_is_wider_when_phrases_of_an_image_agree():
    rng = np.random.default_rng(0)
    image_level = rng.random(40) < 0.8
    hits = np.repeat(image_level, 5)
    groups = np.repeat(np.arange(40), 5)
    lo, hi = cluster_bootstrap(hits, groups, seed=1)
    naive_lo, naive_hi = binomial_ci(hits)
    assert (hi - lo) > 1.8 * (naive_hi - naive_lo)
    independent = np.arange(len(hits))
    lo2, hi2 = cluster_bootstrap(hits, independent, seed=1)
    assert (hi2 - lo2) == pytest.approx(naive_hi - naive_lo, rel=0.15)


def test_tokenize():
    assert tokenize("A man's dog, isn't it?") == ["a", "man", "'s", "dog", "is", "n't", "it"]
    assert tokenize("Two  dogs run.") == ["two", "dogs", "run"]


def test_bleu_perfect_and_brevity():
    refs = [[tokenize("a man rides a brown horse on the beach")], [tokenize("two dogs play in the snow near a tree")]]
    score, stats = bleu4([r[0] for r in refs], refs)
    assert score == pytest.approx(1.0)
    short, _ = bleu4([r[0][:6] for r in refs], refs)
    precision_only = bleu_from_stats(np.array([12, 10, 8, 6, 12, 10, 8, 6, 12, 12.0]))
    assert precision_only == pytest.approx(1.0)
    assert short == pytest.approx(math.exp(1 - 18 / 12))
    assert bleu4([tokenize("completely unrelated words here now"), tokenize("nothing matches at all today")], refs)[0] < 1e-6


def test_bleu_uses_clipped_counts_and_closest_reference():
    hyp = [tokenize("the the the the the the the")]
    refs = [[tokenize("the cat is on the mat"), tokenize("there is a cat on the mat")]]
    stats = bleu4(hyp, refs)[1][0]
    assert stats[0] == 2 and stats[4] == 7
    assert stats[-1] == 7


def test_cider_prefers_the_matching_caption():
    refs = [[tokenize("a man rides a horse"), tokenize("a person riding a horse on a beach")],
            [tokenize("two dogs play in the snow"), tokenize("dogs running through snow")],
            [tokenize("a plate of food on a table"), tokenize("food on a white plate")]]
    good = [tokenize("a man riding a horse"), tokenize("two dogs in the snow"), tokenize("a plate of food")]
    bad = [good[1], good[2], good[0]]
    assert cider_d(good, refs)[0] > 5 * max(cider_d(bad, refs)[0], 1e-3)
    assert cider_d([r[0] for r in refs], refs)[1].min() > 4


def test_against_pycocoevalcap():
    bleu_mod = pytest.importorskip("pycocoevalcap.bleu.bleu")
    cider_mod = pytest.importorskip("pycocoevalcap.cider.cider")
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(30)]
    refs = [[list(rng.choice(words, size=rng.integers(5, 12))) for _ in range(5)] for _ in range(50)]
    hyps = [r[int(rng.integers(5))][:int(rng.integers(3, 9))] + list(rng.choice(words, size=int(rng.integers(0, 4))))
            for r in refs]
    gts = {i: [" ".join(r) for r in rs] for i, rs in enumerate(refs)}
    res = {i: [" ".join(h)] for i, h in enumerate(hyps)}
    assert bleu4(hyps, refs)[0] == pytest.approx(bleu_mod.Bleu(4).compute_score(gts, res, verbose=0)[0][3], abs=1e-6)
    assert cider_d(hyps, refs)[0] == pytest.approx(cider_mod.Cider().compute_score(gts, res)[0], abs=1e-6)


def test_caption_scores_shapes():
    summary, stats, per_image = caption_scores(["A dog runs.", "A cat sits."], [["a dog runs fast"], ["the cat sits down"]])
    assert set(summary) == {"bleu4", "cider", "mean_len"} and stats.shape == (2, 10) and per_image.shape == (2,)
