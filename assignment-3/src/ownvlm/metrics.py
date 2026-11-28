import math
import re
from collections import Counter, defaultdict

import numpy as np

IOU_THRESHOLD = 0.5
_CONTRACTION = re.compile(r"(n't|'(?:s|re|ve|ll|d|m))\b")


def find_summary(ious, parsed):
    ious = np.where(parsed, ious, 0.0)
    return {
        "acc": float((ious >= IOU_THRESHOLD).mean()),
        "mean_iou": float(ious.mean()),
        "parse_fail": float(1 - np.mean(parsed)),
        "n": int(len(ious)),
    }


def binomial_ci(hits, level=0.95):
    hits = np.asarray(hits, dtype=np.float64)
    p, n = hits.mean(), len(hits)
    z = _normal_quantile(0.5 + level / 2)
    half = z * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def _normal_quantile(q):
    from scipy.stats import norm
    return float(norm.ppf(q))


def cluster_bootstrap(values, groups, n_boot=2000, level=0.95, seed=0, weights=None):
    values = np.asarray(values, dtype=np.float64)
    weights = np.ones_like(values) if weights is None else np.asarray(weights, dtype=np.float64)
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    n_groups = inverse.max() + 1
    sums = np.bincount(inverse, weights=values, minlength=n_groups)
    totals = np.bincount(inverse, weights=weights, minlength=n_groups)
    rng = np.random.default_rng(seed)
    stats = np.empty(n_boot)
    for start in range(0, n_boot, 200):
        draw = rng.integers(0, n_groups, size=(min(200, n_boot - start), n_groups))
        stats[start:start + len(draw)] = sums[draw].sum(1) / totals[draw].sum(1)
    lo, hi = np.quantile(stats, [(1 - level) / 2, 0.5 + level / 2])
    return float(lo), float(hi)


def mcnemar_exact(hits_a, hits_b):
    hits_a, hits_b = np.asarray(hits_a, dtype=bool), np.asarray(hits_b, dtype=bool)
    only_a = int((hits_a & ~hits_b).sum())
    only_b = int((~hits_a & hits_b).sum())
    n = only_a + only_b
    if n == 0:
        return {"only_a": 0, "only_b": 0, "p": 1.0}
    tail = sum(math.comb(n, k) for k in range(min(only_a, only_b) + 1))
    return {"only_a": only_a, "only_b": only_b, "p": float(min(1.0, 2 * tail / 2 ** n))}


def tokenize(text):
    text = _CONTRACTION.sub(r" \1", text.lower())
    return re.findall(r"n't|'[a-z]+|[a-z0-9]+", text)


def _ngrams(tokens, n):
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def bleu_stats(hypothesis, references, max_n=4):
    stats = np.zeros(2 * max_n + 2)
    for n in range(1, max_n + 1):
        hyp = _ngrams(hypothesis, n)
        best = Counter()
        for ref in references:
            for gram, count in _ngrams(ref, n).items():
                best[gram] = max(best[gram], count)
        stats[n - 1] = sum(min(count, best[gram]) for gram, count in hyp.items())
        stats[max_n + n - 1] = max(len(hypothesis) - n + 1, 0)
    stats[-2] = len(hypothesis)
    stats[-1] = min((abs(len(ref) - len(hypothesis)), len(ref)) for ref in references)[1]
    return stats


def bleu_from_stats(stats, max_n=4):
    matches, totals = stats[:max_n], stats[max_n:2 * max_n]
    hyp_len, ref_len = stats[-2], stats[-1]
    if hyp_len == 0:
        return 0.0
    log_precision = np.log((matches + 1e-15) / (totals + 1e-9)).mean()
    brevity = min(0.0, 1 - ref_len / hyp_len)
    return float(np.exp(log_precision + brevity))


def bleu4(hypotheses, references):
    stats = np.stack([bleu_stats(h, r) for h, r in zip(hypotheses, references)])
    return bleu_from_stats(stats.sum(0)), stats


def bleu_bootstrap(stats, n_boot=2000, level=0.95, seed=0):
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(stats), size=(n_boot, len(stats)))
    scores = [bleu_from_stats(stats[d].sum(0)) for d in draws]
    lo, hi = np.quantile(scores, [(1 - level) / 2, 0.5 + level / 2])
    return float(lo), float(hi)


def _cider_counts(tokens, max_n=4):
    counts = Counter()
    for n in range(1, max_n + 1):
        counts.update(_ngrams(tokens, n))
    return counts


def cider_d(hypotheses, references, max_n=4, sigma=6.0):
    ref_counts = [[_cider_counts(ref, max_n) for ref in refs] for refs in references]
    doc_freq = defaultdict(int)
    for refs in ref_counts:
        for gram in set(g for ref in refs for g in ref):
            doc_freq[gram] += 1
    log_docs = math.log(len(references))

    def vector(counts):
        vec = [dict() for _ in range(max_n)]
        norm = np.zeros(max_n)
        length = 0
        for gram, tf in counts.items():
            n = len(gram) - 1
            weight = tf * (log_docs - math.log(max(1.0, doc_freq.get(gram, 0))))
            vec[n][gram] = weight
            norm[n] += weight ** 2
            if n == 0:
                length += tf
        return vec, np.sqrt(norm), length

    scores = np.zeros(len(hypotheses))
    for i, (hyp, refs) in enumerate(zip(hypotheses, ref_counts)):
        hyp_vec, hyp_norm, hyp_len = vector(_cider_counts(hyp, max_n))
        total = np.zeros(max_n)
        for ref in refs:
            ref_vec, ref_norm, ref_len = vector(ref)
            sim = np.zeros(max_n)
            for n in range(max_n):
                for gram, weight in hyp_vec[n].items():
                    other = ref_vec[n].get(gram, 0.0)
                    sim[n] += min(weight, other) * other
                if hyp_norm[n] > 0 and ref_norm[n] > 0:
                    sim[n] /= hyp_norm[n] * ref_norm[n]
            total += sim * math.exp(-((hyp_len - ref_len) ** 2) / (2 * sigma ** 2))
        scores[i] = total.mean() / len(refs) * 10.0
    return float(scores.mean()), scores


def caption_scores(hypotheses, references):
    hyp_tokens = [tokenize(h) for h in hypotheses]
    ref_tokens = [[tokenize(r) for r in refs] for refs in references]
    bleu, stats = bleu4(hyp_tokens, ref_tokens)
    cider, per_image = cider_d(hyp_tokens, ref_tokens)
    return {"bleu4": bleu, "cider": cider, "mean_len": float(np.mean([len(h) for h in hyp_tokens]))}, stats, per_image
