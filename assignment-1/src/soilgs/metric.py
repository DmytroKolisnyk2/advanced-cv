import numpy as np

SIEVES = np.array([0.002, 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20.0, 63.0, 200.0])
COLS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
LOG_D = np.log10(SIEVES)
DLOG = np.diff(LOG_D)
UNIFORM_BASELINE = np.round(np.arange(1, 12) * 100 / 11, 2)


def emd(true, pred):
    true = np.asarray(true, float)
    pred = np.asarray(pred, float)
    diff = np.abs(true[..., :-1] - pred[..., :-1])
    return (diff * DLOG).sum(-1)


def mean_emd(true, pred):
    return float(emd(true, pred).mean())


def shift_emd(decades):
    return 100.0 * abs(decades)


def d_value(curve, q):
    curves = np.atleast_2d(np.asarray(curve, float))
    result = np.empty(len(curves))
    for n, c in enumerate(curves):
        c = np.maximum.accumulate(c)
        if q <= c[0]:
            result[n] = LOG_D[0]
            continue
        i = min(int(np.searchsorted(c, q)), len(c) - 1)
        lo, hi = c[i - 1], c[i]
        t = 0.0 if hi == lo else (q - lo) / (hi - lo)
        result[n] = LOG_D[i - 1] + t * (LOG_D[i] - LOG_D[i - 1])
    return result


def d_errors(true, pred, qs=(10, 30, 50, 60)):
    errors = {}
    for q in qs:
        errors[f"D{q}"] = float(np.abs(d_value(true, q) - d_value(pred, q)).mean())
    return errors


def pav(y):
    blocks = []
    for value in np.asarray(y, float):
        blocks.append([value, 1.0])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            mean2, size2 = blocks.pop()
            mean1, size1 = blocks.pop()
            size = size1 + size2
            blocks.append([(mean1 * size1 + mean2 * size2) / size, size])
    return np.concatenate([np.full(int(size), mean) for mean, size in blocks])


def make_valid(pred, method="isotonic"):
    pred = np.clip(np.asarray(pred, float), 0, 100)
    pred = np.atleast_2d(pred).copy()
    for n in range(len(pred)):
        if method == "isotonic":
            pred[n] = pav(pred[n])
        else:
            pred[n] = np.maximum.accumulate(pred[n])
    pred[:, -1] = 100.0
    return np.clip(pred, 0, 100)


def is_valid(pred):
    pred = np.atleast_2d(pred)
    in_range = (pred >= 0).all() and (pred <= 100).all()
    monotone = (np.diff(pred, axis=1) >= -1e-9).all()
    ends_at_100 = np.allclose(pred[:, -1], 100)
    return bool(in_range and monotone and ends_at_100)
