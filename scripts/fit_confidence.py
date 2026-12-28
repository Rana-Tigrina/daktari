"""Fit the two weights behind "how sure is the search" (offline.SURE) and show how they hold up.

    python scripts/fit_confidence.py

Fitted on dev and synth_v1 only. synth_v2 and fresh are shown, never fitted.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from evaluate import _engine, _start, load

FIT, SHOW = ["dev", "synth_v1_audited"], ["synth_v2", "fresh"]


def signals(x: dict) -> tuple[float, float, bool, bool]:
    """The two leads, whether the first two codes are the same condition, and whether the first is right."""
    from daktari import offline
    hits = offline.rank(_engine["mms"], _engine["r"], x["text"], 3)
    same = len(hits) > 1 and hits[0][0].split(".")[0] == hits[1][0].split(".")[0]
    return (*offline.leads(hits), same, bool(hits) and hits[0][0] in x["gold"])


def fit(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Logistic regression by gradient descent, on standardised signals, with a light penalty."""
    mu, sd = x.mean(0), x.std(0) + 1e-9
    z, w = np.c_[np.ones(len(x)), (x - mu) / sd], np.zeros(x.shape[1] + 1)
    for _ in range(4000):
        w -= 0.5 * (z.T @ (1 / (1 + np.exp(-z @ w)) - y) + np.r_[0, w[1:]]) / len(y)
    return np.r_[w[0] - (w[1:] * mu / sd).sum(), w[1:] / sd]


if __name__ == "__main__":
    from daktari.offline import HIGH, MEDIUM
    with ProcessPoolExecutor(4, initializer=_start, initargs=(1,)) as ex:
        data = {n: np.array(list(ex.map(signals, load(n), chunksize=4)), float) for n in FIT + SHOW}
    a = np.vstack([data[n] for n in FIT])
    w = fit(a[:, :2], a[:, 3])
    print("SURE = (%.3f, %.3f, %.3f)" % tuple(w))
    for n, d in data.items():
        p = 1 / (1 + np.exp(-(w[0] + d[:, :2] @ w[1:])))
        high, same = p >= HIGH, d[:, 2] == 1
        for name, pick in (("high", high), ("type", ~high & same), ("medium", ~high & ~same & (p >= MEDIUM)),
                           ("low", ~same & (p < MEDIUM))):
            y = d[pick, 3]
            print(f"{n:17s} {name:7s} {int(y.sum()):3d} of {len(y):3d} right" + (f"  {y.mean():.0%}" if len(y) else ""))
