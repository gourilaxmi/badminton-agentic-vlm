"""Evaluation metrics for the Review 3 comparison.

Accuracy, McNemar's test, bootstrap confidence intervals, Brier score and
expected calibration error (ECE). Every reported number is paired with one of
these so the January tables are reproducible rather than eyeballed.

Functions take plain sequences (lists, tuples, numpy arrays) so they can be
unit-tested against hand-computed values without a model or a GPU.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

try:
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover - scipy is a project dependency
    _scipy_stats = None


# ---------------------------------------------------------------- accuracy

def _to_list(x):
    if x is None:
        return []
    try:
        return list(x)
    except TypeError:
        return [x]


def accuracy(y_true=None, y_pred=None, *, records=None, key_pred="pred",
             key_gold="gold") -> float:
    """Mean correctness.

    Forms accepted:
      accuracy([True, False, ...])                 # already correctness flags
      accuracy(golds, preds)                      # two aligned sequences
      accuracy(records=records)                    # list of dicts with pred/gold
    """
    if records is not None:
        vals = [r[key_pred] == r[key_gold] for r in records]
        return float(sum(vals) / len(vals)) if vals else 0.0
    if y_pred is None:
        vals = _to_list(y_true)
        if not vals:
            return 0.0
        # treat truthy as correct
        return float(sum(1 for v in vals if bool(v)) / len(vals))
    a = _to_list(y_true)
    b = _to_list(y_pred)
    if len(a) != len(b):
        raise ValueError("accuracy: y_true and y_pred must have the same length")
    if not a:
        return 0.0
    correct = [x == y for x, y in zip(a, b)]
    return float(sum(correct) / len(correct))


def accuracy_by_domain(records, *, key_domain="domain", key_pred="pred",
                       key_gold="gold") -> dict:
    """Per-domain accuracy from a list of record dicts."""
    groups: dict = {}
    for r in records:
        d = r.get(key_domain, "unknown")
        groups.setdefault(d, []).append(r[key_pred] == r[key_gold])
    out = {}
    for d, vals in sorted(groups.items()):
        out[d] = float(sum(vals) / len(vals)) if vals else 0.0
    return out


# ---------------------------------------------------------------- mcnemar

class McNemarResult(dict):
    """Dict-like result of :func:`mcnemar` with attribute access."""

    def __init__(self, statistic, pvalue, b, c):
        super().__init__(statistic=statistic, pvalue=pvalue, b=b, c=c)
        self.statistic = statistic
        self.pvalue = pvalue
        self.b = b
        self.c = c

    # allow both 'pvalue' and 'p_value' spellings
    @property
    def p_value(self):
        return self.pvalue


def _discordants(x, y):
    """Return (b, c): b = x wrong & y right, c = x right & y wrong."""
    xa = _to_list(x)
    ya = _to_list(y)
    if len(xa) != len(ya):
        raise ValueError("mcnemar: inputs must have the same length")
    b = sum(1 for a, bb in zip(xa, ya) if (not a) and bb)
    c = sum(1 for a, bb in zip(xa, ya) if a and (not bb))
    return b, c


def mcnemar(x, y=None, *, correction=False, exact=False):
    """McNemar's test for two paired classifiers.

    Accepted inputs:
      mcnemar(table)            # 2x2 confusion table [[a,b],[c,d]]
      mcnemar(b, c)             # discordant counts directly
      mcnemar(correct_a, correct_b)  # aligned correctness sequences
    """
    if y is None:
        table = x
        if (isinstance(table, (list, tuple)) and len(table) == 2
                and isinstance(table[0], (list, tuple))):
            b = int(table[0][1])
            c = int(table[1][0])
        else:
            # treat as a single sequence of pairs? fall back: x is b, y missing
            raise ValueError("mcnemar: provide a 2x2 table, two counts, or two sequences")
    elif isinstance(x, int) and isinstance(y, int):
        b, c = int(x), int(y)
    else:
        # could be correctness sequences or prediction sequences + gold?
        # If y is a sequence of golds, caller should use mcnemar_from_predictions.
        b, c = _discordants(x, y)

    n = b + c
    if n == 0:
        return McNemarResult(statistic=0.0, pvalue=1.0, b=b, c=c)

    if exact:
        # exact binomial test, two-sided, H0: p=0.5
        if _scipy_stats is not None:
            res = _scipy_stats.binomtest(min(b, c), n, 0.5, alternative="two-sided")
            pvalue = float(res.pvalue)
        else:
            # manual: sum probabilities <= observed
            from math import comb
            probs = [comb(n, k) / (2 ** n) for k in range(n + 1)]
            obs = min(b, c)
            cutoff = probs[obs]
            pvalue = float(sum(p for p in probs if p <= cutoff + 1e-15))
        statistic = float(min(b, c))
        return McNemarResult(statistic=statistic, pvalue=pvalue, b=b, c=c)

    # asymptotic chi-square
    if correction:
        stat = (abs(b - c) - 1) ** 2 / n
    else:
        stat = (b - c) ** 2 / n
    if _scipy_stats is not None:
        pvalue = float(_scipy_stats.chi2.sf(stat, df=1))
    else:
        # survival function of chi-square df=1 via erfc
        pvalue = float(math.erfc(math.sqrt(stat / 2.0)))
    return McNemarResult(statistic=float(stat), pvalue=pvalue, b=b, c=c)


def mcnemar_from_predictions(pred_a, pred_b, gold, *, correction=False, exact=False):
    """McNemar from two prediction sequences and a gold sequence."""
    ca = [p == g for p, g in zip(pred_a, gold)]
    cb = [p == g for p, g in zip(pred_b, gold)]
    b, c = _discordants(ca, cb)
    return mcnemar(b, c, correction=correction, exact=exact)


# ---------------------------------------------------------------- bootstrap CI

def bootstrap_ci(data, statistic=None, *, n_resamples=2000, confidence=0.95,
                 seed=0, method="percentile"):
    """Percentile bootstrap CI for a statistic of `data`.

    `statistic` is a callable taking a sequence and returning a scalar; defaults
    to the mean. Returns (low, high).
    """
    arr = np.asarray(data, dtype=float).ravel()
    if arr.size == 0:
        return (float("nan"), float("nan"))
    if statistic is None:
        statistic = lambda d: float(np.mean(d))  # noqa: E731
    rng = np.random.default_rng(seed)
    n = arr.size
    vals = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = rng.choice(arr, size=n, replace=True)
        vals[i] = float(statistic(sample))
    alpha = 1.0 - confidence
    if method == "percentile":
        low = float(np.quantile(vals, alpha / 2.0))
        high = float(np.quantile(vals, 1.0 - alpha / 2.0))
    elif method == "basic":
        t0 = float(statistic(arr))
        low = float(2 * t0 - np.quantile(vals, 1.0 - alpha / 2.0))
        high = float(2 * t0 - np.quantile(vals, alpha / 2.0))
    else:
        raise ValueError(f"unknown bootstrap method: {method}")
    return (low, high)


def bootstrap_mean_ci(data, *, n_resamples=2000, confidence=0.95, seed=0):
    return bootstrap_ci(data, statistic=None, n_resamples=n_resamples,
                        confidence=confidence, seed=seed)


# ---------------------------------------------------------------- brier

def brier_score(y_true, y_prob) -> float:
    """Mean squared error between predicted probabilities and binary outcomes."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError("brier_score: y_true and y_prob must have the same shape")
    if yt.size == 0:
        return 0.0
    return float(np.mean((yp - yt) ** 2))


# ---------------------------------------------------------------- ece

def ece(y_true, y_prob, *, n_bins=10, strategy="uniform") -> float:
    """Expected calibration error.

    strategy='uniform'  : equal-width bins over [0,1].
    strategy='quantile' : equal-mass bins (fixed equal-mass, per protocol P6).
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if yt.shape != yp.shape:
        raise ValueError("ece: y_true and y_prob must have the same shape")
    if yt.size == 0:
        return 0.0

    if strategy == "quantile":
        # equal-mass bins
        qs = np.quantile(yp, np.linspace(0.0, 1.0, n_bins + 1))
        # make edges unique
        edges = np.unique(qs)
        if edges.size < 2:
            edges = np.array([0.0, 1.0])
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)

    total = yt.size
    err = 0.0
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        if i == len(edges) - 2:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        if not mask.any():
            continue
        bin_acc = float(np.mean(yt[mask]))
        bin_conf = float(np.mean(yp[mask]))
        err += (mask.sum() / total) * abs(bin_acc - bin_conf)
    return float(err)


# ---------------------------------------------------------------- auroc (helper)

def auroc(y_true, y_score) -> float:
    """Area under the ROC curve (rank-based, handles ties)."""
    yt = np.asarray(y_true).ravel()
    ys = np.asarray(y_score, dtype=float).ravel()
    if yt.size == 0:
        return float("nan")
    pos = yt == 1
    neg = ~pos
    if pos.sum() == 0 or neg.sum() == 0:
        return float("nan")
    # Mann-Whitney U
    order = np.argsort(ys)
    ranks = np.empty(len(ys), dtype=float)
    # average ranks for ties
    i = 0
    sorted_scores = ys[order]
    while i < len(ys):
        j = i
        while j + 1 < len(ys) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0  # 1-based
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = float(ranks[pos].sum())
    n_pos = float(pos.sum())
    n_neg = float(neg.sum())
    u = sum_pos - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))
