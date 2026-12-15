"""Unit tests for src/bavlm/eval/metrics.py against hand-computed values."""
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from bavlm.eval.metrics import (
    accuracy, accuracy_by_domain, mcnemar, mcnemar_from_predictions,
    bootstrap_ci, brier_score, ece, auroc,
)


def test_accuracy_from_flags():
    assert accuracy([True, False, True, True]) == 0.75


def test_accuracy_from_two_sequences():
    gold = ["A", "B", "C", "D"]
    pred = ["A", "X", "C", "D"]
    assert accuracy(gold, pred) == 0.75


def test_accuracy_from_records():
    recs = [{"gold": "A", "pred": "A"}, {"gold": "B", "pred": "C"}]
    assert accuracy(records=recs) == 0.5


def test_accuracy_empty():
    assert accuracy([]) == 0.0


def test_accuracy_by_domain():
    recs = [
        {"domain": "count", "gold": "A", "pred": "A"},
        {"domain": "count", "gold": "B", "pred": "C"},
        {"domain": "action", "gold": "A", "pred": "A"},
    ]
    out = accuracy_by_domain(recs)
    assert out["count"] == 0.5
    assert out["action"] == 1.0


def test_mcnemar_counts():
    # b=2 (a wrong, b right), c=8 (a right, b wrong); chi2 = (6)^2/10 = 3.6
    r = mcnemar(2, 8)
    assert r.b == 2 and r.c == 8
    assert abs(r.statistic - 3.6) < 1e-9
    # p-value ~0.0578
    assert 0.05 < r.pvalue < 0.06


def test_mcnemar_table():
    table = [[5, 2], [8, 5]]
    r = mcnemar(table)
    assert r.statistic == mcnemar(2, 8).statistic


def test_mcnemar_sequences():
    # a correct flags, b correct flags
    a = [True, True, False, False, True]
    b = [True, False, True, False, True]
    # discordants: b (a wrong,b right): idx2 ->1; c (a right,b wrong): idx1 ->1
    r = mcnemar(a, b)
    assert r.b == 1 and r.c == 1
    assert r.statistic == 0.0


def test_mcnemar_exact():
    r = mcnemar(0, 10, exact=True)
    assert r.pvalue < 0.02


def test_mcnemar_from_predictions():
    gold = ["A", "A", "B", "B"]
    pa = ["A", "B", "B", "B"]   # correct: T,F,T,T
    pb = ["A", "A", "A", "B"]   # correct: T,T,F,T
    r = mcnemar_from_predictions(pa, pb, gold)
    # discordants: a wrong b right: idx1 (a F, b T) ->1; a right b wrong: idx2 (a T, b F)->1
    assert r.b == 1 and r.c == 1


def test_mcnemar_zero_discordants():
    r = mcnemar(0, 0)
    assert r.statistic == 0.0
    assert r.pvalue == 1.0


def test_bootstrap_ci_mean():
    data = [1.0, 2.0, 3.0, 4.0, 5.0]
    lo, hi = bootstrap_ci(data, n_resamples=1000, seed=42)
    assert lo < 3.0 < hi


def test_bootstrap_ci_custom_stat():
    data = [1.0, 2.0, 3.0]
    lo, hi = bootstrap_ci(data, statistic=lambda d: float(max(d)), n_resamples=500, seed=1)
    assert hi >= 3.0


def test_brier_score():
    # perfect: 0; all 0.5 with half positives: 0.25
    yt = [0, 0, 1, 1]
    yp = [0.5, 0.5, 0.5, 0.5]
    assert abs(brier_score(yt, yp) - 0.25) < 1e-9
    assert brier_score([0, 1], [0.0, 1.0]) == 0.0


def test_ece_perfect():
    yt = [0, 0, 1, 1]
    yp = [0.0, 0.0, 1.0, 1.0]
    assert ece(yt, yp, n_bins=2) == 0.0


def test_ece_uniform_bins():
    yt = [0, 0, 1, 1]
    yp = [0.1, 0.2, 0.8, 0.9]
    val = ece(yt, yp, n_bins=5)
    assert 0.0 <= val <= 1.0


def test_ece_quantile_strategy():
    yt = [0, 0, 1, 1, 0, 1]
    yp = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    val = ece(yt, yp, n_bins=3, strategy="quantile")
    assert 0.0 <= val <= 1.0


def test_auroc():
    yt = [0, 0, 1, 1]
    ys = [0.1, 0.4, 0.6, 0.9]
    assert abs(auroc(yt, ys) - 1.0) < 1e-9


def test_auroc_ties():
    yt = [0, 1]
    ys = [0.5, 0.5]
    assert auroc(yt, ys) == 0.5


if __name__ == "__main__":
    import inspect
    fns = [v for k, v in globals().items() if k.startswith("test_")]
    for fn in fns:
        fn()
    print(f"{len(fns)} passed")