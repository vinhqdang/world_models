import numpy as np
from isr.conformal import conformal_quantile, weighted_conformal_quantile, wilson, interval_score


def test_order_statistic_index():
    x = np.arange(1, 20)                      # n = 19, alpha = .1 -> ceil(20 * .9) = 18
    assert conformal_quantile(x, 0.1) == 18
    assert conformal_quantile(np.arange(1, 10), 0.1) == 9        # n = 9 -> ceil(10 * .9) = 9
    assert conformal_quantile(np.arange(1, 9), 0.1) == np.inf    # n = 8 -> index 9 > n
    assert conformal_quantile([], 0.1) == np.inf
    assert conformal_quantile(np.arange(1, 101), 0.05) == 96     # ceil(101 * .95) = 96


def test_split_conformal_coverage_exchangeable():
    rng = np.random.default_rng(0)
    hits = []
    for _ in range(4000):
        s = rng.exponential(size=60)
        t = rng.exponential()
        hits.append(t <= conformal_quantile(s, 0.1))
    cov = np.mean(hits)
    assert 0.89 <= cov <= 0.93        # exact finite-sample coverage = ceil(61*.9)/61 = 55/61 = 0.9016 (+- MC error)


def test_weighted_equals_unweighted_with_unit_weights():
    rng = np.random.default_rng(1)
    x = rng.normal(size=200)
    assert np.isclose(weighted_conformal_quantile(x, np.ones(200), 1.0, 0.1), conformal_quantile(x, 0.1))


def test_weighted_quantile_shifts_with_weights():
    x = np.array([1., 2., 3., 4., 5., 6., 7., 8., 9., 10.])
    w = np.ones(10); w[-3:] = 10.0                  # upweight large scores -> larger threshold than the unit-weight one
    assert weighted_conformal_quantile(x, w, 10.0, 0.5) >= weighted_conformal_quantile(x, np.ones(10), 1.0, 0.5)
    assert weighted_conformal_quantile(x, np.ones(10), 1.0, 0.01) == np.inf   # test mass exceeds alpha -> infinite


def test_wilson_known_values():
    lo, hi = wilson(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and abs(hi - 0.2775) < 1e-3
    lo, hi = wilson(10, 10)
    assert abs(lo - 0.7225) < 1e-3 and abs(hi - 1.0) < 1e-9
    lo, hi = wilson(870, 1000)
    assert lo < 0.87 < hi and hi - lo < 0.05


def test_interval_score():
    assert interval_score(0.5, 0.0, 1.0, 0.1) == 1.0
    assert np.isclose(interval_score(2.0, 0.0, 1.0, 0.1), 1.0 + 20 * 1.0)
    assert np.isclose(interval_score(-0.5, 0.0, 1.0, 0.1), 1.0 + 20 * 0.5)
