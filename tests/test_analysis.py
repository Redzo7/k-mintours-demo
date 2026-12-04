import numpy as np
import pandas as pd
import pytest

from drone_cover.analysis import (
    PairedCounts,
    bootstrap_ci,
    compare_paired,
    linear_fit,
    load_results,
    loglog_fit,
    rule_of_three,
)

# --- load_results -----------------------------------------------------------


def test_load_results_keeps_ok_rows_and_makes_real_bools(tmp_path):
    path = tmp_path / "r.csv"
    pd.DataFrame(
        {
            "status": ["ok", "ok", "error"],
            "m_ff": [3, 4, ""],
            "ok_ff": ["True", "False", ""],
            "ok_fg": ["True", "", ""],
            "ok_ref": ["True", "True", ""],
            "ref_equals_ff": ["False", "True", ""],
        }
    ).to_csv(path, index=False)
    df = load_results(path)
    assert len(df) == 2
    assert df["ok_ff"].tolist() == [True, False]
    assert df["ok_fg"].tolist() == [True, False]  # empty check -> False
    assert df["ok_ff"].dtype == bool
    assert df["ref_equals_ff"].tolist() == [False, True]


def test_load_results_rejects_non_boolean_text(tmp_path):
    path = tmp_path / "r.csv"
    pd.DataFrame({"status": ["ok"], "ok_ff": ["maybe"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not a boolean"):
        load_results(path)


# --- bootstrap_ci -----------------------------------------------------------


def test_bootstrap_ci_contains_the_true_mean():
    rng = np.random.default_rng(1)
    est = bootstrap_ci(rng.normal(5.0, 1.0, size=400), seed=2)
    assert est.low < 5.0 < est.high
    assert est.low < est.value < est.high
    assert est.high - est.low < 0.5  # about 4 * 1 / sqrt(400) = 0.2 wide


def test_bootstrap_ci_of_constant_values_is_a_point():
    est = bootstrap_ci([7.0] * 30)
    assert est.value == pytest.approx(7.0)
    assert est.low == pytest.approx(7.0) and est.high == pytest.approx(7.0)


def test_bootstrap_ci_is_deterministic_and_drops_nan():
    a = bootstrap_ci([1.0, 2.0, np.nan, 4.0], seed=3)
    b = bootstrap_ci([1.0, 2.0, 4.0], seed=3)
    assert a == b


def test_bootstrap_ci_accepts_another_statistic():
    est = bootstrap_ci([1.0, 2.0, 3.0, 100.0], stat=np.median)
    assert est.value == pytest.approx(2.5)


@pytest.mark.parametrize("values,level", [([], 0.95), ([1.0], 0.0), ([1.0], 1.0)])
def test_bootstrap_ci_rejects_bad_input(values, level):
    with pytest.raises(ValueError):
        bootstrap_ci(values, level=level)


def test_rule_of_three():
    assert rule_of_three(6000) == pytest.approx(0.0005)
    with pytest.raises(ValueError):
        rule_of_three(0)


# --- loglog_fit -------------------------------------------------------------


def test_loglog_fit_recovers_a_quadratic():
    rng = np.random.default_rng(4)
    x = np.repeat(np.geomspace(4, 256, 7), 30)
    y = 3.0 * x**2 * np.exp(rng.normal(0, 0.05, size=x.size))
    fit = loglog_fit(x, y, seed=5)
    assert fit.low < 2.0 < fit.high
    assert fit.slope == pytest.approx(2.0, abs=0.02)
    assert np.exp(fit.intercept) == pytest.approx(3.0, rel=0.1)
    assert fit.n == x.size


def test_loglog_fit_exact_power_law_has_a_tight_ci():
    x = np.geomspace(1, 1000, 20)
    fit = loglog_fit(x, 5.0 * x)
    assert fit.slope == pytest.approx(1.0)
    assert fit.high - fit.low < 1e-9


def test_loglog_fit_drops_non_positive_points():
    x = np.array([0.0, -1.0, 1.0, 2.0, 4.0, 8.0])
    y = np.array([1.0, 1.0, 1.0, 4.0, 16.0, 64.0])
    fit = loglog_fit(x, y)
    assert fit.n == 4
    assert fit.slope == pytest.approx(2.0)


def test_loglog_fit_excludes_degenerate_bootstrap_resamples():
    # Resamples drawing only the x=1 points have no spread and must be dropped.
    fit = loglog_fit([1.0, 1.0, 2.0], [1.0, 1.0, 4.0], n_boot=2000, seed=0)
    assert fit.slope == pytest.approx(2.0)
    assert np.isfinite(fit.low) and np.isfinite(fit.high)
    assert fit.low <= fit.high


@pytest.mark.parametrize(
    "x,y", [([1.0, 2.0], [1.0, 2.0]), ([3.0, 3.0, 3.0], [1.0, 2.0, 3.0])]
)
def test_loglog_fit_rejects_degenerate_input(x, y):
    with pytest.raises(ValueError):
        loglog_fit(x, y)


# --- linear_fit -------------------------------------------------------------


def test_linear_fit_point_estimate_is_within_five_standard_errors():
    noise, slope_true = 0.05, 0.004
    rng = np.random.default_rng(11)
    x = np.repeat(np.linspace(10, 2000, 12), 10)
    y = slope_true * x + 0.3 + rng.normal(0, noise, x.size)
    fit = linear_fit(x, y, n_boot=500, seed=7)
    se = noise / np.sqrt(((x - x.mean()) ** 2).sum())  # sd of the OLS slope
    assert abs(fit.slope.value - slope_true) < 5 * se
    assert fit.r2 > 0.99
    assert fit.n == x.size


def test_linear_fit_slope_ci_coverage_over_many_noise_seeds():
    # 200 noise seeds, 12 x values x 3 reps = 36 points per fit, n_boot=200.
    # A 95% percentile bootstrap CI should cover the truth roughly 90-95% of
    # the time; 88-99% leaves room for the bootstrap's small-sample undercover.
    slope_true = 0.004
    x = np.repeat(np.linspace(10, 2000, 12), 3)
    covered = 0
    for seed in range(200):
        rng = np.random.default_rng(1000 + seed)
        y = slope_true * x + 0.3 + rng.normal(0, 0.05, x.size)
        fit = linear_fit(x, y, n_boot=200, seed=seed)
        covered += fit.slope.low <= slope_true <= fit.slope.high
    assert 0.88 <= covered / 200 <= 0.99, covered / 200


def test_linear_fit_exact_line_has_tight_cis():
    x = np.linspace(1, 100, 20)
    fit = linear_fit(x, 2.0 * x + 1.0)
    assert fit.slope.value == pytest.approx(2.0)
    assert fit.intercept.value == pytest.approx(1.0)
    assert fit.slope.high - fit.slope.low < 1e-9
    assert fit.intercept.high - fit.intercept.low < 1e-8


def test_linear_fit_constant_y_has_nan_r2():
    fit = linear_fit([1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0])
    assert np.isnan(fit.r2)
    assert fit.slope.value == pytest.approx(0.0)


@pytest.mark.parametrize(
    "x,y", [([1.0, 2.0], [1.0, 2.0]), ([3.0, 3.0, 3.0], [1.0, 2.0, 3.0])]
)
def test_linear_fit_rejects_degenerate_input(x, y):
    with pytest.raises(ValueError):
        linear_fit(x, y)


def test_linear_fit_drops_non_finite_points():
    x = [1.0, 2.0, np.nan, 3.0, 4.0, 5.0]
    y = [2.0, 4.0, 6.0, 6.0, np.inf, 10.0]
    fit = linear_fit(x, y)
    assert fit.n == 4
    assert fit.slope.value == pytest.approx(2.0)


# --- compare_paired ---------------------------------------------------------


def test_compare_paired_counts_with_nan_pairs_dropped():
    res = compare_paired([5, 6, np.nan, 7, 4], [5, 5, 3, 8, 4])
    assert res == PairedCounts(n_pairs=4, lower=1, tied=2, higher=1)


def test_compare_paired_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        compare_paired([1.0, 2.0], [1.0])


def test_compare_paired_large_unequal_values_are_not_ties():
    # np.isclose's default rtol=1e-5 would call 100000 and 100001 equal.
    res = compare_paired([100000.0], [100001.0])
    assert res == PairedCounts(n_pairs=1, lower=1, tied=0, higher=0)
