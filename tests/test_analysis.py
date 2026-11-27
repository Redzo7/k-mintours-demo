import numpy as np
import pandas as pd
import pytest

from drone_cover.analysis import (
    bootstrap_ci,
    load_results,
    loglog_fit,
    paired_wilcoxon,
    phase_regression,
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


# --- phase_regression -------------------------------------------------------


def test_phase_regression_recovers_a_known_linear_model():
    rng = np.random.default_rng(6)
    n_rows = 300
    df = pd.DataFrame(
        {
            "m_ff": rng.integers(5, 5000, n_rows),
            "n_actual": rng.integers(5, 2000, n_rows),
            "k_after_pruning": rng.integers(2, 200, n_rows),
        }
    )
    df["t"] = (
        0.004 * df["m_ff"]
        + 0.0001 * df["n_actual"]
        + 0.02 * df["k_after_pruning"] ** 2
        + 0.3
        + rng.normal(0, 0.01, n_rows)
    )
    fit = phase_regression(df, "t", n_boot=300, seed=7)
    truth = {"m": 0.004, "n": 0.0001, "k2": 0.02, "const": 0.3}
    for name, value in truth.items():
        est = fit.coef[name]
        assert est.low <= value <= est.high, (name, est)
    assert fit.r2 > 0.999
    assert fit.n == n_rows


def test_phase_regression_rejects_a_rank_deficient_design():
    rng = np.random.default_rng(9)
    n_rows = 50
    df = pd.DataFrame(
        {
            "m_ff": rng.integers(5, 5000, n_rows),
            "n_actual": rng.integers(5, 2000, n_rows),
            "k_after_pruning": [10] * n_rows,  # k^2 collinear with the constant
        }
    )
    df["t"] = 0.004 * df["m_ff"] + 0.0001 * df["n_actual"] + 1.0
    with pytest.raises(ValueError, match="rank-deficient"):
        phase_regression(df, "t", n_boot=50)


def test_phase_regression_needs_enough_rows():
    df = pd.DataFrame(
        {"m_ff": [1, 2], "n_actual": [1, 2], "k_after_pruning": [1, 2], "t": [1, 2]}
    )
    with pytest.raises(ValueError):
        phase_regression(df, "t")


# --- paired_wilcoxon --------------------------------------------------------


def test_paired_wilcoxon_detects_a_consistent_shift():
    rng = np.random.default_rng(8)
    b = rng.integers(5, 20, 40).astype(float)
    a = b + rng.integers(1, 4, 40)
    res = paired_wilcoxon(a, b)
    assert res.n_pairs == 40 and res.n_zero == 0
    assert res.p_value < 1e-6


def test_paired_wilcoxon_counts_zeros_and_drops_missing_pairs():
    a = np.array([5.0, 6.0, np.nan, 7.0, 9.0, 4.0, 8.0, 6.0])
    b = np.array([5.0, 5.0, 3.0, 6.0, 7.0, 4.0, 5.0, 4.0])
    res = paired_wilcoxon(a, b)
    assert res.n_pairs == 7  # the nan pair is dropped
    assert res.n_zero == 2  # (5, 5) and (4, 4)
    assert 0.0 < res.p_value < 1.0


def test_paired_wilcoxon_all_zero_differences():
    res = paired_wilcoxon([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert res.n_zero == 3
    assert np.isnan(res.statistic) and res.p_value == 1.0


def test_paired_wilcoxon_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_wilcoxon([1.0, 2.0], [1.0])
