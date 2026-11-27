"""Statistics for the experiment CSVs (experiments E1, E2, E3, E8).

No plotting here: the project conventions keep plotting in `demo.py` and the notebooks.
All randomness uses `numpy.random.default_rng(seed)`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

BOOL_COLUMNS = ("ok_ff", "ok_fg", "ok_ref", "ref_equals_ff")
_CHUNK = 500  # bootstrap resamples per chunk, bounds memory for large inputs


@dataclass(frozen=True)
class Estimate:
    """A point estimate with a confidence interval [low, high]."""

    value: float
    low: float
    high: float


@dataclass(frozen=True)
class SlopeFit:
    """Log-log least-squares fit log(y) = slope * log(x) + intercept."""

    slope: float
    low: float
    high: float
    intercept: float
    n: int


@dataclass(frozen=True)
class RegressionFit:
    """Least-squares fit t = a*m + b*n + c*k^2 + d with bootstrap CIs."""

    coef: dict[str, Estimate]  # keys: "m", "n", "k2", "const"
    r2: float
    n: int


@dataclass(frozen=True)
class WilcoxonResult:
    n_pairs: int  # pairs with both values present
    n_zero: int  # pairs with zero difference (dropped by the test)
    statistic: float  # nan when every difference is zero
    p_value: float  # 1.0 when every difference is zero


def _to_bool(value: object) -> bool:
    if isinstance(value, bool | np.bool_):
        return bool(value)
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text in ("false", "", "nan"):
        return False
    raise ValueError(f"not a boolean: {value!r}")


def load_results(path: str | Path) -> pd.DataFrame:
    """Read a results CSV, keep `status == "ok"` rows, make check columns bool.

    The CSV writes booleans as "True"/"False" and leaves them empty on rows
    where a check did not run, so pandas reads them as mixed objects.
    """
    df = pd.read_csv(path)
    df = df[df["status"] == "ok"].copy()
    for col in BOOL_COLUMNS:
        if col in df.columns:
            df[col] = df[col].map(_to_bool).astype(bool)
    return df.reset_index(drop=True)


def _alpha(level: float) -> float:
    if not 0 < level < 1:
        raise ValueError(f"level must be in (0, 1), got {level}")
    return (1.0 - level) / 2.0


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    stat: Callable[..., np.ndarray] = np.mean,
    n_boot: int = 5000,
    seed: int = 0,
    level: float = 0.95,
) -> Estimate:
    """Percentile bootstrap CI of `stat` (which must accept `axis=`).

    NaN values are dropped. Raises ValueError if nothing is left.
    """
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        raise ValueError("bootstrap_ci needs at least one value")
    a = _alpha(level)
    rng = np.random.default_rng(seed)
    boots: list[np.ndarray] = []
    for start in range(0, n_boot, _CHUNK):
        size = min(_CHUNK, n_boot - start)
        idx = rng.integers(0, x.size, size=(size, x.size))
        boots.append(stat(x[idx], axis=1))
    all_boots = np.concatenate(boots)
    low, high = np.quantile(all_boots, [a, 1.0 - a])
    return Estimate(float(stat(x)), float(low), float(high))


def rule_of_three(n: int) -> float:
    """95% upper bound on a failure rate after n trials with zero failures."""
    if n < 1:
        raise ValueError("rule_of_three needs n >= 1")
    return 3.0 / n


def _slope(lx: np.ndarray, ly: np.ndarray) -> np.ndarray:
    """OLS slopes along the last axis (vectorised over bootstrap rows)."""
    mx = lx.mean(axis=-1, keepdims=True)
    my = ly.mean(axis=-1, keepdims=True)
    sxx = ((lx - mx) ** 2).sum(axis=-1)
    sxy = ((lx - mx) * (ly - my)).sum(axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return sxy / sxx


def loglog_fit(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> SlopeFit:
    """Slope of log(y) on log(x) with a pairs-bootstrap CI over the points.

    Points with a non-positive or non-finite x or y are dropped. Needs at
    least three points and two distinct x values.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    keep = np.isfinite(xa) & np.isfinite(ya) & (xa > 0) & (ya > 0)
    lx, ly = np.log(xa[keep]), np.log(ya[keep])
    if lx.size < 3 or np.ptp(lx) <= 0:
        raise ValueError("loglog_fit needs >= 3 points with distinct x")
    slope = float(_slope(lx, ly))
    intercept = float(ly.mean() - slope * lx.mean())
    a = _alpha(level)
    rng = np.random.default_rng(seed)
    boots: list[np.ndarray] = []
    for start in range(0, n_boot, _CHUNK):
        size = min(_CHUNK, n_boot - start)
        idx = rng.integers(0, lx.size, size=(size, lx.size))
        # A resample whose x values are all equal has no slope; drop it
        # explicitly rather than trusting rounding to make the slope nan.
        ok = np.ptp(lx[idx], axis=1) > 0
        if ok.any():
            boots.append(_slope(lx[idx][ok], ly[idx][ok]))
    if not boots:
        raise ValueError("loglog_fit: every bootstrap resample has a single x value")
    all_boots = np.concatenate(boots)
    low, high = np.quantile(all_boots, [a, 1.0 - a])
    return SlopeFit(slope, float(low), float(high), intercept, int(lx.size))


def _design(df: pd.DataFrame) -> np.ndarray:
    k = df["k_after_pruning"].to_numpy(dtype=float)
    return np.column_stack(
        [
            df["m_ff"].to_numpy(dtype=float),
            df["n_actual"].to_numpy(dtype=float),
            k * k,
            np.ones(len(df)),
        ]
    )


def phase_regression(
    df: pd.DataFrame,
    time_col: str,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> RegressionFit:
    """Least-squares fit time = a*m + b*n + c*k^2 + d (Theorem 1's terms).

    Uses `m_ff`, `n_actual` and `k_after_pruning` (the k the recursion runs
    on). CIs come from a pairs bootstrap over rows.

    Raises ValueError if the design matrix is rank-deficient (m, n and k must
    each vary across the rows; a constant k makes k^2 collinear with the
    constant). Bootstrap resamples with a rank-deficient design are skipped
    and the CIs use the rest; if fewer than half are usable, ValueError.
    """
    X = _design(df)
    y = df[time_col].to_numpy(dtype=float)
    if len(y) < X.shape[1] + 1:
        raise ValueError("phase_regression needs more rows than coefficients")
    if np.linalg.matrix_rank(X) < X.shape[1]:
        raise ValueError(
            "phase_regression: design is rank-deficient; m, n and k must each "
            "vary across the rows"
        )
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else 1.0
    a = _alpha(level)
    rng = np.random.default_rng(seed)
    rows: list[np.ndarray] = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(y), size=len(y))
        if np.linalg.matrix_rank(X[idx]) < X.shape[1]:
            continue  # skipped: lstsq would return an arbitrary solution
        coef_i, *_ = np.linalg.lstsq(X[idx], y[idx], rcond=None)
        rows.append(coef_i)
    if len(rows) < n_boot / 2:
        raise ValueError(
            f"phase_regression: {n_boot - len(rows)} of {n_boot} bootstrap "
            "resamples are rank-deficient; m, n and k must vary across rows"
        )
    lows, highs = np.quantile(np.array(rows), [a, 1.0 - a], axis=0)
    names = ("m", "n", "k2", "const")
    coef = {
        name: Estimate(float(beta[j]), float(lows[j]), float(highs[j]))
        for j, name in enumerate(names)
    }
    return RegressionFit(coef=coef, r2=r2, n=len(y))


def paired_wilcoxon(
    a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray
) -> WilcoxonResult:
    """Two-sided Wilcoxon signed-rank test on paired values.

    Pairs with a missing value are dropped. Zero differences are counted and
    dropped (`zero_method="wilcox"`). If every difference is zero there is
    nothing to test: statistic is nan and p is 1.0.
    """
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    if xa.shape != xb.shape:
        raise ValueError("paired_wilcoxon needs equally long inputs")
    keep = ~np.isnan(xa) & ~np.isnan(xb)
    d = xa[keep] - xb[keep]
    zero = np.isclose(d, 0.0, atol=1e-12)
    n_zero = int(zero.sum())
    if n_zero == d.size:
        return WilcoxonResult(int(d.size), n_zero, float("nan"), 1.0)
    res = wilcoxon(xa[keep], xb[keep], zero_method="wilcox", alternative="two-sided")
    return WilcoxonResult(int(d.size), n_zero, float(res.statistic), float(res.pvalue))
