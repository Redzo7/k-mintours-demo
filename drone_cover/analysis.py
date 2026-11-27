"""Statistics for the experiment CSVs (experiments E1, E2, E3, E8).

No plotting here: the project conventions keep plotting in `demo.py` and the notebooks.
All randomness uses `numpy.random.default_rng(seed)`.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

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
class LinearFit:
    """Least-squares line y = slope * x + intercept with bootstrap CIs."""

    slope: Estimate
    intercept: Estimate
    r2: float  # nan when y has zero variance
    n: int


@dataclass(frozen=True)
class PairedCounts:
    """Counts of pairs where candidate < / == / > reference."""

    n_pairs: int
    lower: int
    tied: int
    higher: int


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


def _ols(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS slope and intercept along the last axis (vectorised over rows)."""
    mx = x.mean(axis=-1, keepdims=True)
    my = y.mean(axis=-1, keepdims=True)
    sxx = ((x - mx) ** 2).sum(axis=-1)
    sxy = ((x - mx) * (y - my)).sum(axis=-1)
    slope = sxy / sxx
    intercept = my[..., 0] - slope * mx[..., 0]
    return slope, intercept


def linear_fit(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> LinearFit:
    """Ordinary least squares of y on x with pairs-bootstrap CIs over points.

    Used for the per-grid fits t = a*x + b where each E2 grid isolates one term
    of Theorem 1's O(m + n + k^2). Non-finite points are dropped; needs at
    least three points with distinct x. `r2` is nan when y is constant.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    keep = np.isfinite(xa) & np.isfinite(ya)
    xs, ys = xa[keep], ya[keep]
    if xs.size < 3 or np.ptp(xs) <= 0:
        raise ValueError("linear_fit needs >= 3 points with distinct x")
    slope, intercept = _ols(xs, ys)
    slope, intercept = float(slope), float(intercept)
    ss_tot = float(((ys - ys.mean()) ** 2).sum())
    resid = ys - (slope * xs + intercept)
    r2 = 1.0 - float((resid**2).sum()) / ss_tot if ss_tot > 0 else float("nan")
    a = _alpha(level)
    rng = np.random.default_rng(seed)
    slopes: list[np.ndarray] = []
    intercepts: list[np.ndarray] = []
    for start in range(0, n_boot, _CHUNK):
        size = min(_CHUNK, n_boot - start)
        idx = rng.integers(0, xs.size, size=(size, xs.size))
        xb, yb = xs[idx], ys[idx]
        ok = np.ptp(xb, axis=1) > 0
        if ok.any():
            s_i, i_i = _ols(xb[ok], yb[ok])
            slopes.append(s_i)
            intercepts.append(i_i)
    if not slopes:
        raise ValueError("linear_fit: every bootstrap resample has a single x value")
    qs = [a, 1.0 - a]
    s_lo, s_hi = np.quantile(np.concatenate(slopes), qs)
    i_lo, i_hi = np.quantile(np.concatenate(intercepts), qs)
    return LinearFit(
        Estimate(slope, float(s_lo), float(s_hi)),
        Estimate(intercept, float(i_lo), float(i_hi)),
        r2,
        int(xs.size),
    )


def compare_paired(
    candidate: Sequence[float] | np.ndarray, reference: Sequence[float] | np.ndarray
) -> PairedCounts:
    """Count pairs with candidate < / == / > reference (NaN pairs dropped).

    For tour counts, `lower` means the candidate needed fewer tours.
    """
    c = np.asarray(candidate, dtype=float)
    r = np.asarray(reference, dtype=float)
    if c.shape != r.shape:
        raise ValueError("compare_paired needs equally long inputs")
    keep = ~np.isnan(c) & ~np.isnan(r)
    c, r = c[keep], r[keep]
    tied = np.isclose(c, r, rtol=0.0, atol=1e-12)
    lower = int(((c < r) & ~tied).sum())
    higher = int(((c > r) & ~tied).sum())
    return PairedCounts(int(c.size), lower, int(tied.sum()), higher)
