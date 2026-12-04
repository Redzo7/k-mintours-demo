"""Seeded random instance generation for the demo and experiments."""

from collections.abc import Callable

import numpy as np

from .geometry import reachable_interval
from .models import EPS, Depot, Instance, Segment

MAX_TRIES = 1000


def _strict_union(depots: tuple[Depot, ...], L: float) -> list[tuple[float, float]]:
    """Union of the strictly reachable intervals (Ml + margin, Mr − margin)."""
    margin = 1e3 * EPS  # stay well inside, so feasibility is not a rounding call
    ivs = []
    for d in depots:
        iv = reachable_interval(d, L)
        if iv is not None and iv[1] - iv[0] > 2 * margin:
            ivs.append((iv[0] + margin, iv[1] - margin))
    ivs.sort()
    merged: list[list[float]] = []
    for lo, hi in ivs:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return [(lo, hi) for lo, hi in merged]


def _sample_segments(
    rng: np.random.Generator, union: list[tuple[float, float]], m: int
) -> list[Segment]:
    """Up to m disjoint segments with endpoints inside the union components.

    2m points, each in a component chosen proportionally to its length; a
    segment never spans a hole, and duplicates or slivers are dropped.
    """
    lengths = np.array([hi - lo for lo, hi in union])
    comp = rng.choice(len(union), size=2 * m, p=lengths / lengths.sum())
    pts = sorted((int(c), float(rng.uniform(union[c][0], union[c][1]))) for c in comp)
    segments: list[Segment] = []
    for (ca, a), (cb, b) in zip(pts[::2], pts[1::2]):
        if ca != cb:  # would span a hole: clip to the component end
            b = union[ca][1]
        if b - a <= 1e-3 or (segments and a - segments[-1].xr <= 1e-3):
            continue
        segments.append(Segment(a, b))
    return segments


def random_instance(
    seed: int,
    k: int,
    m: int,
    L: float = 10.0,
    width: float = 20.0,
    max_height_ratio: float = 0.95,
) -> Instance:
    """Random feasible instance with k depots and at most m segments.

    Depots are uniform in [0, width] x [0, max_height_ratio * L/2]. Segment
    endpoints are drawn inside the union of the depots' strictly reachable
    intervals (Prop. 6), and a segment never spans a hole in that union, so
    the instance is feasible by construction. Duplicate or too-short segments
    are dropped, so fewer than m segments may be returned (never zero).
    Deterministic for a given seed (`numpy.random.default_rng`).
    """
    if k < 1 or m < 1:
        raise ValueError(f"Need k >= 1 and m >= 1, got k={k}, m={m}")
    if not 0 <= max_height_ratio < 1:
        raise ValueError("max_height_ratio must be in [0, 1)")
    rng = np.random.default_rng(seed)
    for _ in range(MAX_TRIES):
        depots = tuple(
            Depot(
                j,
                float(rng.uniform(0, width)),
                float(rng.uniform(0, max_height_ratio * L / 2)),
            )
            for j in range(k)
        )
        union = _strict_union(depots, L)
        if not union:
            continue
        segments = _sample_segments(rng, union, m)
        if segments:
            return Instance(tuple(segments), depots, L)
    raise ValueError(
        f"Could not generate a feasible instance after {MAX_TRIES} tries "
        f"(seed={seed}, k={k}, m={m}, L={L})"
    )


def _regular_segments(lo: float, hi: float, n: int, fill: float) -> tuple[Segment, ...]:
    """n equal segments in [lo, hi], one per equal pitch, each filling `fill`."""
    pitch = (hi - lo) / n
    gap = (1.0 - fill) * pitch
    return tuple(
        Segment(lo + i * pitch + gap / 2, lo + (i + 1) * pitch - gap / 2)
        for i in range(n)
    )


def _check_family_args(n: int, k: int) -> None:
    if n < 1 or k < 1:
        raise ValueError(f"Need n >= 1 and k >= 1, got n={n}, k={k}")


def solar(
    seed: int,
    n: int,
    k: int,
    L: float = 10.0,
    height_ratio: float = 0.3,
    fill: float = 0.8,
    spacing_ratio: float = 1.5,
) -> Instance:
    """Solar farm: n equal panels, equal gaps, k evenly spaced equal-height depots.

    Depot spacing is `spacing_ratio` reach radii (default 1.5, < 2, so
    neighbouring reaches overlap) with a seeded +-5% jitter and a seeded start
    offset. spacing_ratio must be in (0, 1.8]: above that the jitter could split
    the reach union. A small ratio (e.g. 1.5 / k) packs all depots into one
    reach width, so every depot overlaps every other (dense overlap). The panels tile the union of
    the strictly reachable intervals, so the instance is feasible by
    construction and exactly n segments are returned.
    """
    _check_family_args(n, k)
    if not 0 <= height_ratio < 1 or not 0 < fill < 1:
        raise ValueError("height_ratio must be in [0, 1) and fill in (0, 1)")
    if not 0 < spacing_ratio <= 1.8:
        raise ValueError(f"spacing_ratio must be in (0, 1.8], got {spacing_ratio}")
    rng = np.random.default_rng(seed)
    h = height_ratio * L / 2
    reach = float(np.sqrt(L * L / 4 - h * h))
    spacing = spacing_ratio * reach
    x0 = float(rng.uniform(0, spacing))
    depots = tuple(
        Depot(j, x0 + j * spacing + float(rng.uniform(-0.05, 0.05)) * spacing, h)
        for j in range(k)
    )
    union = _strict_union(depots, L)
    assert len(union) == 1  # spacing_ratio <= 1.8: spacing * 1.05 < 2 * reach
    return Instance(_regular_segments(union[0][0], union[0][1], n, fill), depots, L)


def pipeline(
    seed: int,
    n: int,
    k: int,
    L: float = 10.0,
    overlap: float = 0.9,
    max_height_ratio: float = 0.5,
    fill: float = 0.98,
) -> Instance:
    """Pipeline: few very long segments, depots spaced just inside their reach.

    Consecutive depots are `overlap` (< 1) times the sum of their reach radii
    apart, so reaches overlap and the union is one block. A spacing of L or
    more would leave holes (a reach is at most L wide) and be infeasible.
    Depot heights are seeded uniform in [0, max_height_ratio * L/2). For
    n << k the segments are much longer than L, so m is large.
    """
    _check_family_args(n, k)
    if not 0 < overlap < 1 or not 0 <= max_height_ratio < 1 or not 0 < fill < 1:
        raise ValueError("overlap and fill must be in (0, 1), height ratio in [0, 1)")
    rng = np.random.default_rng(seed)
    heights = [float(rng.uniform(0, max_height_ratio * L / 2)) for _ in range(k)]
    radii = [float(np.sqrt(L * L / 4 - h * h)) for h in heights]
    xs = [0.0]
    for j in range(1, k):
        xs.append(xs[-1] + overlap * (radii[j - 1] + radii[j]))
    depots = tuple(Depot(j, xs[j], heights[j]) for j in range(k))
    union = _strict_union(depots, L)
    assert len(union) == 1  # overlap < 1: neighbouring reaches overlap
    return Instance(_regular_segments(union[0][0], union[0][1], n, fill), depots, L)


def uniform(seed: int, n: int, k: int, L: float = 10.0, **kwargs) -> Instance:
    """Baseline family: `random_instance` with the common family signature."""
    return random_instance(seed, k, n, L, **kwargs)


def clustered(
    seed: int,
    n: int,
    k: int,
    L: float = 10.0,
    clusters: int = 3,
    spread_ratio: float = 0.15,
    width_ratio: float = 2.0,
    max_height_ratio: float = 0.95,
) -> Instance:
    """Depots from Gaussian clusters (many end up dominated); segments uniform.

    Cluster centres are uniform in [0, width_ratio * L]; a depot joins a random
    cluster, with x ~ Normal(centre, spread_ratio * L) and a uniform height.
    Segments are sampled inside the union of the reachable intervals.
    """
    _check_family_args(n, k)
    if clusters < 1 or not 0 <= max_height_ratio < 1:
        raise ValueError("clusters must be >= 1 and max_height_ratio in [0, 1)")
    rng = np.random.default_rng(seed)
    for _ in range(MAX_TRIES):
        centres = rng.uniform(0, width_ratio * L, size=clusters)
        depots = tuple(
            Depot(
                j,
                float(rng.normal(centres[rng.integers(clusters)], spread_ratio * L)),
                float(rng.uniform(0, max_height_ratio * L / 2)),
            )
            for j in range(k)
        )
        union = _strict_union(depots, L)
        if not union:
            continue
        segments = _sample_segments(rng, union, n)
        if segments:
            return Instance(tuple(segments), depots, L)
    raise ValueError(f"Could not generate a clustered instance (seed={seed})")


def near_infeasible(
    seed: int, n: int, k: int, L: float = 10.0, eps: float = 1e-3
) -> Instance:
    """A uniform instance on k-1 depots plus one "needle" depot at height L/2 - eps.

    The needle sits far right of everything else and one segment spans 99% of
    its tiny reach (radius sqrt(L*eps)). Only the needle reaches that segment,
    and every tour there covers at most about 2*eps of x-length (the
    symmetric tour; the average over the segment is lower, about 0.7*eps
    observed), so m grows like 1/sqrt(eps): the paper's example of an instance whose output size is
    unbounded in n and k (Section 1). Depot id k-1 is the needle.
    """
    _check_family_args(n, k)
    if k < 2:
        raise ValueError("near_infeasible needs k >= 2 (one needle depot)")
    if not 0 < eps < L / 2:
        raise ValueError(f"eps must be in (0, L/2), got {eps}")
    base = random_instance(seed, k - 1, n, L)
    far_x = max(iv[1] for d in base.depots if (iv := reachable_interval(d, L))) + L
    needle = Depot(k - 1, far_x, L / 2 - eps)
    needle_iv = reachable_interval(needle, L)
    assert needle_iv is not None
    radius = (needle_iv[1] - needle_iv[0]) / 2
    segment = Segment(far_x - 0.99 * radius, far_x + 0.99 * radius)
    return Instance(base.segments + (segment,), base.depots + (needle,), L)


FAMILIES: dict[str, Callable[..., Instance]] = {
    "uniform": uniform,
    "solar": solar,
    "pipeline": pipeline,
    "clustered": clustered,
    "near_infeasible": near_infeasible,
}
