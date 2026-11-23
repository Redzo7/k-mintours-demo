"""Independent reference solver and lower bound (experiment E1).

The furthest-reach greedy is the simple k-depot greedy of the ALGOWIN slides:
from the leftmost uncovered point, take the right maximal tour (Prop. 3) over
all depots that reaches furthest right. It never prunes depots or computes
equilibrium points, so it shares only `geometry.f` with the paper's algorithm.
It is optimal whenever each depot's x -> x + f(D, x) is non-decreasing, which
`right_endpoint_is_monotone` checks numerically.
"""

import itertools
import math
from collections.abc import Sequence

from .geometry import f, reachable_interval
from .models import EPS, Depot, Instance, Tour


def furthest_reach_greedy(
    instance: Instance, max_tours: int = 1_000_000
) -> tuple[Tour, ...]:
    """Cover all segments with the furthest-reaching maximal tour at each step.

    Raises ValueError if a point is not strictly reachable from any depot, and
    RuntimeError if more than `max_tours` tours would be needed.
    """
    segs, L = instance.segments, instance.L
    n = len(segs)
    if n == 0:
        return ()
    tours: list[Tour] = []
    i, s = 0, segs[0].xl
    while i < n:
        best_depot: Depot | None = None
        best_step = 0.0
        for d in instance.depots:
            step = f(d, s, L)
            if step > best_step:
                best_depot, best_step = d, step
        if best_depot is None:
            raise ValueError(f"x={s} is not strictly reachable from any depot")
        b = s + best_step
        tours.append(Tour(best_depot, s, b))
        if len(tours) > max_tours:
            raise RuntimeError(f"more than {max_tours} tours needed")
        while i < n and segs[i].xr <= b + EPS:  # segments fully covered
            i += 1
        if i < n:
            s = max(b, segs[i].xl)  # continue inside segment i, or jump the gap
    return tuple(tours)


def max_tour_coverage(L: float, h: float) -> float:
    """Largest x-length any tour of a depot at height h can cover.

    The symmetric triangle is optimal; w + 2*sqrt(wÂ˛/4 + hÂ˛) = L gives
    w = (LÂ˛ - 4hÂ˛) / (2L). For h = 0 this is L/2 (a supremum, not attained).
    """
    return (L * L - 4.0 * h * h) / (2.0 * L)


def lower_bound(instance: Instance) -> int:
    """Lower bound on m: total length to cover / best single-tour coverage."""
    L = instance.L
    reaching = [d.h for d in instance.depots if d.h < L / 2]
    if not reaching:
        raise ValueError("no depot can reach the x-axis")
    best = max(max_tour_coverage(L, h) for h in reaching)
    total = sum(s.xr - s.xl for s in instance.segments)
    if total == 0.0:
        return 0
    return max(1, math.ceil(total / best - 1e-9))


def _is_non_decreasing(values: Sequence[float], tol: float) -> bool:
    return all(b >= a - tol for a, b in itertools.pairwise(values))


def right_endpoint_is_monotone(
    depot: Depot, L: float, samples: int = 2000, tol: float = 1e-9
) -> bool:
    """Numerically check that x -> x + f(D, x) is non-decreasing on S_D."""
    iv = reachable_interval(depot, L)
    if iv is None:
        return True
    lo, hi = iv
    xs = [lo + (hi - lo) * (i + 1) / (samples + 1) for i in range(samples)]
    return _is_non_decreasing([x + f(depot, x, L) for x in xs], tol)


def all_depots_monotone(instance: Instance) -> bool:
    return all(right_endpoint_is_monotone(d, instance.L) for d in instance.depots)
