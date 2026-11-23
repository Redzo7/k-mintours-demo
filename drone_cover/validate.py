"""Independent solution checker (the validation side of experiment E1).

Depends only on `models` and `geometry.dist`, never on the solver, so a pass
here is evidence about the solver rather than a restatement of it.
"""

import bisect
from collections.abc import Sequence
from dataclasses import dataclass

from .geometry import dist
from .models import EPS, Instance, Solution, Tour

# The greedy may snap a tour end by <= EPS, which changes the length by <= 2*EPS.
LENGTH_TOL = 2 * EPS
COVER_TOL = 2 * EPS


@dataclass(frozen=True)
class CheckResult:
    ok: bool
    max_length_excess: float  # max over tours of (length - L); 0.0 if no tours
    uncovered_length: float  # total x-length of segments no tour covers
    reasons: tuple[str, ...]  # one message per violation, empty iff ok


def _merged(tours: Sequence[Tour]) -> list[list[float]]:
    """Union of the tours' covering sides, as disjoint sorted [a, b] blocks."""
    merged: list[list[float]] = []
    for a, b in sorted((t.a, t.b) for t in tours):
        if merged and a <= merged[-1][1] + EPS:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def uncovered_length(instance: Instance, tours: Sequence[Tour]) -> float:
    """Total x-length of the instance's segments not covered by any tour."""
    merged = _merged(tours)
    ends = [b for _, b in merged]  # sorted, since blocks are disjoint
    total = 0.0
    for seg in instance.segments:
        covered = 0.0
        j = bisect.bisect_right(ends, seg.xl)  # first block ending after xl
        while j < len(merged) and merged[j][0] < seg.xr:
            covered += min(merged[j][1], seg.xr) - max(merged[j][0], seg.xl)
            j += 1
        total += (seg.xr - seg.xl) - covered
    return max(total, 0.0)


def check_tours(instance: Instance, tours: Sequence[Tour]) -> CheckResult:
    """Check that `tours` is a valid solution of `instance` (optimality aside).

    Valid means: every tour belongs to a depot of the instance, has a <= b,
    has length <= L, has both ends within L/2 of its depot, and the union of
    the tours covers every segment.
    """
    L = instance.L
    depots = set(instance.depots)
    reasons: list[str] = []
    max_excess = float("-inf")
    for i, t in enumerate(tours):
        if t.depot not in depots:
            reasons.append(f"tour {i}: depot {t.depot.id} is not in the instance")
        if t.a > t.b:
            reasons.append(f"tour {i}: a > b ({t.a} > {t.b})")
        excess = t.length - L
        max_excess = max(max_excess, excess)
        if excess > LENGTH_TOL:
            reasons.append(f"tour {i}: length {t.length:.12g} exceeds L={L}")
        # Implied by the length bound, but checked explicitly: it is cheap and
        # gives a clearer message for a tour with an out-of-reach end.
        for end in (t.a, t.b):
            if dist(t.depot, end) > L / 2 + EPS:
                reasons.append(
                    f"tour {i}: end x={end} is not reachable from depot {t.depot.id}"
                )
    unc = uncovered_length(instance, tours)
    if unc > COVER_TOL:
        reasons.append(f"segments not covered: total uncovered length {unc:.12g}")
    return CheckResult(
        ok=not reasons,
        max_length_excess=max_excess if tours else 0.0,
        uncovered_length=unc,
        reasons=tuple(reasons),
    )


def check_solution(instance: Instance, solution: Solution) -> CheckResult:
    """`check_tours` applied to a `Solution`'s tours."""
    return check_tours(instance, solution.tours)
