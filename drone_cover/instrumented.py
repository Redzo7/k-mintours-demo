"""Instrumented k-MinTours solver for experiments E2 (timing) and E8 (f = g).

Re-implements the loop of `kmintours.solve_k_mintours` from the public pieces
of the core, without modifying it, so that (a) the pruning, equilibrium and
greedy phases are timed separately and (b) the equilibrium definition can be
switched between Def. 11 (f(Di,P) = f(Dj,P), "ff") and the reading used in the
proof of Prop. 12 (f(Di,P) = g(Dj,P), "fg"). With variant "ff" the tours are
identical to the core solver's; a test enforces this.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from scipy.optimize import brentq

from .dominance import prune_dominated_and_order_depots
from .equilibrium import equilibrium_point, leftmost_equilibrium
from .geometry import f, g, reachable_interval, validate_instance
from .greedy import greedy_cover
from .models import Depot, Instance, Tour

Variant = Literal["ff", "fg"]


@dataclass(frozen=True)
class PhaseTimes:
    """Wall time in seconds per phase, accumulated over the recursion."""

    prune: float
    equilibrium: float
    greedy: float

    @property
    def total(self) -> float:
        return self.prune + self.equilibrium + self.greedy


@dataclass(frozen=True)
class InstrumentedResult:
    tours: tuple[Tour, ...]
    times: PhaseTimes
    pruned_ids: tuple[int, ...]
    k_after_pruning: int


def equilibrium_point_fg(di: Depot, dj: Depot, L: float) -> float | None:
    """Equilibrium point under the Prop. 12 proof's reading: f(Di,P) = g(Dj,P).

    Mirrors `equilibrium.equilibrium_point`. On the overlap [Ml(Dj), Mr(Di)],
    f(Di) - g(Dj) is > 0 at the left end (g(Dj, Ml(Dj)) = 0) and < 0 at the
    right end (f(Di, Mr(Di)) = 0), so a root exists. Returns None if the
    reachable intervals do not overlap.
    """
    ivi = reachable_interval(di, L)
    ivj = reachable_interval(dj, L)
    if ivi is None or ivj is None:
        return None
    mli, mri = ivi
    mlj, mrj = ivj
    if not (mli < mlj and mri < mrj):
        raise ValueError(
            "Depots must be properly ordered (remove dominated depots first)"
        )
    if mlj >= mri:
        return None

    def diff(x: float) -> float:
        return f(di, x, L) - g(dj, x, L)

    lo, hi = mlj, mri
    if diff(lo) <= 0:
        return lo
    if diff(hi) >= 0:
        return hi
    return brentq(diff, lo, hi, xtol=1e-12)


def _equilibrium_points(
    current: Depot,
    others: tuple[Depot, ...],
    L: float,
    point: Callable[[Depot, Depot, float], float | None],
) -> dict[int, float]:
    result: dict[int, float] = {}
    for dj in others:
        p = point(current, dj, L)
        if p is None:  # Ml increases along `others`: no later depot overlaps
            break
        result[dj.id] = p
    return result


def solve_instrumented(
    instance: Instance, variant: Variant = "ff"
) -> InstrumentedResult:
    """Section 4 algorithm with per-phase timing and a switchable Def. 11.

    Raises ValueError for infeasible instances (before timing starts) and when
    the chosen variant leaves segments that no remaining depot can cover.
    """
    if variant == "ff":
        point = equilibrium_point
    elif variant == "fg":
        point = equilibrium_point_fg
    else:
        raise ValueError(f"unknown variant {variant!r}, expected 'ff' or 'fg'")
    validate_instance(instance)
    L = instance.L

    t0 = time.perf_counter()
    depots, pruned = prune_dominated_and_order_depots(instance.depots, L)
    t_prune = time.perf_counter() - t0
    k_after = len(depots)

    t_equilibrium = t_greedy = 0.0
    segments = instance.segments
    tours: list[Tour] = []
    while segments:
        if not depots:
            raise ValueError(
                f"variant {variant!r} left segments with no depot to cover them"
            )
        current, others = depots[0], depots[1:]
        stop_at: float | None = None
        if others:
            t0 = time.perf_counter()
            eq = _equilibrium_points(current, others, L, point)
            p, _ = leftmost_equilibrium(eq)
            if p is not None:
                stop_at = p
            else:  # D1 overlaps no other depot: it covers everything up to Mr
                iv = reachable_interval(current, L)
                assert iv is not None
                stop_at = iv[1]
            t_equilibrium += time.perf_counter() - t0
        t0 = time.perf_counter()
        new_tours, _cut, remaining = greedy_cover(current, segments, L, stop_at)
        t_greedy += time.perf_counter() - t0
        tours.extend(new_tours)
        segments = remaining
        depots = others

    return InstrumentedResult(
        tours=tuple(tours),
        times=PhaseTimes(t_prune, t_equilibrium, t_greedy),
        pruned_ids=tuple(pruned),
        k_after_pruning=k_after,
    )
