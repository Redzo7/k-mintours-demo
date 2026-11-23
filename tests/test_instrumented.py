import numpy as np
import pytest
from helpers import random_feasible_instances

from drone_cover.dominance import prune_dominated_and_order_depots
from drone_cover.equilibrium import equilibrium_point
from drone_cover.examples import basic
from drone_cover.geometry import f, g, reachable_interval
from drone_cover.instrumented import (
    PhaseTimes,
    equilibrium_point_fg,
    solve_instrumented,
)
from drone_cover.kmintours import solve_k_mintours
from drone_cover.models import Depot, Instance, Segment
from drone_cover.validate import check_tours

L = 10.0


@pytest.mark.parametrize("seed", range(3))
def test_ff_variant_equals_the_core_solver(seed):
    for inst in random_feasible_instances(seed, 100):
        res = solve_instrumented(inst, "ff")
        assert res.tours == solve_k_mintours(inst).tours


def test_phase_times_are_non_negative_and_add_up():
    res = solve_instrumented(basic(), "ff")
    t = res.times
    assert min(t.prune, t.equilibrium, t.greedy) >= 0.0
    assert t.total == pytest.approx(t.prune + t.equilibrium + t.greedy)


def test_phase_times_total():
    assert PhaseTimes(1.0, 2.0, 3.0).total == 6.0


def test_pruning_is_reported():
    depots = (Depot(0, 0.0, 0.5), Depot(1, 0.5, 4.0))
    inst = Instance((Segment(-1.0, 1.0),), depots, L)
    res = solve_instrumented(inst, "ff")
    assert res.pruned_ids == (1,)
    assert res.k_after_pruning == 1


def test_fg_equilibrium_satisfies_f_equals_g():
    inst = basic()  # depots (4, 3) and (11, 3): reaches [0, 8] and [7, 15]
    di, dj = inst.depots
    p = equilibrium_point_fg(di, dj, L)
    assert p is not None and 7.0 <= p <= 8.0
    assert f(di, p, L) == pytest.approx(g(dj, p, L), abs=1e-6)


def test_fg_and_ff_equilibria_differ_on_a_generic_pair():
    di, dj = basic().depots
    assert equilibrium_point(di, dj, L) != pytest.approx(
        equilibrium_point_fg(di, dj, L), abs=1e-6
    )


def _overlapping_ordered_pairs(seed: int, count: int):
    rng = np.random.default_rng(seed)
    found = 0
    while found < count:
        ds = tuple(
            Depot(j, float(rng.uniform(0, 10)), float(rng.uniform(0, 4.9)))
            for j in range(2)
        )
        kept, _ = prune_dominated_and_order_depots(ds, L)
        if len(kept) < 2:
            continue
        a, b = kept
        if reachable_interval(b, L)[0] >= reachable_interval(a, L)[1]:
            continue
        found += 1
        yield a, b


def test_fg_equilibrium_root_is_unique():
    """f(Di) - g(Dj) changes sign exactly once on the overlap, at the returned P."""
    n_pairs = 0
    for a, b in _overlapping_ordered_pairs(5, 300):
        lo = reachable_interval(b, L)[0]
        hi = reachable_interval(a, L)[1]
        xs = np.linspace(lo, hi, 2000)
        step = xs[1] - xs[0]
        v = np.array([f(a, x, L) - g(b, x, L) for x in xs])
        keep = np.abs(v) > 1e-12
        signs = np.sign(v[keep])
        flips = np.flatnonzero(np.diff(signs))
        assert len(flips) == 1, (a, b)
        kx = xs[keep]
        crossing = kx[flips[0]]
        p = equilibrium_point_fg(a, b, L)
        assert p is not None
        assert abs(p - crossing) <= step + (kx[flips[0] + 1] - crossing)
        n_pairs += 1
    assert n_pairs == 300


def test_fg_equilibrium_none_when_reaches_do_not_overlap():
    di, dj = Depot(0, 0.0, 3.0), Depot(1, 20.0, 3.0)
    assert equilibrium_point_fg(di, dj, L) is None


def test_fg_variant_returns_a_checkable_result_on_the_basic_example():
    inst = basic()
    res = solve_instrumented(inst, "fg")
    assert check_tours(inst, res.tours).ok


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        solve_instrumented(basic(), "gg")  # type: ignore[arg-type]
