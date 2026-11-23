import pytest
from helpers import random_feasible_instances

from drone_cover.equilibrium import equilibrium_point
from drone_cover.examples import basic
from drone_cover.geometry import f, g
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
