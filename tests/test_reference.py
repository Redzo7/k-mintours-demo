import numpy as np
import pytest
from helpers import random_feasible_instances

from drone_cover.geometry import f, reachable_interval
from drone_cover.kmintours import solve_k_mintours
from drone_cover.models import Depot, Instance, Segment
from drone_cover.reference import (
    _is_non_decreasing,
    all_depots_monotone,
    furthest_reach_greedy,
    lower_bound,
    max_tour_coverage,
    right_endpoint_is_monotone,
)
from drone_cover.validate import check_tours

L = 10.0


def test_max_tour_coverage_closed_form():
    assert max_tour_coverage(10.0, 0.0) == pytest.approx(5.0)
    assert max_tour_coverage(10.0, 3.0) == pytest.approx(3.2)  # (100 - 36) / 20


def test_max_tour_coverage_matches_the_best_f():
    d = Depot(0, 0.0, 3.0)
    lo, hi = reachable_interval(d, L)
    best = max(f(d, lo + (hi - lo) * i / 1000, L) for i in range(1, 1000))
    assert best <= max_tour_coverage(L, 3.0) + 1e-9
    assert best == pytest.approx(max_tour_coverage(L, 3.0), abs=1e-3)


def test_lower_bound_hand_cases():
    d1, d2 = Depot(0, 0.0, 0.0), Depot(1, 6.0, 0.0)
    two = Instance((Segment(-4.0, 10.0),), (d1, d2), L)
    assert lower_bound(two) == 3  # ceil(14 / 5)
    exact = Instance((Segment(0.0, 10.0),), (Depot(0, 5.0, 0.0),), L)
    assert lower_bound(exact) == 2  # 10 / 5 is exactly 2


def test_lower_bound_without_usable_depot_raises():
    inst = Instance((Segment(0.0, 1.0),), (Depot(0, 0.0, 6.0),), L)
    with pytest.raises(ValueError):
        lower_bound(inst)


def test_reference_hand_case():
    d1, d2 = Depot(0, 0.0, 0.0), Depot(1, 6.0, 0.0)
    inst = Instance((Segment(-4.0, 10.0),), (d1, d2), L)
    tours = furthest_reach_greedy(inst)
    assert len(tours) == 3
    assert check_tours(inst, tours).ok


def test_reference_on_empty_instance_is_empty():
    assert furthest_reach_greedy(Instance((), (Depot(0, 0, 0),), L)) == ()


def test_reference_rejects_unreachable_points():
    inst = Instance((Segment(0.0, 1.0),), (Depot(0, 0.0, 6.0),), L)
    with pytest.raises(ValueError, match="not strictly reachable"):
        furthest_reach_greedy(inst)


@pytest.mark.parametrize("seed", range(4))
def test_reference_equals_solver_on_random_instances(seed):
    for inst in random_feasible_instances(seed, 125):  # 500 instances in total
        tours = furthest_reach_greedy(inst)
        assert check_tours(inst, tours).ok
        assert len(tours) == solve_k_mintours(inst).num_tours
        assert lower_bound(inst) <= len(tours)


def test_right_endpoint_is_monotone_for_random_depots():
    rng = np.random.default_rng(0)
    for _ in range(100):
        d = Depot(0, float(rng.uniform(-3, 3)), float(rng.uniform(0, 4.99)))
        assert right_endpoint_is_monotone(d, L)


def test_all_depots_monotone_on_an_instance():
    inst = Instance((Segment(0.0, 1.0),), (Depot(0, 0.0, 1.0), Depot(1, 4.0, 3.0)), L)
    assert all_depots_monotone(inst)


def test_monotonicity_helper_can_fail():
    assert _is_non_decreasing([1.0, 2.0, 2.0, 3.0], tol=1e-9)
    assert not _is_non_decreasing([1.0, 3.0, 2.0], tol=1e-9)
