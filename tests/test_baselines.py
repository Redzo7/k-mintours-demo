import pytest
from helpers import random_feasible_instances

from drone_cover.baselines import (
    _axis_cells,
    best_single_depot_count,
    nearest_depot_count,
)
from drone_cover.kmintours import solve_k_mintours
from drone_cover.models import Depot, Instance, Segment

L = 10.0


def test_axis_cells_two_equal_height_depots_split_at_the_midpoint():
    d0, d1 = Depot(0, 0.0, 0.0), Depot(1, 10.0, 0.0)
    cells = _axis_cells((d0, d1), -5.0, 15.0)
    assert [(left, right, d.id) for left, right, d in cells] == [
        (-5.0, 5.0, 0),
        (5.0, 15.0, 1),
    ]


def test_axis_cells_account_for_height():
    d0, d1 = Depot(0, 0.0, 0.0), Depot(1, 10.0, 3.0)
    cells = _axis_cells((d0, d1), -5.0, 15.0)
    # |x|^2 = (x-10)^2 + 9  ->  x = 109 / 20 = 5.45
    assert cells[0][1] == pytest.approx(5.45)
    assert [d.id for _, _, d in cells] == [0, 1]


def test_single_depot_baselines_equal_the_solver():
    inst = Instance((Segment(-4.5, 4.5),), (Depot(0, 0.0, 0.0),), L)
    assert nearest_depot_count(inst) == 2
    assert best_single_depot_count(inst) == 2
    assert solve_k_mintours(inst).num_tours == 2


def test_best_single_depot_is_none_when_no_depot_reaches_a_whole_segment():
    d1, d2 = Depot(0, 0.0, 0.0), Depot(1, 6.0, 0.0)
    inst = Instance((Segment(-4.0, 10.0),), (d1, d2), L)
    assert best_single_depot_count(inst) is None


def test_nearest_depot_hand_case():
    # Cells split at x = 3: D0 covers [-4, 3] (7 long, <5 per tour -> 2 tours),
    # D1 covers [3, 10] (7 long -> 2 tours).
    d1, d2 = Depot(0, 0.0, 0.0), Depot(1, 6.0, 0.0)
    inst = Instance((Segment(-4.0, 10.0),), (d1, d2), L)
    assert nearest_depot_count(inst) == 4
    assert solve_k_mintours(inst).num_tours == 3


@pytest.mark.parametrize("seed", range(3))
def test_baselines_are_never_better_than_the_optimum(seed):
    for inst in random_feasible_instances(seed, 100):
        opt = solve_k_mintours(inst).num_tours
        assert nearest_depot_count(inst) >= opt
        single = best_single_depot_count(inst)
        assert single is None or single >= opt
