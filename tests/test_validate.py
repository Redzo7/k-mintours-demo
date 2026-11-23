import dataclasses

import pytest

from drone_cover.kmintours import solve_k_mintours
from drone_cover.models import Depot, Instance, Segment, Tour
from drone_cover.validate import (
    check_solution,
    check_tours,
    uncovered_length,
)

L = 10.0


@pytest.fixture
def case():
    # Hand-computed in test_kmintours: tours (0,-4,1), (0,1,5), (1,5,10).
    d1, d2 = Depot(0, 0.0, 0.0), Depot(1, 6.0, 0.0)
    inst = Instance((Segment(-4.0, 10.0),), (d1, d2), L)
    return inst, solve_k_mintours(inst)


def test_valid_solution_passes(case):
    inst, sol = case
    res = check_solution(inst, sol)
    assert res.ok and res.reasons == ()
    assert res.uncovered_length == pytest.approx(0.0, abs=1e-9)
    assert res.max_length_excess <= 2e-9


def test_order_of_tours_does_not_matter(case):
    inst, sol = case
    assert check_tours(inst, tuple(reversed(sol.tours))).ok


def test_dropped_tour_is_detected(case):
    inst, sol = case
    res = check_tours(inst, sol.tours[:1] + sol.tours[2:])  # drops [1, 5]
    assert not res.ok
    assert res.uncovered_length == pytest.approx(4.0)
    assert any("not covered" in r for r in res.reasons)


def test_tour_longer_than_budget_is_detected(case):
    inst, sol = case
    longer = dataclasses.replace(sol.tours[0], b=sol.tours[0].b + 1.0)
    res = check_tours(inst, (longer,) + sol.tours[1:])  # length 10 -> 12
    assert not res.ok
    assert res.max_length_excess == pytest.approx(2.0)
    assert any("exceeds L" in r for r in res.reasons)


def test_unreachable_end_is_detected():
    depot = Depot(0, 0.0, 1.0)
    inst = Instance((Segment(0.0, 1.0),), (depot,), L)
    # x = 8 is at distance sqrt(65) > L/2 from the depot
    res = check_tours(inst, (Tour(depot, 0.0, 8.0),))
    assert not res.ok
    assert any("not reachable" in r for r in res.reasons)


def test_foreign_depot_is_detected(case):
    inst, sol = case
    stranger = Depot(99, 0.0, 0.0)
    res = check_tours(inst, (Tour(stranger, -4.0, 1.0),) + sol.tours[1:])
    assert not res.ok
    assert any("not in the instance" in r for r in res.reasons)


def test_reversed_endpoints_are_detected(case):
    inst, sol = case
    flipped = dataclasses.replace(sol.tours[1], a=5.0, b=1.0)
    res = check_tours(inst, (sol.tours[0], flipped, sol.tours[2]))
    assert not res.ok
    assert any("a > b" in r for r in res.reasons)


def test_empty_tour_list_leaves_everything_uncovered(case):
    inst, _ = case
    res = check_tours(inst, ())
    assert not res.ok
    assert res.uncovered_length == pytest.approx(14.0)
    assert res.max_length_excess == 0.0


def test_uncovered_length_counts_partial_overlap(case):
    inst, sol = case
    half = dataclasses.replace(sol.tours[1], b=3.0)  # covers [1, 3] of [1, 5]
    assert uncovered_length(inst, (sol.tours[0], half, sol.tours[2])) == (
        pytest.approx(2.0)
    )


@pytest.fixture
def three_segments():
    d = Depot(0, 0.0, 0.0)  # reach [-5, 5] for L = 10
    segs = (Segment(-4.0, -3.0), Segment(-1.0, 1.0), Segment(3.0, 4.0))
    return Instance(segs, (d,), L), d


def test_hand_built_tours_covering_three_segments_pass(three_segments):
    inst, d = three_segments
    tours = (Tour(d, -4.0, -3.0), Tour(d, -1.0, 1.0), Tour(d, 3.0, 4.0))
    assert check_tours(inst, tours).ok


def test_dropping_the_middle_tour_leaves_that_segment_uncovered(three_segments):
    inst, d = three_segments
    res = check_tours(inst, (Tour(d, -4.0, -3.0), Tour(d, 3.0, 4.0)))
    assert not res.ok
    assert res.uncovered_length == pytest.approx(2.0)


def test_one_long_tour_can_cover_two_segments(three_segments):
    inst, d = three_segments
    res = check_tours(inst, (Tour(d, -4.0, 1.0), Tour(d, 3.0, 4.0)))  # length 10
    assert res.ok


def test_missing_last_tour_leaves_only_the_last_segment_uncovered(three_segments):
    inst, d = three_segments
    res = check_tours(inst, (Tour(d, -4.0, 1.0),))
    assert not res.ok
    assert res.uncovered_length == pytest.approx(1.0)
