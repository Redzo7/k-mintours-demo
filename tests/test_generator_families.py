import itertools

import pytest

from drone_cover.generator import (
    FAMILIES,
    clustered,
    near_infeasible,
    pipeline,
    random_instance,
    solar,
)
from drone_cover.geometry import is_reachable, validate_instance
from drone_cover.kmintours import solve_k_mintours
from drone_cover.validate import check_solution

L = 10.0


def test_random_instance_is_unchanged_by_the_sampling_refactor():
    # Golden values recorded from the code before the refactor (seed 3, k=4, m=6).
    inst = random_instance(3, 4, 6)
    assert len(inst.depots) == 4
    assert len(inst.segments) == 6
    assert inst.segments[0].xl == pytest.approx(-3.124050593073157, abs=1e-12)
    assert inst.segments[0].xr == pytest.approx(-2.4502630413604782, abs=1e-12)
    assert inst.depots[0].x == pytest.approx(1.7129833428724872, abs=1e-12)
    assert inst.depots[0].h == pytest.approx(1.1248499063314736, abs=1e-12)
    validate_instance(inst)


@pytest.mark.parametrize("seed", range(20))
def test_solar_is_feasible_and_solved_validly(seed):
    inst = solar(seed, 12, 6)
    assert len(inst.depots) == 6
    validate_instance(inst)
    assert check_solution(inst, solve_k_mintours(inst)).ok


def test_solar_panels_are_regular_and_depots_equally_high():
    inst = solar(0, 12, 6)
    assert len(inst.segments) == 12
    assert len({d.h for d in inst.depots}) == 1
    lengths = [s.xr - s.xl for s in inst.segments]
    gaps = [b.xl - a.xr for a, b in zip(inst.segments, inst.segments[1:])]
    assert max(lengths) - min(lengths) < 1e-9
    assert max(gaps) - min(gaps) < 1e-9


@pytest.mark.parametrize("seed", range(20))
def test_pipeline_is_feasible_and_solved_validly(seed):
    inst = pipeline(seed, 3, 10)
    assert len(inst.depots) == 10
    validate_instance(inst)
    assert check_solution(inst, solve_k_mintours(inst)).ok


def test_pipeline_segments_are_longer_than_a_tour():
    inst = pipeline(0, 3, 10)
    assert len(inst.segments) == 3
    assert all(s.xr - s.xl > inst.L for s in inst.segments)


@pytest.mark.parametrize("make", [solar, pipeline])
def test_regular_families_are_deterministic_per_seed(make):
    assert make(3, 6, 5) == make(3, 6, 5)
    assert make(3, 6, 5) != make(4, 6, 5)


@pytest.mark.parametrize("make", [solar, pipeline])
def test_regular_families_reject_bad_arguments(make):
    with pytest.raises(ValueError):
        make(0, 0, 3)
    with pytest.raises(ValueError):
        make(0, 3, 0)


SHAPES = {
    "uniform": (8, 5),
    "solar": (12, 6),
    "pipeline": (3, 10),
    "clustered": (15, 12),
    "near_infeasible": (8, 4),
}


def test_registry_has_all_five_families():
    assert set(FAMILIES) == set(SHAPES)


@pytest.mark.parametrize("family", sorted(SHAPES))
@pytest.mark.parametrize("seed", range(20))
def test_every_family_is_feasible_and_solved_validly(family, seed):
    n, k = SHAPES[family]
    inst = FAMILIES[family](seed, n, k, 10.0)
    assert len(inst.depots) == k
    validate_instance(inst)
    assert check_solution(inst, solve_k_mintours(inst)).ok


@pytest.mark.parametrize("family", sorted(SHAPES))
def test_every_family_is_deterministic_per_seed(family):
    n, k = SHAPES[family]
    make = FAMILIES[family]
    assert make(3, n, k, 10.0) == make(3, n, k, 10.0)
    assert make(3, n, k, 10.0) != make(4, n, k, 10.0)


def test_clustered_depots_form_at_most_the_requested_groups():
    # spread = 0.02 * L = 0.2, so a gap above 2.0 (ten sigma) separates clusters
    inst = clustered(0, 15, 30, clusters=2, spread_ratio=0.02)
    xs = sorted(d.x for d in inst.depots)
    groups = 1 + sum(1 for a, b in itertools.pairwise(xs) if b - a > 2.0)
    assert groups <= 2


def test_near_infeasible_needle_depot_sits_near_L_over_2():
    inst = near_infeasible(0, 8, 4, eps=1e-4)
    needle = inst.depots[-1]
    assert needle.id == 3
    assert needle.h == pytest.approx(inst.L / 2 - 1e-4)
    far = inst.segments[-1]
    assert is_reachable(needle, far.xl, inst.L)
    assert not any(is_reachable(d, far.xl, inst.L) for d in inst.depots[:-1])


def test_near_infeasible_tour_count_grows_as_eps_shrinks():
    counts = [
        solve_k_mintours(near_infeasible(0, 4, 3, eps=e)).num_tours
        for e in (1e-1, 1e-2, 1e-3, 1e-4)
    ]
    assert counts == sorted(counts)
    assert counts[-1] > 5 * counts[0]


@pytest.mark.parametrize("kwargs", [{"k": 1}, {"eps": 0.0}, {"eps": 5.0}, {"n": 0}])
def test_near_infeasible_rejects_bad_arguments(kwargs):
    args = {"seed": 0, "n": 4, "k": 3, "eps": 1e-3} | kwargs
    with pytest.raises(ValueError):
        near_infeasible(**args)


def test_solar_default_spacing_ratio_is_unchanged():
    assert solar(0, 12, 6) == solar(0, 12, 6, spacing_ratio=1.5)


@pytest.mark.parametrize("ratio", [0, -1.0, 2.0])
def test_solar_rejects_bad_spacing_ratio(ratio):
    with pytest.raises(ValueError):
        solar(0, 12, 6, spacing_ratio=ratio)


def test_solar_dense_depots_all_lie_within_one_reach_width():
    inst = solar(0, 20, 32, spacing_ratio=1.5 / 32)
    validate_instance(inst)
    h = inst.depots[0].h
    reach = (inst.L**2 / 4 - h**2) ** 0.5
    xs = [d.x for d in inst.depots]
    assert max(xs) - min(xs) < 2 * reach
