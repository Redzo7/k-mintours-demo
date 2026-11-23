import pytest

from drone_cover.generator import pipeline, random_instance, solar
from drone_cover.geometry import validate_instance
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
