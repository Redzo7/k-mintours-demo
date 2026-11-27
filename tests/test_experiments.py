import csv
import dataclasses
import itertools
import json

import numpy as np
import pytest

from drone_cover.experiments import (
    CSV_COLUMNS,
    GRIDS,
    RunSpec,
    Worker,
    run_grid,
    run_one,
)


def test_run_one_row_is_complete_and_consistent():
    row = run_one(RunSpec("uniform", 3, 8, 5))
    assert set(row) == set(CSV_COLUMNS)
    assert row["status"] == "ok"
    assert row["ok_ff"] is True and row["ok_ref"] is True
    assert row["ref_equals_ff"] is True
    assert row["m_lb"] <= row["m_ff"]
    assert row["m_nearest"] >= row["m_ff"]
    assert row["t_total"] == pytest.approx(
        row["t_prune"] + row["t_equilibrium"] + row["t_greedy"]
    )


def test_run_one_is_deterministic_apart_from_times():
    a = run_one(RunSpec("clustered", 1, 10, 8))
    b = run_one(RunSpec("clustered", 1, 10, 8))
    timing = {"t_prune", "t_equilibrium", "t_greedy", "t_total", "t_ref"}
    assert {k: v for k, v in a.items() if k not in timing} == {
        k: v for k, v in b.items() if k not in timing
    }


def test_baselines_can_be_skipped():
    row = run_one(RunSpec("solar", 0, 10, 4, baselines=False))
    assert row["m_nearest"] == "" and row["m_single"] == ""


def test_timing_reps_are_recorded():
    assert run_one(RunSpec("solar", 0, 10, 4, timing_reps=3))["timing_reps"] == 3


def test_reference_is_timed_timing_reps_times(monkeypatch):
    import drone_cover.experiments as exp

    real = exp.furthest_reach_greedy
    calls = []

    def counting(inst):
        calls.append(1)
        return real(inst)

    monkeypatch.setattr(exp, "furthest_reach_greedy", counting)
    run_one(RunSpec("solar", 0, 10, 4, timing_reps=3))
    assert len(calls) == 3
    calls.clear()
    run_one(RunSpec("solar", 0, 10, 4))
    assert len(calls) == 1


def test_phase_times_are_medians_and_total_is_the_sum_of_medians(monkeypatch):
    import drone_cover.experiments as exp
    from drone_cover.instrumented import PhaseTimes

    real = exp.solve_instrumented
    known = iter(
        [
            PhaseTimes(3.0, 6.0, 9.0),
            PhaseTimes(1.0, 4.0, 7.0),
            PhaseTimes(2.0, 5.0, 8.0),
        ]
    )

    def fake(inst, variant):
        res = real(inst, variant)
        if variant == "ff":
            return dataclasses.replace(res, times=next(known))
        return res

    monkeypatch.setattr(exp, "solve_instrumented", fake)
    row = run_one(RunSpec("solar", 0, 10, 4, timing_reps=3))
    assert row["t_prune"] == pytest.approx(2.0)
    assert row["t_equilibrium"] == pytest.approx(5.0)
    assert row["t_greedy"] == pytest.approx(8.0)
    assert row["t_total"] == pytest.approx(15.0)


def test_smoke_grid_writes_one_row_per_run(tmp_path):
    specs = GRIDS["smoke"](2)
    out = tmp_path / "smoke.csv"
    n_bad = run_grid(specs, out, timeout=120, progress=False)
    with out.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert n_bad == 0
    assert len(rows) == len(specs)
    assert list(rows[0]) == CSV_COLUMNS
    assert all(r["status"] == "ok" for r in rows)
    assert all(r["ok_ff"] == "True" and r["ref_equals_ff"] == "True" for r in rows)


def test_timeout_row_is_recorded_and_the_worker_recovers():
    worker = Worker()
    try:
        slow = RunSpec("near_infeasible", 0, 8, 4, params={"eps": 1e-7})
        row = worker.run(slow, timeout=0.001)
        assert row["status"] == "timeout"
        assert set(row) == set(CSV_COLUMNS)
        after = worker.run(RunSpec("uniform", 0, 5, 3), timeout=120)
        assert after["status"] == "ok"
    finally:
        worker.close()


def test_errors_become_rows_not_crashes():
    worker = Worker()
    try:
        row = worker.run(RunSpec("no_such_family", 0, 5, 3), timeout=120)
        assert row["status"] == "error"
        assert "no_such_family" in row["error_msg"]
    finally:
        worker.close()


def test_a_dead_worker_becomes_an_error_row_and_is_replaced():
    worker = Worker()
    try:
        worker._proc.terminate()
        worker._proc.join()
        row = worker.run(RunSpec("uniform", 0, 5, 3), timeout=120)
        assert row["status"] == "error"
        assert set(row) == set(CSV_COLUMNS)
        assert "died" in row["error_msg"]
        after = worker.run(RunSpec("uniform", 0, 5, 3), timeout=120)
        assert after["status"] == "ok"
        assert after["family"] == "uniform"
    finally:
        worker.close()


@pytest.mark.parametrize(("n_bad", "code"), [(2, 1), (0, 0)])
def test_main_exit_code_reflects_bad_runs(monkeypatch, tmp_path, n_bad, code):
    import drone_cover.experiments as exp

    monkeypatch.setattr(exp, "run_grid", lambda *a, **k: n_bad)
    out = tmp_path / "x.csv"
    assert exp.main(["smoke", "--seeds", "1", "--out", str(out)]) == code
    assert (tmp_path / "x.config.json").exists()


ALL_GRIDS = {"e1", "e3", "e2_n", "e2_k", "e2_k_dense", "e2_m"}


def test_all_runs_every_grid_with_its_seed_count(monkeypatch, tmp_path):
    import drone_cover.experiments as exp

    calls: dict[str, int] = {}

    def fake_run_grid(specs, out, timeout, progress=True):
        calls[out.stem] = len(specs)
        return 0

    monkeypatch.setattr(exp, "run_grid", fake_run_grid)
    argv = ["all", "--seeds", "2", "--e1-seeds", "3", "--out-dir", str(tmp_path)]
    assert exp.main(argv) == 0
    assert set(calls) == ALL_GRIDS
    assert calls["e1"] == len(GRIDS["e1"](3))
    assert calls["e3"] == len(GRIDS["e3"](2))
    assert calls["e2_k_dense"] == len(GRIDS["e2_k_dense"](2))
    for name in ALL_GRIDS:
        assert (tmp_path / f"{name}.config.json").exists()


def test_all_fails_if_any_grid_has_bad_runs(monkeypatch, tmp_path):
    import drone_cover.experiments as exp

    monkeypatch.setattr(
        exp, "run_grid", lambda specs, out, *a, **k: 1 if out.stem == "e3" else 0
    )
    argv = ["all", "--seeds", "1", "--e1-seeds", "1", "--out-dir", str(tmp_path)]
    assert exp.main(argv) == 1


def test_all_rejects_a_single_output_file(tmp_path):
    import drone_cover.experiments as exp

    with pytest.raises(SystemExit):
        exp.main(["all", "--out", str(tmp_path / "x.csv")])


def test_rerunning_a_grid_reproduces_every_non_timing_column(tmp_path):
    specs = GRIDS["smoke"](1)
    tables = []
    for name in ("first", "second"):
        out = tmp_path / f"{name}.csv"
        assert run_grid(specs, out, timeout=120, progress=False) == 0
        with out.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        tables.append(
            [{k: v for k, v in r.items() if not k.startswith("t_")} for r in rows]
        )
    assert tables[0] == tables[1]


def test_config_json_records_the_git_commit(monkeypatch, tmp_path):
    import drone_cover.experiments as exp

    monkeypatch.setattr(exp, "run_grid", lambda *a, **k: 0)
    out = tmp_path / "x.csv"
    assert exp.main(["smoke", "--seeds", "1", "--out", str(out)]) == 0
    config = json.loads((tmp_path / "x.config.json").read_text(encoding="utf-8"))
    assert "git_commit" in config and "git_dirty" in config


def test_every_named_grid_builds_specs_for_known_families():
    from drone_cover.generator import FAMILIES

    for name, build in GRIDS.items():
        specs = build(2)
        assert specs, name
        assert all(s.family in FAMILIES for s in specs), name


def _normalised(inst):
    """All coordinates divided by the instance's own L, so scaled copies match."""
    s = inst.L
    return np.array(
        [c / s for g in inst.segments for c in (g.xl, g.xr)]
        + [c / s for d in inst.depots for c in (d.x, d.h)]
    )


def test_e3_grid_has_no_duplicate_instances_per_family_seed_k():
    # Regression: for solar/clustered, varying L alone gave scaled copies.
    # Compared with a tolerance: the generators' absolute epsilon makes scaled
    # copies differ at about 1e-8, so exact or rounded comparison is fragile.
    from collections import defaultdict

    from drone_cover.generator import FAMILIES

    groups = defaultdict(list)
    for spec in GRIDS["e3"](1):
        inst = FAMILIES[spec.family](spec.seed, spec.n, spec.k, spec.L, **spec.params)
        groups[(spec.family, spec.seed, spec.k)].append(_normalised(inst))
    assert groups
    for key, insts in groups.items():
        for a, b in itertools.combinations(insts, 2):
            same = a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1e-6)
            assert not same, key


def test_e2_k_dense_grid_scales_spacing_with_k():
    specs = GRIDS["e2_k_dense"](1)
    assert specs
    assert all(s.params["spacing_ratio"] == 1.5 / s.k for s in specs)
