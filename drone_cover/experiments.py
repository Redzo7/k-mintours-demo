"""Experiment runner: a grid of runs, one CSV row per run (see the design spec).

Usage:
    python -m drone_cover.experiments e1 --seeds 1000 --out results/e1.csv

Runs are serial, in one long-lived worker process: timing needs a quiet
machine, and a run that exceeds the timeout kills and restarts the worker
(Windows has no signal.alarm).
"""

import argparse
import csv
import json
import multiprocessing as mp
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .baselines import best_single_depot_count, nearest_depot_count
from .generator import FAMILIES
from .instrumented import solve_instrumented
from .reference import furthest_reach_greedy, lower_bound
from .validate import check_tours

CSV_COLUMNS = [
    "family", "seed", "n", "k", "L", "params", "n_actual",
    "k_after_pruning", "pct_unused_depots", "tours_per_depot",
    "m_ff", "m_fg", "m_ref", "m_lb", "m_nearest", "m_single",
    "ok_ff", "ok_fg", "ok_ref", "ref_equals_ff",
    "t_prune", "t_equilibrium", "t_greedy", "t_total", "t_ref", "timing_reps",
    "status", "error_msg", "fg_error",
    "python", "numpy", "platform", "cpu",
]  # fmt: skip

MACHINE = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "platform": platform.platform(),
    "cpu": platform.processor(),
}


@dataclass(frozen=True)
class RunSpec:
    family: str
    seed: int
    n: int
    k: int
    L: float = 10.0
    params: dict[str, float] = field(default_factory=dict)
    timing_reps: int = 1  # median of this many solves is reported
    baselines: bool = True  # E2 grids skip the O(k^3) baselines


def _blank_row(spec: RunSpec, status: str = "ok") -> dict[str, object]:
    row: dict[str, object] = {c: "" for c in CSV_COLUMNS}
    row.update(
        family=spec.family,
        seed=spec.seed,
        n=spec.n,
        k=spec.k,
        L=spec.L,
        params=json.dumps(spec.params, sort_keys=True),
        timing_reps=spec.timing_reps,
        status=status,
        **MACHINE,
    )
    return row


def run_one(spec: RunSpec) -> dict[str, object]:
    """Generate the instance, run solver, variants, reference and baselines.

    Solver phases and the reference are each timed `timing_reps` times and
    reported as medians; `t_total` is the sum of the per-phase medians.
    """
    row = _blank_row(spec)
    inst = FAMILIES[spec.family](spec.seed, spec.n, spec.k, spec.L, **spec.params)
    row["n_actual"] = len(inst.segments)

    runs = [solve_instrumented(inst, "ff") for _ in range(spec.timing_reps)]
    first = runs[0]
    times = {
        name: statistics.median(getattr(r.times, name) for r in runs)
        for name in ("prune", "equilibrium", "greedy")
    }
    per_depot = Counter(t.depot.id for t in first.tours)
    row.update(
        t_prune=times["prune"],
        t_equilibrium=times["equilibrium"],
        t_greedy=times["greedy"],
        t_total=sum(times.values()),
        k_after_pruning=first.k_after_pruning,
        pct_unused_depots=100.0
        * (len(inst.depots) - len(per_depot))
        / len(inst.depots),
        tours_per_depot=json.dumps(sorted(per_depot.values(), reverse=True)),
        m_ff=len(first.tours),
        ok_ff=check_tours(inst, first.tours).ok,
    )

    try:  # E8: the f = g reading of Def. 11 may fail outright
        fg = solve_instrumented(inst, "fg")
        row["m_fg"] = len(fg.tours)
        row["ok_fg"] = check_tours(inst, fg.tours).ok
    except ValueError as exc:
        row["ok_fg"] = False
        row["fg_error"] = repr(exc)

    ref_times: list[float] = []
    ref = []
    for i in range(spec.timing_reps):
        t0 = time.perf_counter()
        result = furthest_reach_greedy(inst)
        ref_times.append(time.perf_counter() - t0)
        if i == 0:
            ref = result  # m_ref, ok_ref, ref_equals_ff use the first result
    row["t_ref"] = statistics.median(ref_times)
    row.update(
        m_ref=len(ref),
        ok_ref=check_tours(inst, ref).ok,
        m_lb=lower_bound(inst),
        ref_equals_ff=len(ref) == len(first.tours),
    )

    if spec.baselines:
        row["m_nearest"] = nearest_depot_count(inst)
        single = best_single_depot_count(inst)
        row["m_single"] = "" if single is None else single
    return row


def _run_one_safe(spec: RunSpec) -> dict[str, object]:
    try:
        return run_one(spec)
    except Exception as exc:  # noqa: BLE001 - any failure becomes an error row
        row = _blank_row(spec, "error")
        row["error_msg"] = repr(exc)
        return row


def _serve(conn) -> None:  # runs in the worker process
    while True:
        spec = conn.recv()
        if spec is None:
            return
        conn.send(_run_one_safe(spec))


class Worker:
    """One long-lived spawned process; `run` enforces a per-run timeout."""

    def __init__(self) -> None:
        self._start()

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_serve, args=(child,), daemon=True)
        self._proc.start()

    def _restart(self) -> None:
        self._proc.terminate()
        self._proc.join()
        self._conn.close()
        self._start()

    def _wait_for_reply(self, timeout: float) -> bool:
        """True if a reply is ready, False on timeout; EOFError if the worker died.

        Windows pipes do not always signal a dead peer, so poll in short slices
        and check the process itself.
        """
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if self._conn.poll(max(0.0, min(0.2, remaining))):
                return True
            if not self._proc.is_alive():
                if self._conn.poll(0):  # reply sent just before exiting
                    return True
                raise EOFError("worker exited without replying")
            if remaining <= 0:
                return False

    def run(self, spec: RunSpec, timeout: float) -> dict[str, object]:
        try:
            self._conn.send(spec)
            if self._wait_for_reply(timeout):
                return self._conn.recv()
        except (EOFError, OSError) as exc:  # worker died (OOM kill, native crash)
            self._restart()
            row = _blank_row(spec, "error")
            row["error_msg"] = f"worker process died: {exc!r}"
            return row
        self._restart()
        row = _blank_row(spec, "timeout")
        row["error_msg"] = f"timeout after {timeout}s"
        return row

    def close(self) -> None:
        try:
            self._conn.send(None)
            self._proc.join(5)
        except (BrokenPipeError, OSError):
            pass
        if self._proc.is_alive():
            self._proc.terminate()


def run_grid(
    specs: Sequence[RunSpec], out: Path, timeout: float, progress: bool = True
) -> int:
    """Run `specs` serially, writing one row each; returns the non-ok count."""
    out.parent.mkdir(parents=True, exist_ok=True)
    worker = Worker()
    n_bad = 0
    try:
        with out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            for i, spec in enumerate(specs, 1):
                row = worker.run(spec, timeout)
                writer.writerow(row)
                fh.flush()
                n_bad += row["status"] != "ok"
                if progress and i % 100 == 0:
                    print(f"{i}/{len(specs)} runs", file=sys.stderr)
    finally:
        worker.close()
    return n_bad


# ---------------------------------------------------------------- grids

E1_SETTINGS: list[tuple[str, int, int, dict[str, float]]] = [
    ("uniform", 8, 5, {}),
    ("uniform", 20, 10, {}),
    ("solar", 12, 6, {}),
    ("pipeline", 3, 10, {}),
    ("clustered", 15, 12, {}),
    ("near_infeasible", 8, 4, {"eps": 1e-3}),
]


def grid_smoke(seeds: int) -> list[RunSpec]:
    return [RunSpec(fam, s, 5, 4) for fam in FAMILIES for s in range(seeds)]


def grid_e1(seeds: int) -> list[RunSpec]:
    """E1: validity and optimality over every family."""
    return [
        RunSpec(fam, s, n, k, 10.0, dict(params))
        for fam, n, k, params in E1_SETTINGS
        for s in range(seeds)
    ]


def grid_e2_n(seeds: int) -> list[RunSpec]:
    """E2, n axis: solar with k fixed, so m stays (almost) constant."""
    return [
        RunSpec("solar", s, n, 6, timing_reps=5, baselines=False)
        for n in (10, 20, 50, 100, 200, 500, 1000, 2000)
        for s in range(seeds)
    ]


def grid_e2_k(seeds: int) -> list[RunSpec]:
    """E2, k axis: solar with n fixed (m grows with k; the regression separates).

    Sparse contrast to e2_k_dense: depots overlap only their neighbour.
    """
    return [
        RunSpec("solar", s, 100, k, timing_reps=5, baselines=False)
        for k in (4, 8, 16, 32, 64, 128, 256, 512)
        for s in range(seeds)
    ]


def grid_e2_k_dense(seeds: int) -> list[RunSpec]:
    """E2, dense k axis: solar with n fixed and spacing_ratio = 1.5 / k.

    Unlike e2_k, the whole depot span is about 1.5 reach radii, so every depot
    overlaps all later ones (the k^2 equilibrium term) and m stays near constant.
    """
    return [
        RunSpec(
            "solar", s, 100, k, params={"spacing_ratio": 1.5 / k},
            timing_reps=5, baselines=False,
        )
        for k in (4, 8, 16, 32, 64, 128, 256)
        for s in range(seeds)
    ]  # fmt: skip


def grid_e2_m(seeds: int) -> list[RunSpec]:
    """E2, m axis: near_infeasible eps sweep with n and k fixed."""
    return [
        RunSpec(
            "near_infeasible", s, 8, 4, params={"eps": eps},
            timing_reps=5, baselines=False,
        )
        for eps in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
        for s in range(seeds)
    ]  # fmt: skip


def grid_e3(seeds: int) -> list[RunSpec]:
    """E3: baseline gap by family, depot count and a family-specific axis.

    L is varied only for `uniform`: solar and clustered scale all geometry with
    L, so an L axis would give scaled copies of one instance. They vary
    height_ratio and spread_ratio instead.
    """
    axes: list[tuple[str, float, dict[str, float]]] = [
        ("uniform", L, {}) for L in (8.0, 10.0, 14.0)
    ]
    axes += [("solar", 10.0, {"height_ratio": h}) for h in (0.1, 0.3, 0.6)]
    axes += [("clustered", 10.0, {"spread_ratio": r}) for r in (0.05, 0.15, 0.4)]
    return [
        RunSpec(fam, s, 20, k, L, dict(params))
        for fam, L, params in axes
        for k in (4, 8, 16)
        for s in range(seeds)
    ]


GRIDS: dict[str, Callable[[int], list[RunSpec]]] = {
    "smoke": grid_smoke,
    "e1": grid_e1,
    "e2_n": grid_e2_n,
    "e2_k": grid_e2_k,
    "e2_k_dense": grid_e2_k_dense,
    "e2_m": grid_e2_m,
    "e3": grid_e3,
}


def _git(*args: str) -> str | None:
    """Stdout of a git command, or None if git is missing or fails."""
    try:
        done = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def git_state() -> dict[str, object]:
    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    return {
        "git_commit": commit or "unknown",
        "git_dirty": None if status is None else bool(status),
    }


# Order used by `all`: the quick validity grids first, the timing grids (which
# need a quiet machine) last.
ALL_GRIDS: tuple[str, ...] = ("e1", "e3", "e2_n", "e2_k", "e2_k_dense", "e2_m")


def _run_named_grid(name: str, seeds: int, out: Path, timeout: float) -> int:
    """Write the grid's config next to its CSV, run it; returns the non-ok count."""
    specs = GRIDS[name](seeds)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".config.json").write_text(
        json.dumps(
            {"grid": name, "seeds": seeds, "timeout": timeout,
             "runs": len(specs), **git_state(), **MACHINE},
            indent=2,
        ),
        encoding="utf-8",
    )  # fmt: skip
    n_bad = run_grid(specs, out, timeout)
    print(f"{len(specs)} runs written to {out}; {n_bad} not ok", file=sys.stderr)
    return n_bad


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run an experiment grid (or `all` of them) and write one CSV "
        "row per run."
    )
    parser.add_argument("grid", choices=[*sorted(GRIDS), "all"])
    parser.add_argument("--seeds", type=int, default=30, help="seeds per setting")
    parser.add_argument(
        "--e1-seeds", type=int, default=1000, help="seeds per E1 setting with `all`"
    )
    parser.add_argument("--out", type=Path, help="CSV path (default results/GRID.csv)")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("results"), help="folder for `all`"
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="seconds per run")
    args = parser.parse_args(argv)

    if args.grid != "all":
        out = args.out or args.out_dir / f"{args.grid}.csv"
        return 1 if _run_named_grid(args.grid, args.seeds, out, args.timeout) else 0

    if args.out is not None:
        parser.error("--out names one file; use --out-dir with `all`")
    total_bad = 0
    for name in ALL_GRIDS:
        seeds = args.e1_seeds if name == "e1" else args.seeds
        total_bad += _run_named_grid(
            name, seeds, args.out_dir / f"{name}.csv", args.timeout
        )
    print(f"all grids done; {total_bad} runs not ok", file=sys.stderr)
    return 1 if total_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
