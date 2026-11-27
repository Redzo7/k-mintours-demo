# Statistics generation and validation: design

Date: 2026-11-23. Scope: workstream C of the project plan (instances, validation,
experiments, analysis). The core algorithm, demo and per-phase timing in the core
are out of scope.

## Goals

1. Show, independently of the solver, that `solve_k_mintours` returns valid and
   optimal solutions (E1).
2. Measure how runtime scales and compare with O(m + n + k²) (E2).
3. Quantify how much tour count the algorithm saves over naive baselines (E3).
4. Turn the paper's Def. 11 / Prop. 12 inconsistency (f = f vs f = g) into a
   measured finding (E8).
5. Optional, depending on the page budget: E4 to E7 (pruning, L sensitivity,
   work spread, numerical robustness).

Deliverable: a 3 to 4 page "experiments and statistics" section of a shared
9 to 12 page report, backed by figures from `notebooks/02_analysis.ipynb`.

## Decisions

- **Scope:** plan all of E1 to E8; E1, E2, E3 and E8 are core, E4 to E7 optional.
- **Solver hooks:** wrap, do not modify the core. `instrumented.py` re-implements
  the solver loop from the public pieces.
- **Results:** `results/` stays git-ignored. One command regenerates the CSV from
  seeds. The notebook reads whatever CSV is present.
- **Structure:** small modules plus a thin runner (not one big file, not
  notebook-first).

## Units

| Unit | Purpose | Depends on |
|---|---|---|
| `validate.py` | `check_solution(instance, solution)`: pass/fail, max length excess, uncovered length. Merges tour intervals and checks each segment lies inside the union; each tour has length <= L (+2·EPS slack) and reachable ends. Replaces the sampling check in `tests/helpers.py`. | `models`, `geometry.dist` |
| `reference.py` | Furthest-reach greedy (independent solver); lower bound = ceil(total length / longest single-tour x-coverage); numeric check that x -> x + f(D, x) is non-decreasing per depot. | `geometry.f` |
| `baselines.py` | Nearest depot (Voronoi cells on the axis, 1-depot greedy per cell) and best single depot per segment (`None` when some segment is not reachable whole from one depot). Each returns a tour count. | `greedy_cover`, `geometry` |
| `generator.py` | Five family functions with a common `(seed, n, k, L, ...)` signature and a `FAMILIES` registry. Existing `random_instance` stays. | `models`, `geometry` |
| `instrumented.py` | Copy of the solver loop with `equilibrium="ff"\|"fg"` and per-phase timing (prune, equilibrium, greedy). | public core pieces |
| `experiments.py` | Thin runner: grid, per-run worker process with timeout, one CSV row per run, one-command CLI. | all above |
| `notebooks/02_analysis.ipynb` | Reads `results/*.csv`; no solver logic. | pandas, seaborn |

`validate.py` and `reference.py` share only `geometry.f` with the solver; `f`
itself is verified against the perimeter equation in tests.

Data flow: grid -> `generator(seed)` -> instrumented solve (ff and fg), baselines,
reference, checker -> one CSV row -> notebook.

## Instance families

All return a feasible `Instance`. Feasibility is built in (segments placed inside
the union of strictly reachable intervals) with a rejection fallback and a try cap.

| Family | Construction |
|---|---|
| `uniform` | Existing `random_instance` logic; depot h < 0.95·L/2. |
| `solar` | n equal panels, small equal gaps; depots evenly spaced at one height, spacing below the reach width 2·sqrt(L²/4 − h²). |
| `pipeline` | Few segments much longer than L; depot spacing about 0.9 × reach width. (Spacing of L or more would be infeasible, since the reach width is at most L.) |
| `clustered` | Depots from a few Gaussian clusters; segments uniform in the reachable union; many dominated depots expected. |
| `near_infeasible` | A `uniform` instance on k − 1 depots plus one "needle" depot at height L/2 − eps, placed far right of everything else, with one segment spanning 99% of its tiny reach. m grows like 1/sqrt(eps) (the paper's example). eps from 1e-1 down to 1e-6. |

Parameter values are proposals and are fixed when the grid is written.

## CSV schema (one row per run)

- Identity: `family, seed, n, k, L, params` (JSON), `n_actual`
- Structure: `k_after_pruning, pct_unused_depots`, `tours_per_depot` (JSON list)
- Tour counts: `m_ff, m_fg, m_ref, m_lb, m_nearest, m_single` (`m_single` is
  empty when not applicable; `m_fg` is empty when the f = g variant failed)
- Checks: `ok_ff, ok_fg, ok_ref, ref_equals_ff`
- Timing: `t_prune, t_equilibrium, t_greedy, t_total`, `timing_reps`
  (median of 5 on the E2 grids, 1 elsewhere), plus `t_ref`: wall time of the
  furthest-reach greedy over all k depots, the "no pruning, no equilibrium"
  alternative that E2 and E4 compare against
- Outcome: `status` (`ok`, `timeout`, `error`), `error_msg`, `fg_error`
  (why the f = g variant failed, for E8)
- Machine: `python, numpy, platform, cpu`

## Experiments

At least 30 seeds per setting; bootstrap 95% CIs.

| ID | Computes | Method |
|---|---|---|
| E1 | Checker pass rate; `m_ff` vs `m_ref` and `m_lb`, 1000+ seeds, all families | Count exact matches. Log each mismatch and dump the instance to `results/mismatches/*.json`. |
| E2 | Phase times vs n, k, m, one at a time | Log-log slope with bootstrap CI; per-grid OLS fits `t = a·x + b` (a pooled `t ~ a·m + b·n + c·k²` fit was rejected: the dense grid's variance dominated it). Three grids isolate one term each (`e2_n` vs n, `e2_m` vs m, `e2_k_dense` vs k²); the sparse `e2_k` grid is a contrast fitted on k, since m grows with k there. n axis: `solar` with k fixed (m stays nearly constant). k axis: `solar` with n fixed (m grows with k, so this grid is a contrast and does not isolate one term); `e2_k` is the sparse contrast (each depot overlaps only its neighbour), `e2_k_dense` sets `spacing_ratio = 1.5/k` so all depots mutually overlap, m stays constant and the k^2 equilibrium term is exercised. m axis: `near_infeasible` eps sweep with n and k fixed. |
| E3 | `(m_baseline − m_ff)/m_ff` by family, depot count k, and one real axis per family: L for `uniform`, `height_ratio` for `solar`, `spread_ratio` for `clustered` (the other families scale with L, so varying L would only repeat instances) | Bootstrap CI of the mean gap; counts of paired runs where the baseline needs fewer / the same / more tours (p-values dropped: seeds recur across settings and the outcome is guaranteed once E1 holds). |
| E8 | `m_fg`, `ok_fg` vs `m_ff` | `"fg"` variant uses its own `brentq` with the paper's proof brackets. Report where variants differ and which one the checker or reference rejects. |
| E4 | % dominated, % unused depots | Proportions by family. Optional. |
| E5 | m and tours per depot vs L, just feasible to large | Curve with CI. Optional. |
| E6 | Tours per used depot | Histogram, Gini coefficient. Optional. |
| E7 | Failures and `brentq` errors (tiny EPS, near-equal depot x, h -> 0) | Counts by setting. Optional. |

## Error handling

- Each run executes in a worker process (`multiprocessing`) with a per-run timeout;
  Windows has no `signal.alarm`. A timeout or exception becomes a row with
  `status`, never a crash.
- The core greedy has no tour cap and is not modified, so there is no `m_capped`
  status. The near-infeasible eps range (down to 1e-6, m of order 1e4) keeps m
  manageable; the timeout is the backstop.
- Runs are serial in one long-lived worker process, because timing needs a quiet
  machine. A timeout kills and restarts the worker.
- All randomness uses `numpy.random.default_rng(seed)`. The grid config is written
  next to the CSV.

## Testing

Kept fast, since CI runs `ruff check .` and `pytest -q`.

- Checker: deliberately broken solutions (dropped tour, tour longer than L,
  unreachable end) must each be rejected.
- Reference: `m_ref` equals the solver on 500 tiny random instances; `m_lb <= m`.
- Wrapper: `instrumented` with `"ff"` equals `solve_k_mintours`.
- Generators: each family is deterministic per seed, feasible and solvable.
- Runner: tiny-grid smoke test, including a forced-timeout case.

## Hooks to confirm with the core owner (not blocking)

- An `equilibrium` option and phase timing in `solve_k_mintours` would let
  `instrumented.py` be dropped later.
- `greedy_cover_traced` copies the remaining segments on every recursion step
  (`list(segments)`, `segs[i+1:]`), which may add an n·k term that E2 would show.

## Open items

- Page budget for this section (assumed 3 to 4 of 9 to 12 pages).
- Whether baselines and the Figure 1 instance belong to this workstream.

## Known limitations (from the final review)

- E3 L axis (resolved): `solar`, `clustered` and `pipeline` scale all geometry
  with L, so varying L yielded the identical instance (identical m_ff,
  m_nearest, m_single for L = 8, 10, 14) and pooled rows tripled one sample.
  E3 now varies L only for `uniform`, `height_ratio` (0.1, 0.3, 0.6) for
  `solar` and `spread_ratio` (0.05, 0.15, 0.4) for `clustered`; a test checks
  that no two E3 specs of one (family, seed, k) give the same instance.
- E2 k axis (resolved): with `solar` each depot overlaps only its neighbour and
  the core stops computing equilibria at the first non-overlapping depot, so
  `e2_k` measures linear equilibrium work (29, 125, 509 evaluations for
  k = 16, 64, 256), not k^2. `e2_k_dense` (`spacing_ratio = 1.5/k`) fixes this:
  measured `equilibrium_point` calls are exactly k(k-1)/2 (120, 496, 2016, 8128
  for k = 16, 32, 64, 128) with m = 6 and no pruning. Keep `e2_k` as the sparse
  contrast; the report should say the implementation is O(k*d) for overlap
  degree d.
- `t_ref` is the median of `timing_reps` runs and `t_total` is the sum of
  per-phase medians, not the median of totals.
- `best_single_depot_count` is a heuristic (closest depot that reaches the whole
  segment) and returns None on some instances, so m_single exists only on a
  subset; E3 must compute that gap on paired rows only and report the fraction
  of rows.
- The `ok_*` CSV columns mix booleans and empty strings; filter on
  `status == "ok"` before converting to bool.
- E1 mismatches (ok_ff false or ref_equals_ff false) are visible in the CSV but
  do not change the runner's exit code (only `status != ok` does), and the dump
  to `results/mismatches/` described above was not implemented (instances
  regenerate from seed and params).
- `test_clustered_depots_form_at_most_the_requested_groups` also passes for
  unclustered depots, and the timeout test would not detect a missing worker
  restart (both kept deliberately); `k_after_pruning`
  in E4 is the check that clustering took effect.
