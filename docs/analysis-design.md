# Analysis notebook and slide figures: design

Date: 2026-11-27. Follows `experiments-design.md`; the
experiment CSVs it produces (`results/e1.csv`, `e2_n.csv`, `e2_k.csv`,
`e2_k_dense.csv`, `e2_m.csv`, `e3.csv`) are the input here.

## Goal

Turn the CSVs into trustworthy statistics and slide-ready figures for the
experiments part of the final presentation (a PowerPoint, not a written report).
Scope: E1, E2, E3, E8. E4 to E7 are out of scope. Building the slides is a
separate step.

## Decisions

- **Statistics in a tested module, plotting in the notebook.** The project conventions keep
  plotting out of the package modules; statistics are not plotting, so they live
  in `drone_cover/analysis.py` and get unit tests.
- **Notebook is thin.** `notebooks/02_analysis.ipynb` loads CSVs, calls
  `analysis.py`, prints tables and draws figures. No statistics logic inline.
- **Figures** go to `figures/` (git-ignored) as 16:9 PNG, 1600 x 900 px, one
  colour-blind-safe palette, large fonts, title states the takeaway.
- **No new packages**: numpy, scipy, pandas, matplotlib, seaborn (all in the env).

## `drone_cover/analysis.py`

| Function | Purpose |
|---|---|
| `load_results(path)` | Read a results CSV, keep `status == "ok"` rows, convert `ok_*` and `ref_equals_ff` to real bools (the CSV mixes booleans and empty strings). |
| `bootstrap_ci(values, stat, n_boot, seed, level)` | Percentile bootstrap CI of a statistic (default mean). Returns `(estimate, low, high)`. |
| `loglog_fit(x, y, n_boot, seed, level)` | Least-squares slope of log(y) on log(x), with a pairs-bootstrap CI over runs. Non-positive values are dropped. |
| `linear_fit(x, y, n_boot, seed, level)` | Ordinary least squares of y on x with pairs-bootstrap CIs for slope and intercept, plus r^2 (nan when y is constant). Used for the per-grid fits `t = a*x + b`: each E2 grid isolates one term of Theorem 1's O(m + n + k^2) (`e2_n` vs n, `e2_m` vs m, `e2_k_dense` vs k^2, `e2_k` vs k). |
| `compare_paired(candidate, reference)` | Counts of pairs where the candidate is lower / tied / higher than the reference (ties via `np.isclose`, NaN pairs dropped). For tour counts, lower means the candidate needed fewer tours. |

All randomness via `numpy.random.default_rng(seed)`.

## Figures (one message each)

| ID | Figure | Message |
|---|---|---|
| E1 | Table by family: runs, checker pass rate, reference match rate, lower-bound violations; with a rule-of-three bound 3/N | The algorithm matches an independent reference solver on every instance tried (strong agreement, not a proof of optimality). |
| E2a | Log-log time vs n, k (sparse), k (dense), m; one panel each, fitted slope with 95% CI | Time grows like the paper's O(m + n + k^2) predicts. |
| E2b | Per-grid linear fits of total time against each grid's term, slope and intercept with 95% CI, r^2. Three grids isolate one term each (`e2_n` vs n, `e2_m` vs m, `e2_k_dense` vs k^2); the sparse `e2_k` grid is a contrast fitted on k, where m grows with k (rate computed from the data, about 1.6 tours per depot), so its slope includes those extra tours. m also drifts slightly over `e2_n` (min and max reported). | Cost per segment, per tour and per k^2 from the isolating grids; the sparse k slope is the cost of a depot together with its extra tours. |
| E2c | Paper's algorithm vs reference greedy time on the sparse and dense k axes, annotated with the ratio at the largest k and the first k where the paper is faster | The degree of overlap decides: with sparse overlap the paper's algorithm overtakes the greedy at large k, with all depots overlapping its k^2 step makes it far slower. |
| E3 | Baseline gap (%) by family and axis value, mean with 95% CI (pooled over k); `e3_gap_by_k` splits the nearest-depot gap by k; counts of paired runs where the baseline needs fewer / the same / more tours (`e3_counts.csv`) | Naive strategies need clearly more tours; the nearest-depot gap grows with k for uniform and clustered instances (solar stays flat). |
| E8 | Share of runs where f = g needs extra tours, by family, with 95% CI | Def. 11 (f = f) is the right reading. |

## Verification

- Unit tests on synthetic data with a known answer (for example y = x^2 must give
  a slope CI containing 2; a known line must be recovered by
  `linear_fit`; a CI must contain the true mean).
- The notebook executes top to bottom with `jupyter nbconvert --execute` and writes
  every figure.

## Caveats to state on the slides

- Timings depend on Python constants and on the machine; slopes, not absolute
  times, are the claim.
- The n axis is weak at k = 6: the fixed equilibrium cost dominates; the
  per-grid linear fit (ms per segment) is the better evidence for the n term.
- All CIs cover run-to-run timing noise only (one machine, Python), not model
  error.
- E1 is agreement with an independent reference solver. The reference shares
  the f formula with the solver and the lower bound is rarely tight, so it is
  a sanity check, not a proof of optimality.
- `m_single` exists on only part of the E3 rows; that gap is computed on paired
  rows and the fraction is reported.

## Changes after the final review

- **Pooled regression removed.** Its r^2 came almost entirely from the dense
  grid and it distorted the n coefficient. Replaced by one linear fit per grid
  on that grid's own isolating term (`linear_fit`).
- **Wilcoxon p-values removed.** Seeds recur across settings, and the outcome
  is guaranteed once E1 holds (the algorithm cannot need more tours than the
  naive baselines on any run where it is optimal). Replaced by counts of paired
  runs (`compare_paired`): baseline fewer (expected 0), tied, more.
- **E1 wording.** "Matches an independent reference solver", not "optimal".
- **Crossover message.** The overlap degree decides, not m/k (in the sparse grid
  m/k falls as k grows). Titles and annotations are computed from the medians.
- **E3 by k.** New figure `e3_gap_by_k`; its title is derived from the data
  (the nearest-depot gap grows with k for uniform and clustered, solar stays
  flat), so it does not overclaim.
- **Slope panels** state the expected slope, a footnote says the CIs cover
  timing noise only, and y ticks are plain numbers.
