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
| `phase_regression(df, time_col, n_boot, seed, level)` | Least-squares fit `t = a*m + b*n + c*k^2 + d` with bootstrap CIs per coefficient. The notebook fits it on the three grids that isolate one term each (`e2_n`, `e2_k_dense`, `e2_m`); the sparse `e2_k` grid is left out because its equilibrium cost is linear in k (overlap degree 1), and pooling it makes the k^2 term meaningless (r^2 about 0.05 against about 1.0 without it). |
| `paired_wilcoxon(a, b)` | Two-sided Wilcoxon signed-rank on paired values, dropping pairs with a missing value; reports n pairs, n zero differences, statistic and p-value. Zero differences use scipy's `zero_method="wilcox"` (they are dropped and counted). |

All randomness via `numpy.random.default_rng(seed)`.

## Figures (one message each)

| ID | Figure | Message |
|---|---|---|
| E1 | Table by family: runs, checker pass rate, reference match rate, lower-bound violations; with a rule-of-three bound 3/N | The algorithm is valid and optimal on every instance tried. |
| E2a | Log-log time vs n, k (sparse), k (dense), m; one panel each, fitted slope with 95% CI | Time grows like the paper's O(m + n + k^2) predicts. |
| E2b | Regression table `t ~ m + n + k^2` per phase | Which term drives which phase. |
| E2c | Paper's algorithm vs reference greedy time on the sparse and dense k axes | O(m + n + k^2) only beats the O(m*k) greedy when m is large relative to k. |
| E3 | Baseline gap (%) by family and axis value, mean with 95% CI; Wilcoxon on paired rows | Naive strategies need clearly more tours. |
| E8 | Share of runs where f = g needs extra tours, by family, with 95% CI | Def. 11 (f = f) is the right reading. |

## Verification

- Unit tests on synthetic data with a known answer (for example y = x^2 must give
  a slope CI containing 2; a known linear model must be recovered by
  `phase_regression`; a CI must contain the true mean).
- The notebook executes top to bottom with `jupyter nbconvert --execute` and writes
  every figure.

## Caveats to state on the slides

- Timings depend on Python constants and on the machine; slopes, not absolute
  times, are the claim.
- The n axis is weak at k = 6: the fixed equilibrium cost dominates; the
  regression is the better evidence for the n term.
- `m_single` exists on only part of the E3 rows; that gap is computed on paired
  rows and the fraction is reported.
