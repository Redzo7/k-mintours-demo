# Drone Multidepot Segment Covering - Demostrator 
## Description
This software has been developed for the Computer Networks and Distributed Systems university course on ELTE Computer Science MSc, for the 2026/27/1 semester.

The software provides a demonstrator and a statistical software for the results of the paper called [An efficient algorithm for a drone multidepot 2 segment covering problem](https://perso.limos.fr/~lulorieau/docs/papers/Drone.pdf) by Laurent Beaudou et al.

## Requirements
- [Miniconda](https://docs.conda.io/en/latest/miniconda.html) (or Anaconda)
- Python 3.13 (installed automatically into the conda environment)

| Package      | Purpose                                              |
|--------------|------------------------------------------------------|
| numpy        | geometry, closed-form maximal-tour lengths           |
| scipy        | root finding for equilibrium points (`brentq`)       |
| matplotlib   | drawing instances, tours and algorithm steps         |
| pandas       | collecting experiment results                        |
| seaborn      | statistical plots                                    |
| jupyterlab, ipywidgets | interactive demo notebooks                 |
| pytest, ruff | tests and linting                                    |

*All packages are installed from the `conda-forge` channel, which provides
Python 3.13 builds of each.*

## Installation guide
1. **Clone the repository**

```bash
    git clone https://github.com/Redzo7/k-mintours-demo
    cd k-mintours-demo
```

2. **Create the conda environment** from `environment.yml`

```bash
    conda env create -f environment.yml
```

3. **Activate the environment**

```bash
    conda activate drone-cover
```

4. **Check the installation**

```bash
   python --version          # should print Python 3.13.x
   python -c "import numpy, scipy, matplotlib, pandas; print('OK')"
```

5. **Run the visual demo**

```bash
    python -m drone_cover.demo                       # "showcase" example
    python -m drone_cover.demo --list                # list the examples
    python -m drone_cover.demo --example gap         # a specific example
    python -m drone_cover.demo --random --seed 1 --k 4 --m 6   # seeded random instance
```

The window steps through the algorithm one frame at a time (Next/Prev buttons,
arrow keys, Home/End): the instance and reachable intervals, removal of dominated
depots, the equilibrium points of each recursion step, every greedy tour (with
f(D, s) and the tour length), the cut point M, and the final result. The caption
under the plot explains each step and cites the paper item it uses.

6. **Run the experiments** (statistics part)

```bash
    python -m drone_cover.experiments all            # every grid into results/
    python -m drone_cover.experiments e1 --seeds 1000  # or one grid at a time
```

`all` runs E1 (validity and optimality, 1000 seeds per setting) and E3 (baseline
gap) first, then the four E2 timing grids (`e2_n`, `e2_k`, `e2_k_dense`, `e2_m`,
30 seeds each). It takes a few minutes; for clean timings close heavy apps while
it runs. Each grid writes `results/<grid>.csv` (one row per run) and
`results/<grid>.config.json` (seeds, git commit, machine). The exit code is
non-zero if any run failed or timed out. Runs are seeded, so a rerun reproduces
every column except the timings.

7. **Analysis notebook and figures**

```bash
    jupyter lab notebooks/02_analysis.ipynb
```

Run all cells after step 6. The notebook reads `results/`, prints the tables
and writes the slide figures (1600 x 900 PNG) and CSV tables to `figures/`.
`results/` and `figures/` are git-ignored, so regenerate them on each machine.
The statistics live in `drone_cover/analysis.py` (unit-tested); the design and
known limitations are in `docs/experiments-design.md` and `docs/analysis-design.md`.

## Project structure

```
drone-cover/
├── environment.yml
├── README.md
├── drone_cover/
│   ├── geometry.py      # reachability, f/g maximal-tour functions
│   ├── dominance.py     # dominated-depot removal, depot ordering
│   ├── equilibrium.py   # equilibrium points between depots
│   ├── greedy.py        # 1-depot greedy algorithm (Bereg et al.)
│   ├── kmintours.py     # recursive k-depot algorithm
│   ├── examples.py      # hand-crafted demo instances
│   ├── generator.py     # random instance generation
│   ├── demo.py          # step-by-step visualisation
│   ├── validate.py      # independent solution checker (E1)
│   ├── reference.py     # independent reference solver and lower bound (E1)
│   ├── baselines.py     # naive comparison heuristics (E3)
│   ├── instrumented.py  # timed solver loop, f=f / f=g variants (E2, E8)
│   ├── experiments.py   # experiment grids and runner (one CSV row per run)
│   └── analysis.py      # statistics for the analysis notebook
├── notebooks/
│   └── 02_analysis.ipynb  # experiment statistics and slide figures
└── tests/
```

## References
 
- Beaudou, Foucaud, Lorieau, Misra — *An efficient algorithm for a drone
  multidepot segment covering problem.*
- Bereg, Díaz-Báñez, Kasiuk, Pérez-Cutiño, Rodríguez — *Covering segments on a
  line with drones.* Information Processing Letters 188:106540.