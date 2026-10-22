# siQAOA

Sampling-interpolation QAOA for MaxCut. Two protocols on the same instances, depths and metrics.

**Optimised** — COBYLA on the 2p angles, warm started along an INTERP ladder.
**Sampling** — S parameter sets drawn from a prior at p = 1, 2, 3, expanded to depth q by an
interpolation rule. No cost function is optimised. The only circuits spent are the S used to
score the S expanded schedules, and the best is reported.

Before the benchmark, a **calibration phase** measures each cell's two endpoint scales on
held-out instances and hands the result to the sampler. It is cached, so it is paid once per
`--out`, and its cost is amortised into the reported `tts_calls` rather than hidden.

The exact optimum of every instance is known by exhaustive enumeration, so the approximation
ratio is exact rather than relative to a heuristic bound. Qiskit Aer is the reference simulator;
the JIT-compiled kernels that run by default reproduce it to 1e-16 and are 3-7x faster at the
sizes in the grid (see **Backends**).

```
siqaoa/
  instances.py   3-regular / weighted-3-regular / Erdos-Renyi graphs + brute-force optimum
  engine.py      four interchangeable statevector backends, metrics, angle canonicalisation
  kernels.py     the numba kernels behind backend='numba'; fastmath off, exact to 1e-16
  anchors.py     the endpoint conventions gamma(1) = gamma_end, beta(0) = beta_end
  calibrate.py   measuring those endpoints per cell, on held-out instances
  adaptive.py    the two-stage sampler: enriched family + cross-entropy refit
  gp.py          compact Matern-5/2 Gaussian process, hyperparameters by marginal likelihood
  priors.py      the Sampling track's priors, including the endpoint search
  rules/         one expansion rule per parameterisation (base, interp, basis, anchored, bayesint)
  optimise.py    the Optimised track
  sampling.py    the Sampling track
  study.py       configuration, cells, metadata
  runner.py      resumable process-pool runner (up to 64 workers)
  progress.py    progress events
  report.py      the Cell / Method / Protocol / Score table
  figdata.py     loads a run directory: records, draws, calibration, instances
  figstyle.py    the house palette and how 17 methods get encoded
  figures.py     every figure built from the saved records
  figures_landscape.py  the figures that re-evaluate circuits
run_study.py         the benchmark driver
make_plots.py        every comparison figure, from a run directory
calibrate_anchors.py where the endpoints of the ramp actually sit
smoke_test.py        the small cell, end to end
theory/              formal results, proofs and their numerical validation (see theory/README.md)
tests/               113 tests: every backend vs Qiskit, every rule's equations, both tracks, calibration, reporting
```

## Install and run

```bash
pip install -r requirements.txt

python smoke_test.py --fresh               # n = 8, p = 12, S = 5, 2 instances, both tracks
python run_study.py --workers 64 --out results/main       # calibrate, then the full grid
python run_study.py --list-methods
python run_study.py --report-only --out results/main      # rebuild tables, recompute nothing
python run_study.py --no-calibrate --out results/nocal    # skip calibration, use global ranges
```

The default grid is the one in the brief: n = 12, 16, 18; p = 4, 10, 16, 22, 28, 34, 40;
3-regular, weighted-3-regular and Erdos-Renyi; 10 instances per (type, n). That is 63 cells,
90 instances and 180 tasks. Runs are resumable — rerun the same command and finished tasks are
skipped. Use a new `--out` for a new configuration; the runner refuses to mix two in one
directory.

## Figures

```bash
python make_plots.py results/main               # all 28, into results/main/figures
python make_plots.py results/main --list
python make_plots.py results/main --group compare protocol
python make_plots.py results/main --only ranking pareto gamma_beta_trend
python make_plots.py results/main --format png --dpi 200
python make_plots.py results/main --no-landscapes     # skip the ones that re-simulate
```

| group | figures |
|---|---|
| `instance` | the graphs with an optimal cut `[old]`, the calibration per cell, a one-page overview |
| `schedule` | gamma/beta against layer with box, trend and 95% CI `[old]`; the same on normalised time; per-method schedules `[old]`; the LogINTERP staggered axis `[old]` |
| `compare` | ranked bars per cell; method x cell heat maps; depth sweep `[old]`; AR and p_opt `[old]`; paired difference against LogINTERP with bootstrap CI `[old]`; pairwise win rate `[old]`; ECDF `[old]`; AR distributions `[old]`; paired scatter |
| `protocol` | quality against circuits spent; cost per protocol; COBYLA convergence `[old]` |
| `sampler` | return on the sampling budget; selection value; the endpoint search scored by AR |
| `landscape` | p=1 landscape `[old]`; trajectories over it `[old]`; the endpoint plane by depth `[old]`; level-set overlap `[old]`; flatness against depth `[old]` |

## Output

All under `--out`:

| file | contents |
|---|---|
| `study.json` | full configuration, design, per-ensemble instance summaries, versions, conventions |
| `instances/*.json` | every instance with its edges, `c_max`, `e_min` and all optimal bitstrings |
| `records.jsonl` | one row per (task, method, depth): metrics, costs, **full gamma and beta**, per-draw ARs, drawn endpoints |
| `base_sets.jsonl` | every drawn base set and its endpoints — the Sampling track's input |
| `calibration.json` | each cell's measured endpoint scales, search range, per-instance detail and cost |
| `summary_best.csv` | the winning method of each (cell, protocol), its score and its margin over the runner-up |
| `summary_table.csv` | **Cell / Method / Protocol / Score**, aggregated over instances |
| `summary_by_cell.csv` | the same pivoted, cells across the top |
| `summary_vs_loginterp.csv` | per cell, each rule's delta against LogINTERP and the fraction of its gap closed |
| `progress.log`, `errors.jsonl` | the full progress stream; any failed task with its traceback |

The Optimised track also saves a thinned optimisation trajectory per depth (every improvement of
the best-so-far objective, down-sampled to `--trace-max` points, each with its angles).

Aggregation is the median over the instances of a cell, because the AR distribution over instances
is skewed and one hard instance should not decide a method. Mean, standard error and range are
carried alongside and every per-instance number stays in `records.jsonl`.

## Backends

`--backend` selects the simulator. The default is `auto`: the numba kernels when numba is
installed, Qiskit Aer otherwise.

| backend | what it is |
|---|---|
| `numba` | `siqaoa/kernels.py`, a JIT-compiled state evolution. The default when available. |
| `qiskit` | Aer's statevector method with batched parameter binds. The reference. |
| `numpy` | the same unitary by vectorised algebra, no JIT. |
| `qulacs` | the same circuit on qulacs; selectable through the API, not through `run_study.py`. |

Measured on one core, seconds per evaluated angle set, ratio against Aer:

| graph | n | p = 4 | p = 16 | p = 40 |
|---|---|---|---|---|
| 3-regular | 12 | 21.1× | 19.9× | 20.9× |
| 3-regular | 14 | 11.4× | 11.2× | 10.5× |
| 3-regular | 16 | 7.1× | 6.4× | 6.4× |
| 3-regular | 18 | 7.1× | 6.5× | 6.2× |
| weighted-3-regular | 16 | 3.8× | 3.3× | 3.4× |
| weighted-3-regular | 18 | 3.4× | 3.2× | 3.0× |

Against `numpy` the gain is 4.3–5.4× unweighted and 2.5–3.2× weighted. Weighted graphs gain less
because their cut values are all distinct, so the cost layer costs `2^n` complex exponentials per
layer instead of `|E| + 1`; on an unweighted graph the distinct values are tabulated and gathered,
which is exact and about three orders of magnitude fewer transcendentals.

**On exactness.** `fastmath` is off. It would let the compiler reassociate floating-point
operations, which changes the last bits and makes them depend on the compiler version. With it off
the kernel agrees with Aer to **1.2e-16** in the probabilities and 7.3e-15 in the AR, measured over
3-regular, weighted-3-regular and Erdos-Renyi at n = 12–16 and p = 1–40, batched and single. The
threaded kernel is bit-identical to the serial one. `tests/test_engine.py` asserts agreement with
Aer to 1e-10 and serial/parallel equality exactly.
* **Which source set a rule expands.** `source="top"` (the deepest sampled) everywhere, except
  `A-LogINTERP-BMA`, which averages over all of them.
