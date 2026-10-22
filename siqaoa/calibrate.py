"""
calibrate.py -- measuring where the ramp's two endpoints sit, per cell.

Why this is a phase of the study rather than a constant
-------------------------------------------------------
The Sampling track's schedules are ramps pinned at gamma(0) = 0,
gamma(1) = gamma_end, beta(0) = beta_end, beta(1) = 0.  Scanning those two
endpoints on real instances shows that the ramp is extremely strong when they
are right and very poor when they are not, and that no single value is right
everywhere: gamma_end / (pi/sigma_E) ranges over roughly [0.65, 1.00] and
beta_end / (pi/2) over [0.27, 0.60], drifting with n, with p, with the graph
type and between instances.

So the two scales are measured per cell (graph type, n, p) and the Sampling
track draws within the measured range instead of a wide global one.  At a fixed
budget S that concentrates every draw where the optimum actually is.

Held-out instances
------------------
Calibration instances are drawn from a SeedSequence stream that is disjoint
from the benchmark stream (``spawn_key`` differs), so no instance that is
scored was ever used to choose the range.  This is the protocol LINXFER uses
for its transfer coefficients: fit on a separate draw from the same ensemble,
apply zero-shot.  The circuits it costs are counted and reported
(``calibration_evals``, and amortised per instance in the summary), never
hidden.

What is measured
----------------
For each calibration instance and each depth, a two-stage scan of the bare ramp

    gamma_m = gamma_end * t^gamma_m,    beta_m = beta_end * (1 - t^beta_m)

over (gamma_end, beta_end): a coarse geometric grid, then a refinement around
its argmax.  The scan is over the *ramp only*; no interpolation rule and no
sampled layer is involved, so what comes out is a property of the cell, not of
any method being benchmarked.

The two scales are reported relative to their reference (``anchors.py``):

    kappa_gamma = gamma_end / (pi / sigma_E)        kappa_beta = beta_end / (pi/2)

and aggregated over the calibration instances as a geometric mean with a
multiplicative spread.  The search range handed to the prior is

    [gmean / f, gmean * f],
    f = clip(exp(f_sigma * std(log kappa) * sqrt(1 + 1/m)), f_min, f_max)

with m the number of calibration instances.  The sqrt factor is the prediction
correction: the range has to cover where a *new* instance's optimum will fall,
not where the mean of m of them falls.

How wide, measured
------------------
The floor ``f_min`` is not a safety margin, it is the answer to a measurement.
Sweeping the box width at a fixed budget of S = 24 draws, mean AR over all 16
rules and 6 instances:

    cell                     wide   1.15   1.25   1.45   1.70   2.00   2.50
    3-regular p=10         0.9594 0.9272 0.9421 0.9558 0.9621 0.9640 0.9627
    weighted-3-reg p=16    0.9633 0.9377 0.9515 0.9626 0.9645 0.9659 0.9636
    erdos-renyi p=10       0.9505 0.9336 0.9411 0.9463 0.9488 0.9513 0.9517

A narrow box is much worse than no calibration at all: three calibration
instances routinely agree to within a few per cent while the benchmark
instances' own optima spread over tens of per cent, so a width taken literally
from the calibration sample excludes the optimum of most instances it is then
applied to.  Around f = 2 the box is tight enough to concentrate the draws and
loose enough to contain them, and it beats the uncalibrated range in every cell.
What calibration buys is therefore the *centre*, not the narrowing.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .anchors import anchors_for
from .rules.anchored import ramp_schedule

__all__ = ["CalibrationSpec", "CellCalibration", "scan_endpoints",
           "calibrate_cell", "calibration_instances", "Calibration"]


@dataclass
class CalibrationSpec:
    """Configuration of the calibration phase."""

    enabled: bool = True
    n_instances: int = 3            # held-out instances per (graph type, n)
    grid: tuple = (24, 18)          # coarse (gamma, beta) grid
    refine: int = 2                 # refinement rounds, 11 x 11 each
    a: float = 0.5                  # grid offset; matches the anchored rules
    gamma_span: tuple = (0.20, 2.5)  # coarse scan, relative to the reference
    beta_span: tuple = (0.05, 1.3)
    f_min: float = 1.80             # narrowest search range around the estimate
    f_max: float = 2.60             # widest
    f_sigma: float = 2.5            # spread multiplier (see _aggregate)
    extra: dict = field(default_factory=dict)

    def describe(self) -> dict:
        return dict(enabled=self.enabled, n_instances=self.n_instances,
                    grid=list(self.grid), refine=self.refine, a=self.a,
                    gamma_span=list(self.gamma_span), beta_span=list(self.beta_span),
                    f_min=self.f_min, f_max=self.f_max, f_sigma=self.f_sigma,
                    **self.extra)


@dataclass
class CellCalibration:
    """The measured endpoint scales of one (graph type, n, p) cell."""

    graph_type: str
    n: int
    p: int
    kappa_gamma: float
    kappa_beta: float
    kappa_gamma_range: tuple
    kappa_beta_range: tuple
    ar_mean: float
    n_instances: int
    n_evals: int
    seconds: float
    per_instance: list = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.graph_type}|{self.n}|{self.p}"

    def to_dict(self) -> dict:
        return dict(graph_type=self.graph_type, n=self.n, p=self.p,
                    kappa_gamma=self.kappa_gamma, kappa_beta=self.kappa_beta,
                    kappa_gamma_range=list(self.kappa_gamma_range),
                    kappa_beta_range=list(self.kappa_beta_range),
                    ar_mean=self.ar_mean, n_instances=self.n_instances,
                    n_evals=self.n_evals, seconds=self.seconds,
                    per_instance=self.per_instance)

    @classmethod
    def from_dict(cls, d: dict) -> "CellCalibration":
        d = dict(d)
        d["kappa_gamma_range"] = tuple(d["kappa_gamma_range"])
        d["kappa_beta_range"] = tuple(d["kappa_beta_range"])
        return cls(**d)


class Calibration:
    """A lookup from cell to :class:`CellCalibration`, with a safe fallback."""

    def __init__(self, cells=None, fallback_gamma=(0.35, 1.60), fallback_beta=(0.20, 1.10)):
        self.cells = {c.key: c for c in (cells or [])}
        self.fallback_gamma = tuple(fallback_gamma)
        self.fallback_beta = tuple(fallback_beta)

    def __len__(self) -> int:
        return len(self.cells)

    def get(self, graph_type: str, n: int, p: int) -> CellCalibration | None:
        return self.cells.get(f"{graph_type}|{int(n)}|{int(p)}")

    def ranges(self, graph_type: str, n: int, p: int):
        """``(kappa_gamma_range, kappa_beta_range)``; the global default if uncalibrated."""
        c = self.get(graph_type, n, p)
        if c is None:
            return self.fallback_gamma, self.fallback_beta
        return c.kappa_gamma_range, c.kappa_beta_range

    def evals(self, graph_type: str, n: int, p: int) -> int:
        c = self.get(graph_type, n, p)
        return 0 if c is None else int(c.n_evals)

    def to_dict(self) -> dict:
        return dict(fallback_gamma=list(self.fallback_gamma),
                    fallback_beta=list(self.fallback_beta),
                    cells=[c.to_dict() for c in self.cells.values()])

    @classmethod
    def from_dict(cls, d: dict) -> "Calibration":
        return cls([CellCalibration.from_dict(x) for x in d.get("cells", [])],
                   tuple(d.get("fallback_gamma", (0.35, 1.60))),
                   tuple(d.get("fallback_beta", (0.20, 1.10))))


# ============================================================================
#  Instances
# ============================================================================
def calibration_instances(graph_type: str, n: int, count: int, seed: int,
                          er_p: float = 0.5) -> list:
    """Held-out instances, from a stream disjoint from the benchmark ensemble.

    ``make_ensemble`` seeds from ``[seed, type_index, n]``; this seeds from
    ``[seed, type_index, n, CALIBRATION_STREAM]``, a different SeedSequence
    entropy vector, so the two sets of graphs never coincide.
    """
    from .instances import GRAPH_TYPES, make_instance

    CALIBRATION_STREAM = 0xCA11B
    ss = np.random.SeedSequence([int(seed), sorted(GRAPH_TYPES).index(graph_type),
                                 int(n), CALIBRATION_STREAM])
    rng = np.random.default_rng(ss)
    tag = {"3-regular": "u3r", "weighted-3-regular": "w3r", "erdos-renyi": "wer"}[graph_type]
    return [make_instance(graph_type, n, rng, f"{tag}_n{n}_cal{i:02d}", er_p, seed)
            for i in range(int(count))]


# ============================================================================
#  The scan
# ============================================================================
def scan_endpoints(engine, p: int, ref_gamma: float, ref_beta: float,
                   spec: CalibrationSpec):
    """Two-stage scan of (gamma_end, beta_end).  Returns ``(kg, kb, ar)``."""
    p = int(p)

    def _grid(g_lo, g_hi, b_lo, b_hi, ng, nb):
        ges = np.geomspace(max(g_lo, 1e-6), g_hi, ng)
        bes = np.geomspace(max(b_lo, 1e-6), b_hi, nb)
        G, B = [], []
        for ge in ges:
            for be in bes:
                g, b = ramp_schedule(p, ge, be, spec.a)
                G.append(g)
                B.append(b)
        ar = engine.ar(np.array(G), np.array(B))
        k = int(np.argmax(ar))
        return float(ges[k // nb]), float(bes[k % nb]), float(ar.max())

    ng, nb = int(spec.grid[0]), int(spec.grid[1])
    ge, be, ar = _grid(spec.gamma_span[0] * ref_gamma, spec.gamma_span[1] * ref_gamma,
                       spec.beta_span[0] * ref_beta, spec.beta_span[1] * ref_beta, ng, nb)
    width = 1.6
    for _ in range(int(spec.refine)):
        ge, be, ar = _grid(ge / width, ge * width, be / width, be * width, 11, 11)
        width = 1.0 + (width - 1.0) / 2.5
    return ge / ref_gamma, be / ref_beta, ar


def _aggregate(values, spec: CalibrationSpec):
    """Geometric mean and a multiplicative search range around it."""
    v = np.asarray([x for x in values if np.isfinite(x) and x > 0], float)
    if v.size == 0:
        return 1.0, (1.0 / spec.f_max, spec.f_max)
    logs = np.log(v)
    centre = float(np.exp(logs.mean()))
    m = v.size
    spread = float(logs.std(ddof=1)) if m > 1 else 0.0
    spread *= math.sqrt(1.0 + 1.0 / m)          # cover a new instance, not the mean
    f = float(np.clip(math.exp(spec.f_sigma * spread), spec.f_min, spec.f_max))
    return centre, (centre / f, centre * f)


def calibrate_cell(graph_type: str, n: int, p: int, spec: CalibrationSpec,
                   seed: int, er_p: float = 0.5, backend: str = "qiskit",
                   anchor: str = "auto", max_batch: int = 2048,
                   progress=None) -> CellCalibration:
    """Measure one cell on ``spec.n_instances`` held-out instances."""
    from .engine import QAOAEngine

    t0 = time.perf_counter()
    insts = calibration_instances(graph_type, n, spec.n_instances, seed, er_p)
    rows, n_evals = [], 0
    for i, inst in enumerate(insts):
        if progress is not None:
            progress.stage(f"p={p}: calibration instance {i + 1}/{len(insts)}")
        eng = QAOAEngine(inst, backend=backend, max_batch=max_batch)
        ref = anchors_for(inst, anchor)
        kg, kb, ar = scan_endpoints(eng, p, ref.gamma_end, ref.beta_end, spec)
        n_evals += int(eng.n_evaluations)
        rows.append(dict(instance=inst.name, sigma_E=inst.sigma_E,
                         kappa_gamma=kg, kappa_beta=kb, ar=ar,
                         gamma_end=kg * ref.gamma_end, beta_end=kb * ref.beta_end,
                         reference=ref.resolved))

    kg_c, kg_r = _aggregate([r["kappa_gamma"] for r in rows], spec)
    kb_c, kb_r = _aggregate([r["kappa_beta"] for r in rows], spec)
    cal = CellCalibration(
        graph_type=graph_type, n=int(n), p=int(p),
        kappa_gamma=kg_c, kappa_beta=kb_c,
        kappa_gamma_range=kg_r, kappa_beta_range=kb_r,
        ar_mean=float(np.mean([r["ar"] for r in rows])) if rows else float("nan"),
        n_instances=len(rows), n_evals=n_evals,
        seconds=time.perf_counter() - t0, per_instance=rows)
    if progress is not None:
        progress.result(f"p={p}: kappa_gamma {kg_c:.3f} in [{kg_r[0]:.3f}, {kg_r[1]:.3f}], "
                        f"kappa_beta {kb_c:.3f} in [{kb_r[0]:.3f}, {kb_r[1]:.3f}], "
                        f"ramp AR {cal.ar_mean:.4f}, {n_evals} circuits")
    return cal
