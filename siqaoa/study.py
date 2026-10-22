"""
study.py -- the study configuration, its cells and its metadata.

A *cell* is one (graph type, n, p).  The default grid is

    graph types   3-regular, weighted-3-regular, erdos-renyi
    n             12, 16, 18
    p             4, 10, 16, 22, 28, 34, 40
    instances     10 per (graph type, n)

which is 63 cells, 90 instances and 630 (cell, instance) pairs, each of which is
run under both protocols.

A *task* is the unit of parallel work: one (track, graph type, n, instance).
The Optimised track cannot be split across depths because its ladder is
sequential, and the Sampling track is not split either so that one draw of the
prior is shared by every depth, which is what makes the depth trend of a rule a
trend rather than seven independent experiments.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field

from .adaptive import AdaptiveSpec
from .calibrate import CalibrationSpec
from .instances import GRAPH_TYPES, make_ensemble
from .priors import PriorSpec
from .rules import DEFAULT_RULES, build_rules

__all__ = ["StudyConfig", "Task", "enumerate_tasks", "study_metadata", "TAG"]

TAG = {"3-regular": "u3r", "weighted-3-regular": "w3r", "erdos-renyi": "wer"}


@dataclass
class StudyConfig:
    """Every knob of a run.  Serialised verbatim into ``study.json``."""

    # ---- the grid
    nodes: tuple = (12, 16, 18)
    depths: tuple = (4, 10, 16, 22, 28, 34, 40)
    graph_types: tuple = ("3-regular", "weighted-3-regular", "erdos-renyi")
    n_instances: int = 10
    er_p: float = 0.5
    seed: int = 2026

    # ---- tracks
    tracks: tuple = ("optimised", "sampling")

    # ---- sampling track
    n_samples: int = 64
    prior: str = "anchored-ramp"
    prior_depths: tuple = (1, 2, 3)
    #: 0.0 is LogINTERP's own staggered grid; every rule then reads the sampled
    #: layers at the times LogINTERP assigns them
    prior_a: float = 0.0
    prior_kappa_gamma_range: tuple = (0.35, 1.60)
    prior_kappa_beta_range: tuple = (0.20, 1.10)
    prior_stratified: bool = True
    prior_s_jitter: float = 0.08
    prior_s_shape: float = 0.12
    rules: tuple = field(default_factory=lambda: tuple(DEFAULT_RULES))
    save_all_angles: bool = False

    # ---- the adaptive sampler (Sampling track)
    adaptive: bool = True
    adaptive_budget: int = 256
    adaptive_stages: int = 2
    adaptive_harmonics: int = 2
    adaptive_amp: float = 0.25
    adaptive_elite: float = 0.15

    # ---- calibration of the endpoint scales (Sampling track)
    calibrate: bool = True
    cal_instances: int = 3
    cal_grid: tuple = (24, 18)
    cal_refine: int = 2
    cal_f_min: float = 1.80
    cal_f_max: float = 2.60

    # ---- anchors
    anchor: str = "auto"
    kappa_gamma: float = 1.0
    kappa_beta: float = 1.0

    # ---- optimised track
    optimizer: str = "COBYLA"
    ladder: str = "sweep"
    budget_scale: int = 200
    budget_cap: int = 20_000
    opt_restarts: int = 2
    trace_max: int = 256

    # ---- execution
    backend: str = "qiskit"
    workers: int = 8
    out: str = "results"
    verbose: int = 1
    status_every: float = 60.0
    max_batch: int = 2048

    def __post_init__(self):
        self.nodes = tuple(int(x) for x in self.nodes)
        self.depths = tuple(sorted(int(x) for x in self.depths))
        self.graph_types = tuple(self.graph_types)
        self.tracks = tuple(self.tracks)
        self.prior_depths = tuple(int(x) for x in self.prior_depths)
        self.cal_grid = tuple(int(x) for x in self.cal_grid)
        self.prior_kappa_gamma_range = tuple(float(x) for x in self.prior_kappa_gamma_range)
        self.prior_kappa_beta_range = tuple(float(x) for x in self.prior_kappa_beta_range)
        for g in self.graph_types:
            if g not in GRAPH_TYPES:
                raise ValueError(f"unknown graph type {g!r}; choose from {sorted(GRAPH_TYPES)}")
        for t in self.tracks:
            if t not in ("optimised", "sampling"):
                raise ValueError(f"unknown track {t!r}")
        if self.workers < 1 or self.workers > 64:
            raise ValueError("workers must be between 1 and 64")

    # ------------------------------------------------------------ derived
    def prior_spec(self) -> PriorSpec:
        return PriorSpec(name=self.prior, depths=self.prior_depths, a=self.prior_a,
                         kappa_gamma_range=self.prior_kappa_gamma_range,
                         kappa_beta_range=self.prior_kappa_beta_range,
                         stratified=self.prior_stratified,
                         s_jitter=self.prior_s_jitter, s_shape=self.prior_s_shape)

    def adaptive_spec(self) -> AdaptiveSpec:
        return AdaptiveSpec(enabled=self.adaptive, budget=self.adaptive_budget,
                            stages=self.adaptive_stages, K=self.adaptive_harmonics,
                            amp=self.adaptive_amp, elite_frac=self.adaptive_elite)

    def calibration_spec(self) -> CalibrationSpec:
        return CalibrationSpec(enabled=self.calibrate, n_instances=self.cal_instances,
                               grid=self.cal_grid, refine=self.cal_refine,
                               a=0.5, f_min=self.cal_f_min, f_max=self.cal_f_max)

    def rule_specs(self):
        return [(n, dict(c)) for n, c in self.rules]

    def rule_labels(self):
        return [lab for lab, _ in build_rules(self.rule_specs())]

    def cells(self):
        return [(g, n, p) for g in self.graph_types for n in self.nodes for p in self.depths]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rules"] = [[n, dict(c)] for n, c in self.rules]
        for k in ("nodes", "depths", "graph_types", "tracks", "prior_depths",
                  "prior_kappa_gamma_range", "prior_kappa_beta_range", "cal_grid"):
            d[k] = list(getattr(self, k))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "StudyConfig":
        d = dict(d)
        d["rules"] = tuple((n, dict(c)) for n, c in d.get("rules", DEFAULT_RULES))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass(frozen=True)
class Task:
    track: str
    graph_type: str
    n: int
    instance: int

    @property
    def key(self) -> str:
        return f"{self.track}|{TAG[self.graph_type]}|n{self.n}|i{self.instance:03d}"


def enumerate_tasks(cfg: StudyConfig) -> list[Task]:
    """Every unit of parallel work, heaviest first so the pool drains evenly."""
    tasks = [Task(track, g, n, i)
             for track in cfg.tracks
             for g in cfg.graph_types
             for n in cfg.nodes
             for i in range(cfg.n_instances)]
    # the Optimised track at large n dominates the wall clock; start it first
    return sorted(tasks, key=lambda t: (t.track != "optimised", -t.n, t.graph_type, t.instance))


def build_instances(cfg: StudyConfig) -> dict:
    """``{(graph_type, n): [MaxCutInstance, ...]}`` for the whole study."""
    return {(g, n): make_ensemble(g, n, cfg.n_instances, cfg.seed, cfg.er_p)
            for g in cfg.graph_types for n in cfg.nodes}


def study_metadata(cfg: StudyConfig, instances: dict) -> dict:
    """Everything needed to reproduce and to interpret the run."""
    try:
        import qiskit
        import qiskit_aer
        qk = dict(qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__)
    except Exception as exc:
        qk = dict(qiskit=f"unavailable: {exc}")
    import numpy
    import scipy
    import networkx

    from . import __version__

    cells = cfg.cells()
    per_ensemble = {}
    for (g, n), lst in sorted(instances.items()):
        per_ensemble[f"{TAG[g]}_n{n}"] = dict(
            graph_type=g, n=n, count=len(lst),
            c_max=[x.c_max for x in lst],
            e_min=[x.e_min for x in lst],
            n_edges=[x.n_edges for x in lst],
            sigma_E=[x.sigma_E for x in lst],
            n_optimal=[x.meta["n_optimal"] for x in lst],
            random_guess_ar=[x.meta["random_guess_ar"] for x in lst],
            names=[x.name for x in lst],
        )

    return dict(
        siqaoa_version=__version__,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config=cfg.to_dict(),
        design=dict(
            n_cells=len(cells),
            cells=[dict(graph_type=g, n=n, p=p) for g, n, p in cells],
            n_instances_total=sum(len(v) for v in instances.values()),
            n_tasks=len(enumerate_tasks(cfg)),
            rule_labels=cfg.rule_labels(),
            prior=cfg.prior_spec().describe(),
            adaptive=cfg.adaptive_spec().describe(),
            calibration=cfg.calibration_spec().describe(),
        ),
        ground_truth=dict(
            method="exhaustive enumeration of all 2^n assignments",
            reported=["c_max (maximum cut)", "e_min = -c_max (minimum Ising cost)",
                      "optimal_states (every optimal bitstring, complements included)"],
        ),
        metrics=dict(
            ar="<H_C> / C_max (Zhou et al. Eq. 6)",
            p_opt="probability of an optimal cut, summed over all optimal bitstrings",
            tts99="T_p * max(1, ln(0.01)/ln(1 - p_opt)) on symmetry-canonical angles (Zhou et al. Eq. 12)",
            tts_layers="p / p_opt (Apte et al. Eq. 2)",
            tts_calls="circuits the protocol spent * repetitions to 99% success",
        ),
        convention=dict(
            state="prod_l e^{-i beta_l H_B} e^{-i gamma_l H_C} |+>^n",
            H_C="sum_(i,j) w_ij (1 - Z_i Z_j)/2, maximised",
            H_B="sum_j X_j",
            gates="RZZ(-w_ij gamma) per edge, RX(2 beta) per qubit",
            bit_order="bit q of the basis index = vertex q = Qiskit qubit q",
        ),
        ensembles=per_ensemble,
        environment=dict(
            python=sys.version.split()[0], platform=platform.platform(),
            machine=platform.machine(), cpu_count=os.cpu_count(),
            numpy=numpy.__version__, scipy=scipy.__version__, networkx=networkx.__version__,
            **qk),
    )


def write_metadata(path: str, meta: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1, default=float)
