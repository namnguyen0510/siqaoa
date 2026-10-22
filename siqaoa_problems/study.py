"""
study.py -- configuration, the task list, and what a run records about itself.

A cell is ``(family, ensemble, mixer, n)``.  The mixer is part of the cell
rather than a variant of it, because the endpoint scales a schedule rule needs
are a property of the ansatz: the beta an independence mixer wants is not the
beta an X mixer wants, and calibrating them together would average two different
quantities.  Every record carries the cell as ``graph_type``
(``"mis/unit-disk[independence]"``), which is the key the calibration is looked
up by and the facet the figures group on.

``--mixers X constrained`` is the default and is what "run both, whichever
suits" means concretely: every family is run with the X mixer on its penalised
QUBO, and any family that defines a feasibility-preserving mixer is run again
with that mixer on its bare objective.  Families with no constraint to preserve
contribute one cell, not two, and the run says so rather than silently
duplicating them.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

from .families import FAMILIES, family_spec
from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa.calibrate import CalibrationSpec              # noqa: E402
from siqaoa.priors import PriorSpec                       # noqa: E402
from siqaoa.rules import DEFAULT_RULES, variant_label     # noqa: E402
from siqaoa.sampling import AdaptiveSpec                  # noqa: E402

__all__ = ["ProblemConfig", "Task", "enumerate_tasks", "study_metadata",
           "expand_cells", "GENERATOR_OPTIONS"]

#: knobs passed straight through to the generators
GENERATOR_OPTIONS = ("graph_density", "clique_density", "planted_frac", "unweighted",
                     "cardinality", "risk_aversion", "knapsack_ratio",
                     "knapsack_weight_max", "clause_ratio_2", "clause_ratio_3",
                     "npp_kappa")


@dataclass
class ProblemConfig:
    """Everything a run needs, and everything it records about itself."""

    # ---- the grid
    families: tuple = ("mis",)
    ensembles: tuple = ()               # empty: every ensemble of every family
    mixers: tuple = ("X", "constrained")
    nodes: tuple = (12, 14, 16)
    depths: tuple = (4, 10, 16, 22, 28)
    n_instances: int = 10
    seed: int = 2026

    # ---- the families' own knobs
    penalty_factor: float = 1.0
    graph_density: float = 0.35
    clique_density: float = 0.60
    planted_frac: float = 0.35
    unweighted: bool = False
    cardinality: int = 0
    risk_aversion: float = 1.0
    knapsack_ratio: float = 0.5
    knapsack_weight_max: int = 8
    clause_ratio_2: float = 3.0
    clause_ratio_3: float = 4.26
    npp_kappa: float = 0.8

    # ---- tracks
    tracks: tuple = ("optimised", "sampling")
    n_samples: int = 64
    prior: str = "anchored-ramp"
    prior_depths: tuple = (1, 2, 3)
    prior_a: float = 0.0
    # wider than the MaxCut study's: a penalised QUBO and a constrained mixer
    # both sit outside the box those ranges were measured on
    prior_kappa_gamma_range: tuple = (0.20, 2.60)
    prior_kappa_beta_range: tuple = (0.10, 1.60)
    prior_stratified: bool = True
    prior_s_jitter: float = 0.08
    prior_s_shape: float = 0.12
    rules: tuple = field(default_factory=lambda: tuple(DEFAULT_RULES))
    save_all_angles: bool = False

    adaptive: bool = True
    adaptive_budget: int = 256
    adaptive_stages: int = 2
    adaptive_harmonics: int = 2
    adaptive_amp: float = 0.25
    adaptive_elite: float = 0.15

    # ---- calibration
    calibrate: bool = True
    cal_instances: int = 3
    cal_grid: tuple = (24, 18)
    cal_refine: int = 2
    cal_f_min: float = 1.80
    cal_f_max: float = 2.60
    cal_gamma_span: tuple = (0.15, 3.0)
    cal_beta_span: tuple = (0.04, 1.8)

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
    backend: str = "numba"
    workers: int = 8
    out: str = "results/problems"
    verbose: int = 1
    status_every: float = 60.0
    max_batch: int = 2048
    shots: int = 1024

    def __post_init__(self):
        self.families = tuple(self.families)
        self.ensembles = tuple(self.ensembles)
        self.mixers = tuple(self.mixers)
        self.nodes = tuple(int(v) for v in self.nodes)
        self.depths = tuple(sorted(int(v) for v in self.depths))
        self.tracks = tuple(self.tracks)
        self.rules = tuple(tuple(r) if isinstance(r, (list, tuple)) else (r, {})
                           for r in self.rules)
        for f in self.families:
            family_spec(f)
        for m in self.mixers:
            if m not in ("X", "constrained") and m not in _ALL_MIXERS:
                raise ValueError(f"unknown mixer {m!r}; use X, constrained, "
                                 f"or one of {sorted(_ALL_MIXERS)}")
        if not self.nodes or not self.depths:
            raise ValueError("the grid needs at least one size and one depth")

    # ------------------------------------------------------------- derived
    def generator_options(self) -> dict:
        return {k: getattr(self, k) for k in GENERATOR_OPTIONS}

    def prior_spec(self) -> PriorSpec:
        return PriorSpec(name=self.prior, depths=tuple(self.prior_depths), a=self.prior_a,
                         kappa_gamma_range=tuple(self.prior_kappa_gamma_range),
                         kappa_beta_range=tuple(self.prior_kappa_beta_range),
                         stratified=self.prior_stratified, s_jitter=self.prior_s_jitter,
                         s_shape=self.prior_s_shape)

    def adaptive_spec(self) -> AdaptiveSpec:
        return AdaptiveSpec(enabled=self.adaptive, budget=self.adaptive_budget,
                            stages=self.adaptive_stages, K=self.adaptive_harmonics,
                            amp=self.adaptive_amp, elite_frac=self.adaptive_elite)

    def calibration_spec(self) -> CalibrationSpec:
        return CalibrationSpec(enabled=self.calibrate, n_instances=self.cal_instances,
                               grid=tuple(self.cal_grid), refine=self.cal_refine,
                               a=self.prior_a, gamma_span=tuple(self.cal_gamma_span),
                               beta_span=tuple(self.cal_beta_span),
                               f_min=self.cal_f_min, f_max=self.cal_f_max)

    def rule_specs(self):
        return [(name, dict(opts)) for name, opts in self.rules]

    def rule_labels(self):
        return [variant_label(name, opts) for name, opts in self.rules]

    def cells(self):
        return expand_cells(self)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rules"] = [[name, dict(opts)] for name, opts in self.rules]
        for k in ("families", "ensembles", "mixers", "nodes", "depths", "tracks",
                  "prior_depths", "cal_grid", "prior_kappa_gamma_range",
                  "prior_kappa_beta_range", "cal_gamma_span", "cal_beta_span"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "ProblemConfig":
        d = dict(d)
        d["rules"] = tuple((name, dict(opts)) for name, opts in d.get("rules", ()))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


_ALL_MIXERS = {m for s in FAMILIES.values() for m in s.mixers}


def _mixers_for(family: str, wanted) -> list:
    """Expand ``constrained`` against what this family actually defines."""
    spec = family_spec(family)
    out = []
    for m in wanted:
        if m == "constrained":
            out += [x for x in spec.mixers if x != "X"]
        elif m in spec.mixers:
            out.append(m)
    seen, uniq = set(), []
    for m in out:
        if m not in seen:
            seen.add(m)
            uniq.append(m)
    return uniq


def expand_cells(cfg: ProblemConfig) -> list:
    """``[(family, ensemble, mixer, n)]`` in a fixed, reproducible order."""
    cells = []
    for family in cfg.families:
        spec = family_spec(family)
        ens = [e for e in spec.ensembles
               if not cfg.ensembles or e in cfg.ensembles]
        mixers = _mixers_for(family, cfg.mixers)
        for e in ens:
            for m in mixers:
                for n in cfg.nodes:
                    if family == "mis" and e == "3-regular" and n % 2:
                        continue                      # a 3-regular graph needs even n
                    if family == "vertex-cover" and e == "3-regular" and n % 2:
                        continue
                    cells.append((family, e, m, int(n)))
    return cells


@dataclass(frozen=True)
class Task:
    track: str
    family: str
    ensemble: str
    mixer: str
    n: int
    instance: int

    @property
    def key(self) -> str:
        return (f"{self.track}|{self.family}|{self.ensemble}|{self.mixer}"
                f"|n{self.n}|i{self.instance:03d}")


def enumerate_tasks(cfg: ProblemConfig) -> list:
    return [Task(track=track, family=f, ensemble=e, mixer=m, n=n, instance=i)
            for track in cfg.tracks
            for (f, e, m, n) in expand_cells(cfg)
            for i in range(cfg.n_instances)]


def study_metadata(cfg: ProblemConfig) -> dict:
    """What the run writes to ``study.json`` before it computes anything."""
    import platform
    import sys
    import time

    import numpy as np

    cells = expand_cells(cfg)
    fam_rows = []
    for family in cfg.families:
        s = family_spec(family)
        fam_rows.append(dict(key=s.key, label=s.label, description=s.description,
                             ensembles=list(s.ensembles), mixers=_mixers_for(family, cfg.mixers),
                             constrained=s.constrained, sense=s.sense,
                             citation=s.citation))
    return dict(
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config=cfg.to_dict(),
        families=fam_rows,
        design=dict(cells=len(cells), nodes=list(cfg.nodes), depths=list(cfg.depths),
                    instances_per_cell=cfg.n_instances,
                    instances=len(cells) * cfg.n_instances,
                    tasks=len(enumerate_tasks(cfg)),
                    cell_keys=[f"{f}/{e}[{m}]|n{n}" for f, e, m, n in cells]),
        metrics=dict(
            ar="normalised gain (mu_E - <E>) / (mu_E - E_opt): 0 at the ansatz's "
               "own uniform state, 1 at the optimum",
            ar_feasible="the same ratio restricted to the feasible subspace",
            ar_minmax="(E_max - <E>) / (E_max - E_min) in physical units",
            p_opt="probability of a reachable, feasible, objective-optimal state",
            p_feas="probability the measured assignment satisfies the constraints",
            obj_gap_feasible="relative gap of the feasible-conditioned objective",
            T_p="sum |gamma| + |beta| on the symmetry-canonical schedule",
            tts99="T_p * repetitions to 99% success",
            tts_layers="p / p_opt (Apte et al. Eq. 2)",
            tts_calls="circuits the protocol spent * repetitions to 99% success"),
        convention=dict(
            cost="H_C = (mu_E - E) / sigma_E, maximised, with e^{-i gamma H_C} per layer",
            energy="objective + lambda * penalty for the X mixer; objective alone "
                   "for a constrained mixer",
            penalty="the smallest weight verified to preserve the constrained "
                    "optimum on that instance, times --penalty-factor",
            statistics="mu_E and sigma_E are taken over the states the mixer can "
                       "reach, so sigma_E(H_C) = 1 for every family"),
        environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                         platform=platform.platform(), cpu_count=os.cpu_count()),
    )
