"""
study.py -- the configuration of a QOBLIB run, its tasks and its metadata.

The protocol knobs are siqaoa's, with siqaoa's defaults, so a QOBLIB row and a
MaxCut row of ``run_study.py`` mean the same thing: the same 16 one-shot rules
plus the adaptive sampler ``siQAOA`` on the Sampling track, the same COBYLA
INTERP ladder on the Optimised track, the same prior, the same budgets.  What
changes is where the instances come from and how the calibration phase finds
held-out instances (see ``calibration.py``).

A *cell* is (class, n, p), where the class is one QOBLIB formulation (and
subset, for Birkhoff), e.g. ``01-marketsplit/binary_unconstrained``.  A *task*
is (track, instance), exactly as in ``run_study.py``.
"""
from __future__ import annotations

import os
import platform
import sys
import time
from dataclasses import asdict, dataclass, field

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa.adaptive import AdaptiveSpec            # noqa: E402
from siqaoa.calibrate import CalibrationSpec        # noqa: E402
from siqaoa.priors import PriorSpec                 # noqa: E402
from siqaoa.rules import DEFAULT_RULES, build_rules  # noqa: E402

__all__ = ["QoblibConfig", "QTask", "enumerate_tasks", "study_metadata"]

_TUPLES = ("families", "models", "depths", "tracks", "prior_depths",
           "prior_kappa_gamma_range", "prior_kappa_beta_range", "cal_grid",
           "cal_gamma_span", "cal_beta_span")


@dataclass
class QoblibConfig:
    """Every knob of a QOBLIB run.  Serialised verbatim into ``study.json``."""

    # ---- where things are (not part of the configuration identity)
    qoblib_root: str = ""
    pylotus5_path: str = ""

    # ---- which instances, and how they become a cost
    families: tuple = ()
    models: tuple = ()
    pattern: str = ""
    policy: str = "tight"
    hubo: str = "auto"
    penalty_factor: float = 1.0
    min_qubits: int = 8
    max_qubits: int = 20
    keep_separable: bool = False
    scan_max_kb: int = 256

    # ---- the grid
    depths: tuple = (4, 10, 16, 22, 28, 34, 40)
    seed: int = 2026
    tracks: tuple = ("optimised", "sampling")

    # ---- sampling track (siqaoa defaults)
    n_samples: int = 64
    prior: str = "anchored-ramp"
    prior_depths: tuple = (1, 2, 3)
    prior_a: float = 0.0
    prior_kappa_gamma_range: tuple = (0.35, 1.60)
    prior_kappa_beta_range: tuple = (0.20, 1.10)
    prior_stratified: bool = True
    prior_s_jitter: float = 0.08
    prior_s_shape: float = 0.12
    rules: tuple = field(default_factory=lambda: tuple(DEFAULT_RULES))
    save_all_angles: bool = False

    # ---- the adaptive sampler, siQAOA
    adaptive: bool = True
    adaptive_budget: int = 256
    adaptive_stages: int = 2
    adaptive_harmonics: int = 2
    adaptive_amp: float = 0.25
    adaptive_elite: float = 0.15

    # ---- calibration: leave-one-out within a class
    calibrate: bool = True
    cal_window: int = 0
    cal_grid: tuple = (24, 18)
    cal_refine: int = 2
    cal_f_min: float = 1.80
    cal_f_max: float = 2.60
    #: coarse scan span of kappa_gamma / kappa_beta; siqaoa's MaxCut defaults
    cal_gamma_span: tuple = (0.20, 2.5)
    cal_beta_span: tuple = (0.05, 1.3)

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

    # ---- metrics
    shots: int = 1024

    # ---- execution
    backend: str = "numba"
    workers: int = 8
    out: str = "results/qoblib"
    verbose: int = 1
    status_every: float = 60.0
    max_batch: int = 2048

    def __post_init__(self):
        for k in _TUPLES:
            v = getattr(self, k)
            setattr(self, k, tuple(v) if v is not None else ())
        self.depths = tuple(sorted(int(p) for p in self.depths))
        self.prior_depths = tuple(int(p) for p in self.prior_depths)
        self.cal_grid = tuple(int(x) for x in self.cal_grid)
        self.cal_gamma_span = tuple(float(x) for x in self.cal_gamma_span)
        self.cal_beta_span = tuple(float(x) for x in self.cal_beta_span)
        self.prior_kappa_gamma_range = tuple(float(x) for x in self.prior_kappa_gamma_range)
        self.prior_kappa_beta_range = tuple(float(x) for x in self.prior_kappa_beta_range)
        for t in self.tracks:
            if t not in ("optimised", "sampling"):
                raise ValueError(f"unknown track {t!r}")
        if self.policy not in ("tight", "generic"):
            raise ValueError("policy must be 'tight' or 'generic'")
        if self.hubo not in ("auto", "off"):
            raise ValueError("hubo must be 'auto' or 'off'")
        if not 1 <= self.workers <= 64:
            raise ValueError("workers must be between 1 and 64")
        if self.min_qubits > self.max_qubits:
            raise ValueError("min_qubits exceeds max_qubits")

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
        return CalibrationSpec(enabled=self.calibrate, n_instances=0,
                               grid=self.cal_grid, refine=self.cal_refine, a=0.5,
                               gamma_span=self.cal_gamma_span,
                               beta_span=self.cal_beta_span,
                               f_min=self.cal_f_min, f_max=self.cal_f_max,
                               extra=dict(mode="leave-one-out", window=self.cal_window))

    def rule_specs(self):
        return [(n, dict(c)) for n, c in self.rules]

    def rule_labels(self):
        return [lab for lab, _ in build_rules(self.rule_specs())]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["rules"] = [[n, dict(c)] for n, c in self.rules]
        for k in _TUPLES:
            d[k] = list(getattr(self, k))
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "QoblibConfig":
        d = dict(d)
        d["rules"] = tuple((n, dict(c)) for n, c in d.get("rules", DEFAULT_RULES))
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    #: fields that may change between a run and its resumption
    EXECUTION_ONLY = ("workers", "verbose", "status_every", "out", "backend", "max_batch",
                      "qoblib_root", "pylotus5_path")


@dataclass(frozen=True)
class QTask:
    track: str
    instance_key: str
    n: int

    @property
    def key(self) -> str:
        return f"{self.track}|{self.instance_key}"


def enumerate_tasks(cfg: QoblibConfig, records: list) -> list:
    """Every (track, instance), heaviest first so the pool drains evenly."""
    tasks = [QTask(t, r["key"], int(r["n"])) for t in cfg.tracks for r in records]
    return sorted(tasks, key=lambda t: (t.track != "optimised", -t.n, t.instance_key))


def study_metadata(cfg: QoblibConfig, records: list, coverage_counts: dict) -> dict:
    import numpy
    import scipy

    from siqaoa import __version__ as siqaoa_version
    try:
        import pylotus5
        p5 = pylotus5.__version__
    except Exception:                                          # noqa: BLE001
        p5 = "unavailable"
    classes: dict = {}
    for r in records:
        c = classes.setdefault(r["class_key"], dict(instances=[], qubits=[], encoding=set()))
        c["instances"].append(r["name"])
        c["qubits"].append(r["n"])
        c["encoding"].add(r["encoding"])
    for c in classes.values():
        c["encoding"] = sorted(c["encoding"])
    return dict(
        benchmark="siQAOA on QOBLIB (MIP -> QUBO/HUBO -> QAOA)",
        siqaoa_version=siqaoa_version, pylotus5_version=p5,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        config=cfg.to_dict(),
        design=dict(n_instances=len(records), n_classes=len(classes),
                    n_tasks=len(cfg.tracks) * len(records),
                    rule_labels=cfg.rule_labels(),
                    prior=cfg.prior_spec().describe(),
                    adaptive=cfg.adaptive_spec().describe(),
                    calibration=cfg.calibration_spec().describe(),
                    classes=classes, coverage=coverage_counts),
        ground_truth=dict(
            method="exhaustive enumeration of all 2^n assignments of the mapped cost",
            checks=["every ground state decodes to a feasible MIP optimum (penalty_exact)",
                    "closed-form Walsh mean and width equal the enumeration",
                    "MIP optimum equals QOBLIB's best-known value where one is listed"]),
        cost=dict(
            H_C="(mu_E - E(z)) / sigma_E: gain over random guessing, unit spectral width",
            E="the mapped energy (MIP objective in min sense plus penalties)",
            angles="gamma in units of 1/sigma_E; physical angle = gamma / energy_sigma"),
        metrics=dict(
            ar="(mu_E - <E>) / (mu_E - E_min): 0 at the uniform state, 1 at the optimum",
            ar_minmax="(E_max - <E>) / (E_max - E_min)",
            p_opt="probability of a ground state of the mapped cost",
            p_feas="probability that the decoded MIP point is feasible",
            p_opt_mip="probability that the decoded MIP point is feasible and optimal",
            obj_gap_feasible="|E[objective | feasible] - optimum| / max(1, |optimum|)",
            tts99="T_p * max(1, ln(0.01)/ln(1 - p_opt)) on exactly folded angles (Zhou Eq. 12)",
            tts_calls="circuits the protocol spent * the same repetition factor",
            shots99_mip="shots for a 99% chance of sampling a MIP optimum"),
        environment=dict(python=sys.version.split()[0], platform=platform.platform(),
                         machine=platform.machine(), cpu_count=os.cpu_count(),
                         numpy=numpy.__version__, scipy=scipy.__version__),
    )
