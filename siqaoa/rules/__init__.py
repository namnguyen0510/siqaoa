"""
rules -- one expansion rule per QAOA parameterisation.

    name               family     reference
    -----------------  ---------  ---------------------------------------------
    INTERP             baseline   Zhou et al. 2020, App. B1
    FOURIER            baseline   Zhou et al. 2020, App. B2
    LogINTERP          baseline   Mbeng et al. 2019; Pecci et al. 2024 Eqs. (18)-(19)
    dQA-CRAB           baseline   Pecci et al. 2024 (F-CRAB, C-CRAB)
    LINXFER            baseline   Sakai et al. 2025
    LOTUS              baseline   Nguyen 2026
    IterInterp         baseline   Apte et al. 2026
    RAMP               anchored   the bare hypothesis, input free (control)
    A-LogINTERP        anchored   LogINTERP with both endpoints pinned
    A-LogINTERP-P      anchored   the same, monotone cubic resampling
    A-LogINTERP-BMA    anchored   model averaged over the source depth
    BayesInt           anchored   GP posterior mean over the anchored ramp
    BayesInt-TS        anchored   one draw from that posterior

Every rule maps the sampled sets ``{1: (g, b), 2: (g, b), 3: (g, b)}`` to a
depth-q schedule without evaluating a single circuit.
"""
from .base import (Context, Rule, RULES, anchored_nodes, consistency_residual,
                   interp_step, log_double, make_rule, pooled_nodes, register,
                   resample, time_grid)
from .anchored import ALogInterp, ALogInterpBMA, ALogInterpPchip, Ramp, ramp_schedule
from .basis import DQACrab, Fourier, IterInterp, LinXfer, Lotus
from .bayesint import BayesInt, BayesIntTS
from .interp import Interp, LogInterp

#: The default benchmark set, baselines first.
#:
#: The anchored rules default to the midpoint grid a = 0.5, which measured
#: better than a = 0 in every cell of the S = 64 check.  The a = 0.0 rows are
#: kept as the ablation that isolates the anchors alone: on LogINTERP's own
#: grid, "A-LogINTERP[a=0.0] vs LogINTERP" differs in exactly one thing,
#: whether gamma(1) and beta(0) are pinned to the endpoints that draw chose.
DEFAULT_RULES = [
    ("INTERP", {}),
    ("FOURIER", {}),
    ("LogINTERP", {}),
    ("dQA-CRAB", {"kind": "F"}),
    ("dQA-CRAB", {"kind": "C"}),
    ("LINXFER", {}),
    ("LOTUS", {}),
    ("IterInterp", {}),
    ("RAMP", {}),
    ("A-LogINTERP", {}),
    ("A-LogINTERP", {"a": 0.0}),
    ("A-LogINTERP-P", {}),
    ("A-LogINTERP-BMA", {}),
    ("BayesInt", {}),
    ("BayesInt", {"a": 0.0}),
    ("BayesInt-TS", {}),
]


def variant_label(name: str, cfg: dict) -> str:
    """The name a rule appears under in the results table."""
    if name == "dQA-CRAB" and "kind" in cfg:
        return f"dQA-CRAB[{cfg['kind']}]"
    if not cfg:
        return name
    tag = ",".join(f"{k}={v}" for k, v in sorted(cfg.items()))
    return f"{name}[{tag}]"


def build_rules(spec=None):
    """``[(name, cfg), ...]`` to ``[(label, rule), ...]``."""
    spec = DEFAULT_RULES if spec is None else spec
    return [(variant_label(n, c), make_rule(n, **c)) for n, c in spec]


__all__ = [
    "Context", "Rule", "RULES", "make_rule", "register", "build_rules",
    "variant_label", "DEFAULT_RULES",
    "interp_step", "log_double", "time_grid", "anchored_nodes", "resample",
    "pooled_nodes", "consistency_residual", "ramp_schedule",
    "Interp", "LogInterp", "Fourier", "DQACrab", "LinXfer", "Lotus", "IterInterp",
    "Ramp", "ALogInterp", "ALogInterpPchip", "ALogInterpBMA",
    "BayesInt", "BayesIntTS",
]
