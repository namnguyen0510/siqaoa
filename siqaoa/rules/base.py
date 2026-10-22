"""
rules/base.py -- the expansion-rule interface and the shared time-grid algebra.

A rule is a pure function of the sampled base sets.  It is handed

    sets = {1: (gamma^(1), beta^(1)), 2: (...), 3: (...)}

and a target depth q, and returns a depth-q schedule.  It never evaluates a
circuit, which is what makes the Sampling track a sampling track: the only
circuits spent are the S used to score the S expanded schedules.

The time grid
-------------
Every rule here places layer m of a depth-p schedule on normalised time

    t^gamma_m = (m - a) / p          t^beta_m = (m - 1 + a) / p,     m = 1..p

with the grid offset ``a`` in [0, 1].

    a = 0     LogINTERP's own staggered grid.  gamma runs over (0, 1] and beta
              over [0, 1), so gamma_p sits exactly at t = 1 and beta_1 exactly
              at t = 0.  ``tests/test_rules.py`` asserts that resampling on this
              grid reproduces the doubling map of Mbeng et al. Eqs. (18)-(19)
              exactly, which is why LogINTERP can be evaluated at any depth and
              not only at powers of two.
    a = 0.5   the midpoint grid x_l = (l - 1/2)/p shared by FOURIER, dQA-CRAB,
              LOTUS and Iterative Interpolation.  Both grids coincide and every
              node is interior, so the endpoint anchors become genuine extra
              observations rather than overrides.

The anchors
-----------
``anchored_nodes`` prepends and appends the endpoint values of the hypothesis,
gamma(0) = 0, gamma(1) = gamma_end, beta(0) = beta_end, beta(1) = 0.  A node
that already sits on an anchor time is replaced by the anchor: on the a = 0 grid
that means the sampled gamma_p and beta_1 are overwritten by gamma_end and
beta_end, which is exactly the shrinkage the hypothesis asks for.  Which anchors
are switched on is a per-rule option, so plain LogINTERP (left gamma anchor and
right beta anchor only) and the anchored variants share one code path.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Context", "Rule", "RULES", "register", "make_rule",
           "interp_step", "log_double", "time_grid", "anchored_nodes",
           "resample", "pooled_nodes", "consistency_residual"]


# ============================================================================
#  Context
# ============================================================================
@dataclass
class Context:
    """Everything a rule may need beyond the sampled sets."""

    anchors: object                      # siqaoa.anchors.AnchorSpec
    weighted: bool = True
    sigma_E: float = 1.0
    w_mean: float = 1.0
    seed: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def gamma_end(self) -> float:
        return float(self.anchors.gamma_end)

    @property
    def beta_end(self) -> float:
        return float(self.anchors.beta_end)

    def rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng([int(self.seed), int(salt)])


# ============================================================================
#  Registry
# ============================================================================
RULES: dict[str, type] = {}


def register(cls):
    """Class decorator: add a rule to the registry under ``cls.name``."""
    if cls.name in RULES:
        raise KeyError(f"duplicate rule name {cls.name!r}")
    RULES[cls.name] = cls
    return cls


def make_rule(name: str, **cfg):
    if name not in RULES:
        raise KeyError(f"unknown rule {name!r}; choose from {sorted(RULES)}")
    return RULES[name](**cfg)


class Rule:
    """Base class.  Subclasses set ``name`` and implement ``expand``."""

    name = "rule"
    #: "baseline" for the published parameterisations, "anchored" for the new ones
    family = "baseline"
    citation = ""
    #: True when the rule draws its own randomness and so benefits from S draws
    stochastic = False

    def __init__(self, **cfg):
        self.cfg = {**self.defaults(), **cfg}
        unknown = set(cfg) - set(self.defaults())
        if unknown:
            raise KeyError(f"{self.name}: unknown option(s) {sorted(unknown)}")

    @classmethod
    def defaults(cls) -> dict:
        return {}

    def expand(self, sets: dict, q: int, ctx: Context):
        raise NotImplementedError

    def describe(self) -> dict:
        return dict(name=self.name, family=self.family, citation=self.citation,
                    config=dict(self.cfg))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.cfg})"


# ============================================================================
#  Time-grid algebra
# ============================================================================
def interp_step(v) -> np.ndarray:
    """INTERP, Zhou et al. Eq. (B1): a length-p vector to its length-(p+1) image."""
    v = np.asarray(v, float)
    p = v.size
    pad = np.concatenate([[0.0], v, [0.0]])                 # pad[i] = v_i, v_0 = v_{p+1} = 0
    i = np.arange(1, p + 2)
    return (i - 1) / p * pad[i - 1] + (p - i + 1) / p * pad[i]


def log_double(g, b):
    """LogINTERP, Mbeng et al. Eqs. (18)-(19): depth p to depth 2p.

        gamma_{2m} = gamma_m,        gamma_{2m-1} = (gamma_{m-1} + gamma_m)/2,  gamma_0 = 0
        beta_{2m-1} = beta_m,        beta_{2m}    = (beta_m + beta_{m+1})/2,    beta_{p+1} = 0
    """
    g = np.asarray(g, float)
    b = np.asarray(b, float)
    p = g.size
    gp = np.concatenate([[0.0], g])                         # gp[m] = gamma_m
    bp = np.concatenate([b, [0.0]])                         # bp[m-1] = beta_m, bp[p] = 0
    gn, bn = np.empty(2 * p), np.empty(2 * p)
    for m in range(1, p + 1):
        gn[2 * m - 2] = 0.5 * (gp[m - 1] + gp[m])           # index 2m-1, 1-based
        gn[2 * m - 1] = gp[m]                               # index 2m
        bn[2 * m - 2] = bp[m - 1]                           # index 2m-1
        bn[2 * m - 1] = 0.5 * (bp[m - 1] + bp[m])           # index 2m
    return gn, bn


def time_grid(p: int, a: float = 0.0):
    """The staggered normalised times of a depth-p schedule, ``(t_gamma, t_beta)``."""
    m = np.arange(1, int(p) + 1, dtype=float)
    return (m - a) / p, (m - 1.0 + a) / p


def anchored_nodes(g, b, p: int, a: float, gamma_end: float, beta_end: float,
                   left_gamma: bool = True, right_gamma: bool = False,
                   left_beta: bool = False, right_beta: bool = True,
                   tol: float = 1e-12):
    """Node lists ``(t_g, v_g), (t_b, v_b)`` with the requested anchors applied.

    ``left_gamma``   gamma(0) = 0            (LogINTERP's own convention)
    ``right_gamma``  gamma(1) = gamma_end    (the hypothesis)
    ``left_beta``    beta(0)  = beta_end     (the hypothesis)
    ``right_beta``   beta(1)  = 0            (LogINTERP's own convention)

    A sampled node lying on an anchor time is replaced by the anchor value.
    """
    g = np.asarray(g, float)
    b = np.asarray(b, float)
    tg, tb = time_grid(p, a)

    def _apply(t, v, t_anchor, v_anchor, on):
        if not on:
            return t, v
        hit = np.abs(t - t_anchor) <= tol
        if hit.any():
            v = v.copy()
            v[hit] = v_anchor
            return t, v
        if t_anchor < t[0]:
            return np.concatenate([[t_anchor], t]), np.concatenate([[v_anchor], v])
        return np.concatenate([t, [t_anchor]]), np.concatenate([v, [v_anchor]])

    tg, vg = _apply(tg, g, 0.0, 0.0, left_gamma)
    tg, vg = _apply(tg, vg, 1.0, float(gamma_end), right_gamma)
    tb, vb = _apply(tb, b, 0.0, float(beta_end), left_beta)
    tb, vb = _apply(tb, vb, 1.0, 0.0, right_beta)

    og, ob = np.argsort(tg, kind="stable"), np.argsort(tb, kind="stable")
    return (tg[og], vg[og]), (tb[ob], vb[ob])


def resample(nodes_g, nodes_b, q: int, a: float = 0.0, kind: str = "linear"):
    """Sample the node functions onto the depth-q grid.

    ``kind`` is ``"linear"`` (numpy.interp, constant outside the node range, the
    behaviour LogINTERP's doubling map implements) or ``"pchip"``
    (shape-preserving monotone cubic, which does not overshoot between nodes).
    """
    tg, vg = nodes_g
    tb, vb = nodes_b
    sg, sb = time_grid(int(q), a)
    if kind == "linear" or tg.size < 2 or tb.size < 2:
        return np.interp(sg, tg, vg), np.interp(sb, tb, vb)
    if kind != "pchip":
        raise ValueError(f"unknown interpolation kind {kind!r}")
    from scipy.interpolate import PchipInterpolator

    def _pchip(t, v, s):
        t_u, idx = np.unique(t, return_index=True)          # PCHIP needs strict monotonicity
        if t_u.size < 2:
            return np.interp(s, t, v)
        f = PchipInterpolator(t_u, v[idx], extrapolate=False)
        out = f(s)
        lo, hi = s < t_u[0], s > t_u[-1]
        out[lo], out[hi] = v[idx][0], v[idx][-1]            # clamp, as numpy.interp does
        return out

    return _pchip(tg, vg, sg), _pchip(tb, vb, sb)


def pooled_nodes(sets: dict, a: float, depths=None):
    """Every sampled layer of every source set, on one normalised time axis.

    Returns ``(t_g, v_g, src_g), (t_b, v_b, src_b)`` where ``src`` records the
    source depth of each node, which the pooling rules use for weighting.
    """
    depths = sorted(sets) if depths is None else [p for p in depths if p in sets]
    tg, vg, sg, tb, vb, sb = [], [], [], [], [], []
    for p in depths:
        g, b = np.asarray(sets[p][0], float), np.asarray(sets[p][1], float)
        t_g, t_b = time_grid(p, a)
        tg.append(t_g); vg.append(g); sg.append(np.full(p, p))
        tb.append(t_b); vb.append(b); sb.append(np.full(p, p))
    if not depths:
        raise ValueError("no source sets")
    return ((np.concatenate(tg), np.concatenate(vg), np.concatenate(sg)),
            (np.concatenate(tb), np.concatenate(vb), np.concatenate(sb)))


def consistency_residual(sets: dict, a: float = 0.0, kind: str = "linear") -> float:
    """Relative RMS disagreement between consecutive source sets.

    The deepest set is predicted from the one below it by resampling; a small
    residual means the ladder is internally consistent and the deepest set can
    be trusted on its own.  Returns 0 when there is nothing to compare.
    """
    top = max(sets)
    below = [p for p in sets if p < top]
    if not below:
        return 0.0
    src = max(below)
    g, b = sets[src]
    nodes = anchored_nodes(g, b, src, a, 0.0, 0.0)
    pg, pb = resample(*nodes, top, a, kind)
    G, B = np.asarray(sets[top][0], float), np.asarray(sets[top][1], float)
    denom = float(np.mean(np.concatenate([G, B]) ** 2))
    if denom <= 0:
        return 0.0
    return float(np.sqrt(np.mean(np.concatenate([pg - G, pb - B]) ** 2) / denom))
