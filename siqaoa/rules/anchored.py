"""
rules/anchored.py -- LogINTERP with both ends of the ramp pinned.

The observation this study starts from is that LogINTERP is the strongest of
the published rules under a sampling protocol, and that the reason is
structural rather than incidental.  Written as resampling on normalised time,
its boundary conventions gamma(0) = 0 and beta(1) = 0 say that the cost
rotation starts switched off and the mixer rotation ends switched off: it is a
digitised annealing ramp.  What LogINTERP does not say is where the ramp ends
up.  The two remaining endpoints, gamma(1) and beta(0), are left to whatever
the source set happens to contain, and on its own grid (a = 0) those are the
single layers gamma_p and beta_1, so each is estimated from one sampled number.

The hypothesis fixes them: gamma rises to gamma_end and beta starts at
beta_end.  Those two values are not constants -- ``calibrate_anchors.py``
measures them and they move with the size, the graph type and the instance --
so the Sampling track draws them per sample and hands each draw's pair to the
rule through the context (``priors.py``).  What the rules here do is impose
them, and add two robustness measures that the extra anchors make worthwhile.

    A-LogINTERP        all four anchors; linear resampling, as in LogINTERP.
    A-LogINTERP-P      the same, with shape-preserving monotone cubic (PCHIP)
                       resampling.  With only 3 to 5 nodes spanning [0, 1] and a
                       target of up to 40 layers, linear resampling turns a
                       smooth ramp into a few long straight segments; PCHIP
                       keeps the monotone ramp without overshooting.
    A-LogINTERP-BMA    Bayesian model averaging over which source depth to
                       expand, weighted by how well each source predicts the
                       others.  See the class docstring for the scoring.
    RAMP               no sampled information at all: the bare ramp between the
                       drawn endpoints.  The control every other anchored rule
                       has to beat to show the sampled layers carry anything.

One consequence of pinning is worth stating, because it is not obvious and it
changes how a sampling budget should be spent.  On LogINTERP's own grid (a = 0)
the single gamma of a p = 1 set sits at t = 1 and its single beta at t = 0,
which are exactly the two new anchor times.  Pinning overwrites both, so a p = 1
draw is entirely determined by the anchors and contributes nothing to any
anchored rule.  It still informs the baseline rules, which do not pin the
endpoints, and it survives on the midpoint grid (a = 0.5), where every sampled
layer is interior.  ``tests/test_rules.py`` asserts all three.  If the anchored
rules are to be run alone, sample at depths 2, 3, 4 rather than 1, 2, 3.

None of these evaluates a circuit.
"""
from __future__ import annotations

import numpy as np

from .base import Rule, anchored_nodes, register, resample, time_grid

__all__ = ["ALogInterp", "ALogInterpPchip", "ALogInterpBMA"]


def _expand_one(sets: dict, p: int, q: int, a: float, kind: str,
                gamma_end: float, beta_end: float, anchor_ends: bool = True):
    g, b = np.asarray(sets[p][0], float), np.asarray(sets[p][1], float)
    nodes = anchored_nodes(g, b, p, a, gamma_end, beta_end,
                           left_gamma=True, right_gamma=anchor_ends,
                           left_beta=anchor_ends, right_beta=True)
    return resample(*nodes, q, a, kind)


@register
class ALogInterp(Rule):
    """LogINTERP resampling with gamma(1) = gamma_end and beta(0) = beta_end added.

    ``a`` is the grid offset.  At a = 0 the two new anchors coincide with the
    sampled gamma_p and beta_1 and therefore replace them, which is a hard
    shrinkage of the two least-constrained layers onto the hypothesis.  At
    a = 0.5 every sampled layer is interior and the anchors are two extra
    nodes, so the sampled values are kept and only interpolated between.
    ``anchor_ends=False`` recovers plain LogINTERP and is what the ablation
    switches off.
    """

    name = "A-LogINTERP"
    family = "anchored"
    citation = "this work"

    @classmethod
    def defaults(cls) -> dict:
        return dict(source="top", a=0.5, kind="linear", anchor_ends=True)

    def _source(self, sets: dict) -> int:
        s = self.cfg["source"]
        return max(sets) if s == "top" else (min(sets) if s == "bottom" else int(s))

    def expand(self, sets: dict, q: int, ctx=None):
        if ctx is None:
            raise ValueError(f"{self.name} needs a Context carrying the anchors")
        return _expand_one(sets, self._source(sets), int(q), float(self.cfg["a"]),
                           self.cfg["kind"], ctx.gamma_end, ctx.beta_end,
                           bool(self.cfg["anchor_ends"]))


@register
class ALogInterpPchip(ALogInterp):
    """A-LogINTERP with shape-preserving monotone cubic resampling."""

    name = "A-LogINTERP-P"
    family = "anchored"

    @classmethod
    def defaults(cls) -> dict:
        return dict(source="top", a=0.5, kind="pchip", anchor_ends=True)


@register
class ALogInterpBMA(Rule):
    """A-LogINTERP averaged over the source depth, weighted by ladder consistency.

    Each source p is scored by how well it predicts *every other* sampled set:

        r_p^2 = mean over q != p of  || expand(p -> q) - sets[q] ||^2 / || sets[q] ||^2

    which is symmetric across the ladder and uses all of the sampled data, so no
    source is scored against a single target and the deepest source needs no
    special case.  Weights are

        w_p  proportional to  pi_p * exp(-r_p^2 / (2 tau^2)),   pi_p = p^prior_power

    normalised to sum to one.  tau -> 0 recovers hard selection of the most
    consistent source and tau -> infinity recovers the prior-weighted mean.  A
    ladder whose sets agree collapses onto the deepest source, which is
    LogINTERP's own choice; a ladder whose sets disagree hedges instead of
    trusting one draw.
    """

    name = "A-LogINTERP-BMA"
    family = "anchored"
    citation = "this work"

    @classmethod
    def defaults(cls) -> dict:
        return dict(a=0.5, kind="pchip", tau=0.30, prior_power=1.0, anchor_ends=True)

    def _residual(self, sets: dict, p: int, target: int, a: float, kind: str,
                  gamma_end: float, beta_end: float, anchor_ends: bool) -> float:
        pg, pb = _expand_one(sets, p, target, a, kind, gamma_end, beta_end, anchor_ends)
        G = np.asarray(sets[target][0], float)
        B = np.asarray(sets[target][1], float)
        denom = float(np.mean(np.concatenate([G, B]) ** 2))
        if denom <= 0:
            return 0.0
        return float(np.sqrt(np.mean(np.concatenate([pg - G, pb - B]) ** 2) / denom))

    def weights(self, sets: dict, ctx) -> dict:
        a = float(self.cfg["a"])
        kind = self.cfg["kind"]
        ge, be = ctx.gamma_end, ctx.beta_end
        ae = bool(self.cfg["anchor_ends"])
        depths = sorted(sets)
        res = {}
        for p in depths:
            others = [q for q in depths if q != p]
            res[p] = (0.0 if not others else
                      float(np.sqrt(np.mean([
                          self._residual(sets, p, q, a, kind, ge, be, ae) ** 2
                          for q in others]))))
        tau = max(float(self.cfg["tau"]), 1e-6)
        pw = float(self.cfg["prior_power"])
        raw = {p: (p ** pw) * np.exp(-res[p] ** 2 / (2 * tau ** 2)) for p in depths}
        z = sum(raw.values()) or 1.0
        return {p: raw[p] / z for p in depths}

    def expand(self, sets: dict, q: int, ctx=None):
        if ctx is None:
            raise ValueError(f"{self.name} needs a Context carrying the anchors")
        w = self.weights(sets, ctx)
        a = float(self.cfg["a"])
        g = np.zeros(int(q))
        b = np.zeros(int(q))
        for p, wp in w.items():
            pg, pb = _expand_one(sets, p, int(q), a, self.cfg["kind"],
                                 ctx.gamma_end, ctx.beta_end, bool(self.cfg["anchor_ends"]))
            g += wp * pg
            b += wp * pb
        return g, b


def ramp_schedule(q: int, gamma_end: float, beta_end: float, a: float = 0.5):
    """The bare anchored ramp, with no sampled information at all.

        gamma_m = gamma_end * t^gamma_m,   beta_m = beta_end * (1 - t^beta_m)

    This is the hypothesis with nothing else in it, and the control the
    anchored rules have to beat to show the sampled layers carry information.
    """
    tg, tb = time_grid(int(q), a)
    return gamma_end * tg, beta_end * (1.0 - tb)


@register
class Ramp(Rule):
    """The input-free anchored ramp; the control for every anchored rule."""

    name = "RAMP"
    family = "anchored"
    citation = "this work"

    @classmethod
    def defaults(cls) -> dict:
        return dict(a=0.5)

    def expand(self, sets: dict, q: int, ctx=None):
        if ctx is None:
            raise ValueError(f"{self.name} needs a Context carrying the anchors")
        return ramp_schedule(int(q), ctx.gamma_end, ctx.beta_end, float(self.cfg["a"]))
