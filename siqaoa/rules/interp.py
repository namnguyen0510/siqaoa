"""
rules/interp.py -- the two interpolation rules that act directly on the angles.

INTERP      Zhou, Wang, Choi, Pichler & Lukin, PRX 10, 021067 (2020), App. B1.
LogINTERP   Mbeng, Fazio & Santoro, arXiv:1906.08948 (2019); explicit form in
            Pecci, Wang, Torta, Mbeng & Santoro, arXiv:2405.08630 (2024), Eqs. (18)-(19).

Conventions.  Zhou et al. write the ansatz exactly as ``engine.py`` does, so
INTERP needs no conversion.  Pecci et al. use e^{-i theta^x H_x} e^{-i theta^z H_z}
with H_x = -sum X and H_z = (1/2) sum w (ZZ - 1) = -H_C, giving
gamma = -theta^z and beta = -theta^x.  Both signs cancel in the doubling map,
which is linear and homogeneous in the angles, so Eqs. (18)-(19) may be applied
to (gamma, beta) directly.  ``tests/test_rules.py`` checks that.
"""
from __future__ import annotations

import numpy as np

from .base import Rule, anchored_nodes, interp_step, log_double, register, resample

__all__ = ["Interp", "LogInterp"]


def _source_depth(sets: dict, source) -> int:
    if source == "top":
        return max(sets)
    if source == "bottom":
        return min(sets)
    p = int(source)
    if p not in sets:
        raise KeyError(f"source depth {p} is not among the sampled sets {sorted(sets)}")
    return p


@register
class Interp(Rule):
    """gamma^(p+1)_i = (i-1)/p gamma^(p)_{i-1} + (p-i+1)/p gamma^(p)_i, and likewise for beta.

    The map raises the depth by one, so reaching q from the deepest sampled set
    takes q - p_src applications.  It is deterministic and costs no circuits.
    """

    name = "INTERP"
    family = "baseline"
    citation = "zhou2020quantum"

    @classmethod
    def defaults(cls) -> dict:
        return dict(source="top")

    def expand(self, sets: dict, q: int, ctx=None):
        q = int(q)
        if q in sets:
            return np.asarray(sets[q][0], float), np.asarray(sets[q][1], float)
        p = _source_depth(sets, self.cfg["source"])
        if p > q:
            p = max([d for d in sets if d <= q], default=min(sets))
        g, b = np.asarray(sets[p][0], float), np.asarray(sets[p][1], float)
        while g.size < q:
            g, b = interp_step(g), interp_step(b)
        return g[:q], b[:q]


@register
class LogInterp(Rule):
    """LogINTERP as staggered piecewise-linear resampling.

    Eqs. (18)-(19) double the depth and are defined only for p -> 2p.  On the
    grid t^gamma_m = m/p, t^beta_m = (m-1)/p with the boundary values
    gamma(0) = 0 and beta(1) = 0, the doubling map is exactly linear
    resampling; ``tests/test_rules.py`` asserts
    ``log_double == resample(..., 2p)`` and ``log_double(log_double(.)) ==
    resample(..., 4p)``.  Resampling is therefore the faithful extension of
    LogINTERP to depths that are not powers of two times the source, and it is
    what the study benchmarks at q = 4, 10, 16, 22, 28, 34, 40.

    Only the two anchors LogINTERP itself defines are applied.  The variants in
    ``rules/anchored.py`` add the other two.
    """

    name = "LogINTERP"
    family = "baseline"
    citation = "mbeng2019quantum"

    @classmethod
    def defaults(cls) -> dict:
        return dict(source="top", a=0.0, kind="linear")

    def expand(self, sets: dict, q: int, ctx=None):
        q = int(q)
        p = _source_depth(sets, self.cfg["source"])
        g, b = np.asarray(sets[p][0], float), np.asarray(sets[p][1], float)
        a = float(self.cfg["a"])
        nodes = anchored_nodes(g, b, p, a, 0.0, 0.0,
                               left_gamma=True, right_gamma=False,
                               left_beta=False, right_beta=True)
        return resample(*nodes, q, a, self.cfg["kind"])

    @staticmethod
    def double(g, b):
        """The literal Eqs. (18)-(19) doubling map, kept for the tests."""
        return log_double(g, b)
