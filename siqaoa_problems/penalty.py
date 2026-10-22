"""
penalty.py -- choosing the penalty weight, and proving the choice is safe.

A constrained problem becomes a QUBO by minimising

    E_lambda(x) = objective(x) + lambda * penalty(x),     penalty >= 0

and the whole construction is only meaningful if the minimiser of E_lambda is
feasible and attains the constrained optimum.  Most of the literature picks
lambda from a rule of thumb and moves on.  Here the ground truth is enumerated
anyway -- the benchmark needs every one of the 2^n energies to compute p_opt --
so the choice can be *checked* instead, per instance:

    verified(lambda)  <=>  argmin E_lambda is feasible
                      and  min E_lambda == min{ objective(x) : x feasible }

Two facts make this cheap and exact.

1.  A sufficient lambda is computable in closed form.  Let ``span`` be the range
    of the objective and ``delta`` the smallest positive value the penalty
    takes.  Any x outside the penalty's zero set pays at least ``lambda*delta``
    and can gain at most ``span``, so ``lambda > span/delta`` makes every such x
    lose to every state in the zero set.  As long as the zero set contains a
    constrained optimum -- which the check confirms -- that lambda is verified.

2.  ``verified`` is monotone in lambda: raising lambda only raises the energy of
    states outside the zero set and leaves the zero set untouched, so once it
    holds it keeps holding.  The smallest verified lambda is therefore found by
    bisection on [0, span/delta].

The smallest one is what the benchmark uses.  A larger penalty than necessary
is not a free safety margin: it stretches the spectrum, and since every angle
is measured in units of sigma_E, it compresses the part of the landscape that
encodes the objective into a smaller fraction of the range.  The cost of
over-penalising is a real effect the schedule rules have to absorb, so
``--penalty-factor`` is exposed to let a study measure it deliberately rather
than inherit it by accident.
"""
from __future__ import annotations

import numpy as np

__all__ = ["PenaltyResult", "verify", "calibrate", "sufficient_lambda"]


class PenaltyResult(dict):
    """The chosen weight and the evidence for it; stored in every record."""

    @property
    def lam(self) -> float:
        return float(self["lam"])


def _optimum(obj: np.ndarray, feasible: np.ndarray) -> tuple:
    masked = np.where(feasible, obj, np.inf)
    best = float(masked.min())
    if not np.isfinite(best):
        raise ValueError("no feasible assignment exists")
    tol = 1e-9 * max(1.0, abs(best))
    return best, masked <= best + tol


def verify(obj: np.ndarray, pen: np.ndarray, feasible: np.ndarray,
           lam: float, tol: float = 1e-9) -> bool:
    """Is ``lambda`` safe on this instance: feasible minimiser, correct value?"""
    best, _ = _optimum(obj, feasible)
    e = obj + lam * pen
    lo = float(e.min())
    atol = tol * max(1.0, abs(best), abs(lo))
    if lo > best + atol:                      # cannot happen: feasible states have pen 0
        return False
    reached = e <= lo + atol
    return bool(np.all(feasible[reached])) and abs(lo - best) <= atol


def sufficient_lambda(obj: np.ndarray, pen: np.ndarray) -> float:
    """``span / delta``: provably enough, by the argument in the module docstring."""
    span = float(obj.max() - obj.min())
    positive = pen[pen > 0]
    if positive.size == 0:
        return 0.0
    delta = float(positive.min())
    return span / delta if delta > 0 else float("inf")


def calibrate(obj: np.ndarray, pen: np.ndarray, feasible: np.ndarray,
              factor: float = 1.0, rtol: float = 1e-3,
              max_iter: int = 60) -> PenaltyResult:
    """The smallest verified penalty weight, times ``factor``.

    ``factor`` is 1.0 by default, i.e. the tightest weight that still preserves
    the optimum on this instance.  Above 1 it over-penalises on purpose, which
    is the knob for measuring how much the schedule rules care.
    """
    obj = np.asarray(obj, float)
    pen = np.asarray(pen, float)
    if pen.max() <= 0:                        # unconstrained family
        return PenaltyResult(lam=0.0, minimal=0.0, sufficient=0.0, factor=float(factor),
                             verified=True, iterations=0, method="none",
                             span=float(obj.max() - obj.min()), delta=0.0)
    if np.any(pen[feasible] > 0):
        # the penalty must vanish somewhere inside the feasible set, or no
        # weight can work; this is a bug in the family, not a tuning failure
        if not np.any((pen <= 0) & feasible):
            raise ValueError("the penalty is positive on every feasible state; "
                             "the family's penalty and feasibility disagree")

    hi = sufficient_lambda(obj, pen)
    if not np.isfinite(hi):
        raise ValueError("the penalty takes no positive value but is not identically zero")
    if not verify(obj, pen, feasible, hi):
        # the closed-form bound failed, which means the penalty's zero set does
        # not contain a constrained optimum -- again a family bug, surfaced here
        raise ValueError(
            "the provably sufficient penalty weight does not reproduce the constrained "
            "optimum: the penalty's zero set must miss an optimal feasible assignment")

    lo, it = 0.0, 0
    if verify(obj, pen, feasible, lo):
        minimal = 0.0
    else:
        while it < max_iter and (hi - lo) > rtol * max(hi, 1e-12):
            mid = 0.5 * (lo + hi)
            if verify(obj, pen, feasible, mid):
                hi = mid
            else:
                lo = mid
            it += 1
        minimal = hi
    lam = float(minimal * factor) if minimal > 0 else 0.0
    ok = verify(obj, pen, feasible, lam)
    return PenaltyResult(lam=lam, minimal=float(minimal),
                         sufficient=float(sufficient_lambda(obj, pen)),
                         factor=float(factor), verified=bool(ok), iterations=it,
                         method="bisection",
                         span=float(obj.max() - obj.min()),
                         delta=float(pen[pen > 0].min()))
