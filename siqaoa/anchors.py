"""
anchors.py -- the endpoint conventions of the anchored schedulers.

The hypothesis this study tests is that a good QAOA schedule is a digitised
annealing ramp pinned at both ends of normalised time t in [0, 1]:

    gamma(0) = 0            gamma(1) = gamma_end
    beta(0)  = beta_end     beta(1)  = 0

LogINTERP (Mbeng et al. 2019) already carries the left gamma anchor and the
right beta anchor; ``gamma(0) = 0`` and ``beta(1) = 0`` are exactly the boundary
conventions of its Eqs. (18)-(19).  It carries neither of the other two, and
outside its node range it extrapolates by a constant.  The rules in
``rules/anchored.py`` and ``rules/bayesint.py`` add the missing pair.

beta_end
--------
``pi/2`` in every convention.  The mixer rotation is RX(2 beta), so beta = pi/2
is a rotation by pi: a full inversion of the transverse field, the discrete
analogue of starting the anneal in the driver ground state.

gamma_end
---------
The cost rotation on edge (i, j) is RZZ(-w_ij gamma), an angle w_ij gamma, so
what "a rotation by pi" means depends on the weights.  Three conventions are
implemented and the choice is settled by measurement, not assumption
(``run_study.py --ablate-anchor``):

    "pi"     gamma_end = pi.  The hypothesis read literally.  On an unweighted
             graph e^{-i pi H_C} is the identity (all degrees even) or Z^{(x)n}
             (all degrees odd), so pi is exactly one period of the cost unitary
             and the anchor sits on the boundary of the fundamental domain.
             On a weighted graph pi is not a period of anything.
    "wbar"   gamma_end = pi / mean(w).  Holds the rotation angle of the average
             edge at pi.  It reduces to "pi" on unweighted graphs, so it is the
             literal hypothesis plus the only scaling that keeps its meaning.
    "sigma"  gamma_end = pi / sigma_E, with sigma_E the standard deviation of
             the cut value over all 2^n assignments.  The normalisation used by
             TQA-style schedules (Sack & Serbyn 2021) and by the TQA-kappa row of
             the N8_P8 notebook; it tracks the spread of the cost spectrum
             rather than a single edge.

    "auto"   the default, and it resolves to "sigma" for every graph type,
             unweighted included.  That is a measured choice, not a stylistic
             one.  ``calibrate_anchors.py`` scans the bare ramp over its two
             endpoints and finds, across 3-regular, weighted-3-regular and
             Erdos-Renyi at n = 8, 12, 14,

                 gamma_end / (pi / sigma_E)  in [0.65, 1.00]
                 gamma_end / pi              in [0.38, 0.80]

             so sigma_E collapses the three graph types onto one narrow band
             that pi alone does not, and it does so on unweighted graphs too.

The reference values are a scale, not a constant
------------------------------------------------
The same scan finds no single multiple of either reference that is right
everywhere: the optimum drifts with n, with the graph type and between
instances.  The Sampling track therefore treats ``kappa_gamma`` and
``kappa_beta`` as the two quantities it searches over, drawing them per sample
(see ``priors.py``), and what is fixed here is only the scale they multiply.
Setting them here instead fixes the endpoints for every draw, which is what
``--anchor`` and ``--kappa-gamma`` do when the ablation wants exactly that.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

CONVENTIONS = ("auto", "pi", "wbar", "sigma")


@dataclass(frozen=True)
class AnchorSpec:
    """The two endpoint values a schedule is pinned to, plus how they were chosen."""

    gamma_end: float
    beta_end: float
    convention: str
    resolved: str
    kappa_gamma: float = 1.0
    kappa_beta: float = 1.0

    def describe(self) -> dict:
        return dict(gamma_end=self.gamma_end, beta_end=self.beta_end,
                    convention=self.convention, resolved=self.resolved,
                    kappa_gamma=self.kappa_gamma, kappa_beta=self.kappa_beta)


def anchors_for(instance, convention: str = "auto", kappa_gamma: float = 1.0,
                kappa_beta: float = 1.0) -> AnchorSpec:
    """Resolve the endpoint anchors for one instance."""
    if convention not in CONVENTIONS:
        raise ValueError(f"unknown anchor convention {convention!r}; choose from {CONVENTIONS}")
    resolved = convention
    if convention == "auto":
        resolved = "sigma"                    # measured; see the module docstring

    if resolved == "pi":
        g_end = math.pi
    elif resolved == "wbar":
        w = instance.w_mean
        if w <= 0:
            raise ValueError(f"{instance.name}: mean weight {w} is not positive")
        g_end = math.pi / w
    else:  # sigma
        s = instance.sigma_E
        if s <= 0:
            raise ValueError(f"{instance.name}: sigma_E {s} is not positive")
        g_end = math.pi / s

    return AnchorSpec(gamma_end=float(kappa_gamma * g_end),
                      beta_end=float(kappa_beta * math.pi / 2),
                      convention=convention, resolved=resolved,
                      kappa_gamma=float(kappa_gamma), kappa_beta=float(kappa_beta))
