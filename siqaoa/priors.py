"""
priors.py -- the Sampling track's priors over the base sets.

One draw of the Sampling track is a pair

    (anchors, sets)     sets = {1: (gamma^(1), beta^(1)), 2: (...), 3: (...)}

The anchors are drawn, not fixed.  That is the one design decision in this file
and it follows from a measurement, so it is worth stating plainly.

Why the anchors are sampled
---------------------------
``calibrate_anchors.py`` scans the bare ramp gamma_m = gamma_end t_m,
beta_m = beta_end (1 - t_m) over its two endpoints on real instances.  Two
things come out of that scan.

  * The ramp itself is extremely strong.  With the right endpoints it reaches
    AR 0.997 at p = 12 and 0.9999 at p = 24 on unweighted 3-regular graphs,
    with no sampled information at all.  The structural part of the hypothesis
    -- gamma rising from 0, beta falling to 0 -- is not in question.
  * The endpoints pi and pi/2 are not the right ones.  Measured over
    3-regular, weighted-3-regular and Erdos-Renyi at n = 8, 12, 14,

        gamma_end / (pi / sigma_E)  lands in  [0.65, 1.00]
        beta_end  / (pi / 2)        lands in  [0.27, 0.60]

    and both drift with the size and the graph type.  Taking them literally
    costs a great deal: at p = 12 the ramp scores AR 0.57 at (pi, pi/2) against
    0.997 at the measured optimum.  sigma_E is clearly the right normaliser for
    gamma -- it collapses the three graph types onto one band that pi alone does
    not -- but no single multiple of it is right for every cell.

So the two endpoint scales are the part of the schedule that genuinely has to
be searched, and they are only two numbers.  Each draw takes

    gamma_end = kappa_gamma * (reference gamma_end from anchors.py)
    beta_end  = kappa_beta  * (pi / 2)

with (kappa_gamma, kappa_beta) log-uniform over the calibrated ranges, laid out
as a Latin hypercube across the S draws rather than drawn independently, so S
draws cover the two-dimensional scale plane evenly instead of clumping.  Every
rule then receives the drawn anchors in its context, so an anchored rule pins to
the endpoints that draw chose and spends the sampled layers on the interior
shape.  Selection is best-of-S on the measured approximation ratio; nothing in
the draw itself looks at the objective, which is what keeps this a sampling
protocol rather than a two-parameter optimisation.

The priors
----------
    "anchored-ramp"  (default)  as above: Latin-hypercube endpoint scales, the
                                ramp between them, shared shape across the three
                                depths, per-layer jitter on top.
    "bs01"                      the endpoints of the brief read literally:
                                gamma(0) ~ U[0, s_g0] instead of exactly 0 and
                                beta(0) ~ U[pi/2 - s_b0, pi/2 + s_b0], with
                                kappa fixed at 1 so gamma(1) = pi.
    "uniform-box"               gamma_m ~ U[0, gamma_end], beta_m ~ U[0, beta_end]
                                independently per layer and per depth.  No ramp,
                                no shared shape, no endpoint search.  The control:
                                the gap to "anchored-ramp" prices the hypothesis.
    "trained"                   not a prior.  The p = 1, 2, 3 sets are optimised
                                with the Optimised track's routine and the
                                circuits that costs are charged to the draw.

Every draw is reproducible from (study seed, instance, draw index).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .anchors import AnchorSpec
from .rules.base import time_grid

__all__ = ["PriorSpec", "PRIORS", "draw_design", "draw_sets"]

PRIORS = ("anchored-ramp", "bs01", "uniform-box", "trained")


@dataclass
class PriorSpec:
    """Configuration of the Sampling track's prior."""

    name: str = "anchored-ramp"
    depths: tuple = (1, 2, 3)
    #: grid offset the prior writes the sets on.  0.0 is LogINTERP's own grid,
    #: so every rule reads the sampled layers at the times LogINTERP assigns them
    #: and "A-LogINTERP vs LogINTERP" isolates the endpoint anchors alone.
    a: float = 0.0
    #: log-uniform range of kappa_gamma, from calibrate_anchors.py
    kappa_gamma_range: tuple = (0.35, 1.60)
    #: log-uniform range of kappa_beta, from calibrate_anchors.py
    kappa_beta_range: tuple = (0.20, 1.10)
    #: Latin hypercube over the S draws instead of independent draws
    stratified: bool = True
    s_jitter: float = 0.08          # per-layer jitter, as a fraction of the endpoint
    s_shape: float = 0.12           # spread of the shape exponent (see _ramp)
    s_g0: float = 0.5               # "bs01": width of the gamma(0) draw
    s_b0: float = 0.5               # "bs01": half-width of the beta(0) draw
    trained_restarts: int = 2       # "trained": random restarts per depth
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.name not in PRIORS:
            raise ValueError(f"unknown prior {self.name!r}; choose from {PRIORS}")
        self.depths = tuple(int(p) for p in self.depths)
        self.kappa_gamma_range = tuple(float(x) for x in self.kappa_gamma_range)
        self.kappa_beta_range = tuple(float(x) for x in self.kappa_beta_range)

    def describe(self) -> dict:
        return dict(name=self.name, depths=list(self.depths), a=self.a,
                    kappa_gamma_range=list(self.kappa_gamma_range),
                    kappa_beta_range=list(self.kappa_beta_range),
                    stratified=self.stratified, s_jitter=self.s_jitter,
                    s_shape=self.s_shape, s_g0=self.s_g0, s_b0=self.s_b0,
                    trained_restarts=self.trained_restarts, **self.extra)


# ============================================================================
#  the design over the S draws
# ============================================================================
def draw_design(spec: PriorSpec, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """An ``(S, 3)`` array in [0, 1)^3: kappa_gamma, kappa_beta and the shape.

    A Latin hypercube stratifies each coordinate into S bins and visits every
    bin exactly once, so S draws cover each scale evenly.  Independent uniform
    draws leave gaps and clumps that at S = 64 are large enough to matter.
    """
    S = int(n_samples)
    if S <= 0:
        return np.zeros((0, 3))
    if not spec.stratified:
        return rng.random((S, 3))
    u = np.empty((S, 3))
    for d in range(3):
        u[:, d] = (rng.permutation(S) + rng.random(S)) / S
    return u


def _log_uniform(u: float, lo: float, hi: float) -> float:
    return float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))


# ============================================================================
#  the draws
# ============================================================================
def _ramp(spec: PriorSpec, p: int, g_end: float, b_end: float, g0: float, b0: float,
          shape: float, rng: np.random.Generator):
    """One ramp at depth p, with a shape exponent and per-layer jitter.

    ``shape`` bends the ramp: 1 is linear, below 1 rises early, above 1 rises
    late.  It is the only interior freedom the prior has, and it is what the
    interpolation rules are given to work with beyond the two endpoints.
    """
    tg, tb = time_grid(p, spec.a)
    g = g0 + (g_end - g0) * np.power(np.clip(tg, 0.0, 1.0), shape)
    b = b0 * np.power(np.clip(1.0 - tb, 0.0, 1.0), shape)
    g = g + rng.normal(0.0, spec.s_jitter * abs(g_end), p)
    b = b + rng.normal(0.0, spec.s_jitter * abs(b_end), p)
    return g, b


def _anchored_ramp(spec: PriorSpec, ctx, u: np.ndarray, rng: np.random.Generator,
                   fixed_kappa: bool = False, g0: float = 0.0, b0: float | None = None,
                   kappa_ranges=None):
    ref = ctx.anchors
    g_range, b_range = (kappa_ranges if kappa_ranges is not None
                        else (spec.kappa_gamma_range, spec.kappa_beta_range))
    if fixed_kappa:
        kg = kb = 1.0
    else:
        kg = _log_uniform(u[0], *g_range)
        kb = _log_uniform(u[1], *b_range)
    g_end = kg * ref.gamma_end
    b_end = kb * ref.beta_end
    b0 = b_end if b0 is None else b0
    shape = float(np.exp(spec.s_shape * (2.0 * u[2] - 1.0) * 3.0))

    anchors = AnchorSpec(gamma_end=g_end, beta_end=b_end, convention=ref.convention,
                         resolved=ref.resolved,
                         kappa_gamma=ref.kappa_gamma * kg, kappa_beta=ref.kappa_beta * kb)
    sets = {p: _ramp(spec, p, g_end, b_end, g0, b0, shape, rng) for p in spec.depths}
    return sets, anchors


def _uniform_box(spec: PriorSpec, ctx, rng: np.random.Generator):
    ge, be = ctx.gamma_end, ctx.beta_end
    lo_g, hi_g = sorted((0.0, ge))
    lo_b, hi_b = sorted((0.0, be))
    sets = {p: (rng.uniform(lo_g, hi_g, p), rng.uniform(lo_b, hi_b, p))
            for p in spec.depths}
    return sets, ctx.anchors


def _trained(spec: PriorSpec, ctx, rng: np.random.Generator, engine):
    from .optimise import optimise_ladder

    if engine is None:
        raise ValueError("the 'trained' prior needs an engine to optimise against")
    before = engine.n_evaluations
    rows = optimise_ladder(engine, depths=spec.depths, rng=rng,
                           restarts=spec.trained_restarts, ctx=ctx, report=spec.depths)
    sets = {int(r["p"]): (np.asarray(r["gamma"], float), np.asarray(r["beta"], float))
            for r in rows}
    return sets, ctx.anchors, int(engine.n_evaluations - before)


def draw_sets(spec: PriorSpec, ctx, rng: np.random.Generator, u=None, engine=None,
              kappa_ranges=None):
    """One draw.  Returns ``(sets, anchors, n_setup_evaluations)``.

    ``u`` is that draw's row of the design from :func:`draw_design`; without one
    a fresh uniform row is used, which makes a single draw usable on its own.

    ``kappa_ranges`` overrides the spec's endpoint search ranges with the ones
    the calibration phase measured for this cell.  The design row ``u`` and the
    generator ``rng`` are unchanged by it, so the same draw index gives the same
    shape and the same jitter at every depth, and only the endpoint scales move
    with the cell.  That keeps a rule's behaviour across depths a trend rather
    than seven unrelated experiments.
    """
    u = np.asarray(rng.random(3) if u is None else u, float)
    if spec.name == "anchored-ramp":
        sets, anchors = _anchored_ramp(spec, ctx, u, rng, kappa_ranges=kappa_ranges)
        return sets, anchors, 0
    if spec.name == "bs01":
        g0 = float(rng.uniform(0.0, spec.s_g0))
        b0 = float(ctx.beta_end + rng.uniform(-spec.s_b0, spec.s_b0))
        sets, anchors = _anchored_ramp(spec, ctx, u, rng, fixed_kappa=True, g0=g0, b0=b0)
        return sets, anchors, 0
    if spec.name == "uniform-box":
        sets, anchors = _uniform_box(spec, ctx, rng)
        return sets, anchors, 0
    return _trained(spec, ctx, rng, engine)
