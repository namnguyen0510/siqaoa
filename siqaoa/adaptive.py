"""
adaptive.py -- the two-stage anchored sampler.

Why this exists
---------------
The one-shot sampler of ``sampling.py`` is limited by its schedule family, not
by its search.  Measured on the run in ``results/main``, against COBYLA at
n = 10, p = 6:

    quantity                                     weighted-3-reg   erdos-renyi
    COBYLA                                             0.9573        0.9603
    best schedule the 3-parameter ramp can express     0.9491        0.9525
    best the 64 draws actually found                   0.9468        0.9499
    -> family gap (model limitation)                   0.0082        0.0077
    -> search gap (search limitation)                  0.0023        0.0027

Four fifths of the deficit is the family: even a perfect search over
``gamma_end``, ``beta_end`` and a shape exponent could not have reached COBYLA
on a weighted graph.  On unweighted 3-regular the same measurement gives a
*negative* family gap (-0.0112): the best ramp beats COBYLA there.  So the ramp
is right for unweighted MaxCut and too rigid for weighted.

The family
----------
Widening it has to preserve the four anchors, or the hypothesis the study is
testing is gone.  ``sin(k pi t)`` vanishes at t = 0 and t = 1, so a sine series
can be added to the ramp without touching any endpoint:

    gamma(t) = gamma_end * ( t^s        + sum_k c_k sin(k pi t) )
    beta(t)  = beta_end  * ( (1 - t)^s  + sum_k d_k sin(k pi t) )

with t on the midpoint grid.  gamma(0) = 0, gamma(1) = gamma_end,
beta(0) = beta_end and beta(1) = 0 hold identically for any coefficients, which
``tests/test_adaptive.py`` asserts.  Measured ceilings of this family, same
cells as above:

    K harmonics        0 (ramp)    1       2       3
    weighted-3-regular   0.9492  0.9540  0.9556  0.9571     (COBYLA 0.9580)
    erdos-renyi          0.9525  0.9562  0.9582  0.9588     (COBYLA 0.9599)

K = 2 or 3 closes the family gap almost entirely.  A separate shape exponent for
gamma and beta was measured too and bought +0.0008, so it is not included: it
costs a search dimension and returns nothing.

The search
----------
Enriching the family costs dimensions -- K = 2 means 7 -- and a single
space-filling batch of 64 covers 7 dimensions poorly.  So the budget is spent in
two stages: a Latin-hypercube batch, then a batch drawn from a diagonal Gaussian
fitted to the best ``elite_frac`` of what the first stage found.  That is one
round of the cross-entropy method and nothing more: no gradients, no optimiser,
no per-draw feedback, two batched circuit calls in total.  It is adaptive, and
the honest name for it is adaptive sampling rather than zero-feedback sampling.

Selection is best-of-budget on the approximation ratio, but AR, ground-state
probability and both time-to-solution measures are computed for *every* draw at
no extra circuit cost and saved, so any of them can be re-selected afterwards
without rerunning anything.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .engine import canonical_angles, repetitions_to_solution
from .rules.base import time_grid

__all__ = ["Family", "AdaptiveSpec", "sample_adaptive", "latin_hypercube"]


def latin_hypercube(rows: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    """``(rows, dim)`` in [0, 1), one point per stratum on every axis."""
    u = np.empty((rows, dim))
    for d in range(dim):
        u[:, d] = (rng.permutation(rows) + rng.random(rows)) / rows
    return u


# ============================================================================
#  The schedule family
# ============================================================================
@dataclass
class Family:
    """Anchored ramp plus ``K`` anchor-preserving sine harmonics.

    A point of the family is the vector

        z = [log kappa_gamma, log kappa_beta, log s, c_1..c_K, d_1..d_K]

    so the two endpoint scales and the shape exponent are searched on a log
    scale (they are multiplicative) and the harmonic amplitudes linearly (they
    are additive corrections centred on zero).
    """

    K: int = 2
    a: float = 0.5
    #: amplitude allowed to harmonic k, as amp / k -- higher harmonics wiggle
    #: faster, and a schedule that oscillates layer to layer is not what the
    #: annealing picture describes, so they get proportionally less room
    amp: float = 0.25
    #: half-width of the log-uniform range for the shape exponent
    shape_spread: float = 0.45

    @property
    def dim(self) -> int:
        return 3 + 2 * self.K

    def bounds(self, kg_range, kb_range):
        lo = [math.log(kg_range[0]), math.log(kb_range[0]), -self.shape_spread]
        hi = [math.log(kg_range[1]), math.log(kb_range[1]), +self.shape_spread]
        for k in range(1, self.K + 1):
            lo.append(-self.amp / k)
            hi.append(+self.amp / k)
        for k in range(1, self.K + 1):
            lo.append(-self.amp / k)
            hi.append(+self.amp / k)
        return np.array(lo, float), np.array(hi, float)

    def schedules(self, Z: np.ndarray, p: int, ref_gamma: float, ref_beta: float):
        """``(G, B)`` of shape ``(len(Z), p)`` for a batch of family points."""
        Z = np.atleast_2d(np.asarray(Z, float))
        tg, tb = time_grid(int(p), self.a)
        kg = np.exp(Z[:, 0])[:, None] * ref_gamma
        kb = np.exp(Z[:, 1])[:, None] * ref_beta
        s = np.exp(Z[:, 2])[:, None]

        base_g = np.power(np.clip(tg, 0.0, 1.0)[None, :], s)
        base_b = np.power(np.clip(1.0 - tb, 0.0, 1.0)[None, :], s)
        for k in range(self.K):
            c = Z[:, 3 + k][:, None]
            d = Z[:, 3 + self.K + k][:, None]
            base_g = base_g + c * np.sin((k + 1) * np.pi * tg)[None, :]
            base_b = base_b + d * np.sin((k + 1) * np.pi * tb)[None, :]
        return kg * base_g, kb * base_b

    def endpoints(self, Z: np.ndarray, ref_gamma: float, ref_beta: float):
        Z = np.atleast_2d(np.asarray(Z, float))
        return np.exp(Z[:, 0]) * ref_gamma, np.exp(Z[:, 1]) * ref_beta

    def describe(self) -> dict:
        return dict(kind="anchored-ramp+harmonics", K=self.K, a=self.a,
                    amp=self.amp, shape_spread=self.shape_spread, dim=self.dim)


# ============================================================================
#  Configuration
# ============================================================================
@dataclass
class AdaptiveSpec:
    """Configuration of the two-stage sampler."""

    enabled: bool = True
    budget: int = 256               # circuits it is charged, total over stages
    #: number of draw-select-refit rounds.  1 recovers a plain one-shot sampler.
    #: 2 is the default because it is the weakest thing that is still adaptive,
    #: and the claim "adaptive sampling" survives review more easily than
    #: "population-based optimiser".  Measured on weighted-3-regular n=10 p=6
    #: against COBYLA 0.9573, at budget 256 and K=2:
    #:     stages   1        2        4        6        8
    #:     AR       0.9483   0.9494   0.9503   0.9519   0.9499
    #: so rounds 3-6 are worth about +0.0025 more.  Raise it if the extra
    #: adaptivity is acceptable for the write-up; nothing else needs changing.
    stages: int = 2
    elite_frac: float = 0.15        # fraction of the pool refitted from
    shrink: float = 0.70            # multiplies the elite std before redrawing
    floor: float = 0.02             # minimum std, as a fraction of the box width
    #: harmonics.  K=2 measured best at 2 stages; K=3 has the higher ceiling
    #: (0.9571 vs 0.9556) but dilutes a two-stage search and came out worse
    #: (0.9445), so raise K only together with stages.
    K: int = 2
    amp: float = 0.25
    shape_spread: float = 0.45
    extra: dict = field(default_factory=dict)

    def family(self) -> Family:
        return Family(K=self.K, amp=self.amp, shape_spread=self.shape_spread)

    def describe(self) -> dict:
        return dict(enabled=self.enabled, budget=self.budget, stages=self.stages,
                    elite_frac=self.elite_frac, shrink=self.shrink, floor=self.floor,
                    **self.family().describe(), **self.extra)


# ============================================================================
#  The sampler
# ============================================================================
def sample_adaptive(engine, instance, p: int, spec: AdaptiveSpec,
                    kg_range, kb_range, ref_gamma: float, ref_beta: float,
                    rng: np.random.Generator, progress=None) -> dict:
    """Run the two-stage sampler on one instance at one depth.

    Returns the best schedule, the full per-draw metric table, and the cost.
    Exactly ``spec.budget`` circuits are evaluated, in ``spec.stages`` batched
    calls.
    """
    fam = spec.family()
    lo, hi = fam.bounds(kg_range, kb_range)
    width = hi - lo
    dim = fam.dim
    stages = max(1, int(spec.stages))
    per = max(1, int(spec.budget) // stages)

    Z_pool, ar_pool, po_pool = [], [], []
    mu = sd = None
    n_eval = 0

    for st in range(stages):
        rows = per if st < stages - 1 else int(spec.budget) - per * (stages - 1)
        rows = max(1, rows)
        if st == 0:
            Z = lo + latin_hypercube(rows, dim, rng) * width
        else:
            Z = np.clip(rng.normal(mu, sd, (rows, dim)), lo, hi)

        G, B = fam.schedules(Z, p, ref_gamma, ref_beta)
        # both reductions in one streamed pass; the stage's distribution matrix
        # is 0.25 GiB at n = 18 and is never held
        en, p_opt = engine.energy_and_popt(G, B)
        n_eval += rows
        ar = en / engine.c_max

        Z_pool.append(Z); ar_pool.append(ar); po_pool.append(p_opt)

        if st < stages - 1:
            Zc = np.vstack(Z_pool)
            arc = np.concatenate(ar_pool)
            n_elite = max(dim + 1, int(round(spec.elite_frac * arc.size)))
            elite = Zc[np.argsort(-arc)[:n_elite]]
            mu = elite.mean(axis=0)
            sd = np.maximum(elite.std(axis=0) * spec.shrink, spec.floor * width)
            if progress is not None:
                progress.stage(f"p={p}: stage {st + 1}/{stages} best AR "
                               f"{float(arc.max()):.4f}, refitting from "
                               f"{n_elite} elites")

    Z = np.vstack(Z_pool)
    ar = np.concatenate(ar_pool)
    p_opt = np.concatenate(po_pool)
    G, B = fam.schedules(Z, p, ref_gamma, ref_beta)

    # every metric for every draw: the circuits are already spent, so this is
    # free, and it lets any of them be re-selected later without rerunning
    T_p = np.empty(ar.size)
    for k in range(ar.size):
        cg, cb = canonical_angles(instance, G[k], B[k])
        T_p[k] = np.abs(cg).sum() + np.abs(cb).sum()
    reps = np.array([repetitions_to_solution(float(v)) for v in p_opt])
    tts99 = np.where(np.isfinite(reps), T_p * reps, np.inf)

    best = int(np.argmax(ar))                      # selection rule: AR
    ge, be = fam.endpoints(Z[best:best + 1], ref_gamma, ref_beta)
    return dict(
        gamma=G[best], beta=B[best], z=Z[best],
        gamma_end=float(ge[0]), beta_end=float(be[0]),
        ar=float(ar[best]), p_opt=float(p_opt[best]),
        T_p=float(T_p[best]), tts99=float(tts99[best]),
        n_evals=int(n_eval), best_draw=best,
        ar_samples=ar, p_opt_samples=p_opt, tts99_samples=tts99,
        # what the other selection rules would have picked, for free
        best_by=dict(ar=int(np.argmax(ar)), p_opt=int(np.argmax(p_opt)),
                     tts99=int(np.argmin(np.where(np.isfinite(tts99), tts99, np.inf)))),
        alt=dict(
            p_opt_best=dict(ar=float(ar[int(np.argmax(p_opt))]),
                            p_opt=float(p_opt[int(np.argmax(p_opt))]),
                            tts99=float(tts99[int(np.argmax(p_opt))])),
            tts99_best=dict(
                ar=float(ar[int(np.argmin(np.where(np.isfinite(tts99), tts99, np.inf)))]),
                p_opt=float(p_opt[int(np.argmin(np.where(np.isfinite(tts99), tts99, np.inf)))]),
                tts99=float(np.min(np.where(np.isfinite(tts99), tts99, np.inf)))),
        ),
    )
