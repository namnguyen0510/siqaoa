"""
rules/bayesint.py -- BayesInt: the anchored ramp as a Gaussian process prior.

A-LogINTERP fixes the two missing endpoints but still expands one source set at
a time by deterministic interpolation, so three things it cannot do are the
three things a sampling protocol most needs.  It cannot pool the p = 1, 2, 3
sets, which are three independent noisy views of the same underlying schedule
function.  It cannot express how much it trusts them, so a jittered draw is
followed exactly.  And it cannot say what it does not know, so the S draws of
the sampling budget are spent on independent prior draws rather than on the
places where the sampled layers leave the schedule undetermined.

BayesInt puts all three in one model.  A schedule is a function of normalised
time,

    gamma(t) = gamma_end * t        + r_gamma(t),    r_gamma ~ GP(0, k)
    beta(t)  = beta_end * (1 - t)   + r_beta(t),     r_beta  ~ GP(0, k)

with a Matern 5/2 covariance.  The mean function is the hypothesis, so the
prior already satisfies all four anchors; between observations the posterior
relaxes back onto the annealing ramp rather than onto zero.  Conditioning uses

    * every layer of every source set, on one time axis, with a shared noise
      variance sigma_n^2 that the marginal likelihood estimates.  Sets from
      different depths disagree, and the noise term is what lets the posterior
      average them rather than interpolate through each in turn;
    * the four anchors, with a much smaller variance, so the posterior passes
      through them to numerical accuracy.

Hyperparameters are set by type-II maximum likelihood on a small log-spaced
grid (``gp.py``); with a dozen observations that is deterministic and cheaper
than a gradient search.

Two rules use the posterior.

    BayesInt      the posterior mean, evaluated on the depth-q grid.  One
                  schedule per draw, so it is a drop-in replacement for
                  A-LogINTERP at the same cost.
    BayesInt-TS   one draw from the posterior instead of the mean.  The budget
                  is identical -- S input draws give S schedules either way --
                  but the spread of the candidates is now set by the posterior
                  variance, which is small where the sampled layers pin the
                  schedule down and large where they do not.  That is Thompson
                  sampling over schedules: exploration is allocated by what the
                  model does not know rather than by a fixed prior width.

Neither rule evaluates a circuit.
"""
from __future__ import annotations

import numpy as np

from ..gp import fit_gp
from .base import Rule, pooled_nodes, register, time_grid

__all__ = ["BayesInt", "BayesIntTS"]


class _BayesIntBase(Rule):
    family = "anchored"
    citation = "this work"

    @classmethod
    def defaults(cls) -> dict:
        return dict(a=0.5, anchor_noise=1e-3, node_noise=1.0, anchor_ends=True,
                    clip=True)

    # ------------------------------------------------------------ posterior
    def posterior(self, sets: dict, q: int, ctx):
        """Fit both GPs and return ``(gp_gamma, gp_beta, t_target, mean_target)``."""
        a = float(self.cfg["a"])
        ge, be = ctx.gamma_end, ctx.beta_end
        anchor_ends = bool(self.cfg["anchor_ends"])
        (tg, vg, _), (tb, vb, _) = pooled_nodes(sets, a)

        # anchors: always the two LogINTERP ones, optionally the two new ones
        ag_t, ag_v = [0.0], [0.0]
        ab_t, ab_v = [1.0], [0.0]
        if anchor_ends:
            ag_t.append(1.0); ag_v.append(ge)
            ab_t.insert(0, 0.0); ab_v.insert(0, be)

        an = float(self.cfg["anchor_noise"])
        nn = float(self.cfg["node_noise"])

        def _fit(t_obs, v_obs, t_anc, v_anc, mean_fn, scale):
            t = np.concatenate([np.asarray(t_anc, float), t_obs])
            y = np.concatenate([np.asarray(v_anc, float), v_obs]) - mean_fn(t)
            noise = np.concatenate([np.full(len(t_anc), an), np.full(t_obs.size, nn)])
            return fit_gp(t, y, noise, y_scale=max(scale, 1e-6))

        mg = lambda t: ge * np.asarray(t, float)
        mb = lambda t: be * (1.0 - np.asarray(t, float))
        gp_g = _fit(tg, vg, ag_t, ag_v, mg, abs(ge))
        gp_b = _fit(tb, vb, ab_t, ab_v, mb, abs(be))

        sg, sb = time_grid(int(q), a)
        return gp_g, gp_b, (sg, sb), (mg(sg), mb(sb))

    def _finish(self, g, b, ctx):
        if not self.cfg["clip"]:
            return g, b
        # the ramp is monotone and non-negative; a posterior draw can leave that
        # region, and angles outside it are never what the hypothesis describes
        lo_g, hi_g = min(0.0, ctx.gamma_end), max(0.0, ctx.gamma_end)
        lo_b, hi_b = min(0.0, ctx.beta_end), max(0.0, ctx.beta_end)
        pad_g = 0.25 * (hi_g - lo_g)
        pad_b = 0.25 * (hi_b - lo_b)
        return (np.clip(g, lo_g - pad_g, hi_g + pad_g),
                np.clip(b, lo_b - pad_b, hi_b + pad_b))


@register
class BayesInt(_BayesIntBase):
    """Posterior mean of the anchored GP, evaluated on the depth-q grid."""

    name = "BayesInt"

    def expand(self, sets: dict, q: int, ctx=None):
        if ctx is None:
            raise ValueError("BayesInt needs a Context carrying the anchors")
        gp_g, gp_b, (sg, sb), (mg, mb) = self.posterior(sets, int(q), ctx)
        g = mg + gp_g.predict(sg)[0]
        b = mb + gp_b.predict(sb)[0]
        return self._finish(g, b, ctx)


@register
class BayesIntTS(_BayesIntBase):
    """One draw from the anchored GP posterior: Thompson sampling over schedules."""

    name = "BayesInt-TS"
    stochastic = True

    @classmethod
    def defaults(cls) -> dict:
        d = _BayesIntBase.defaults()
        d.update(temperature=1.0)
        return d

    def expand(self, sets: dict, q: int, ctx=None):
        if ctx is None:
            raise ValueError("BayesInt-TS needs a Context carrying the anchors")
        gp_g, gp_b, (sg, sb), (mg, mb) = self.posterior(sets, int(q), ctx)
        rng = ctx.rng(salt=0xB1751)
        temp = float(self.cfg["temperature"])
        mu_g, cov_g = gp_g.predict(sg, full_cov=True)
        mu_b, cov_b = gp_b.predict(sb, full_cov=True)
        g = mg + mu_g + temp * _draw(cov_g, rng)
        b = mb + mu_b + temp * _draw(cov_b, rng)
        return self._finish(g, b, ctx)


def _draw(cov: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        w, V = np.linalg.eigh(cov)
        L = V @ np.diag(np.sqrt(np.maximum(w, 0.0)))
    return L @ rng.standard_normal(cov.shape[0])
