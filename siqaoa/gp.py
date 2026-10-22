"""
gp.py -- a compact Gaussian process on normalised time, for BayesInt.

The model.  A QAOA schedule is treated as a function of normalised layer time
t in [0, 1] observed at a handful of points.  Write it as a fixed mean plus a
residual drawn from a GP,

    f(t) = m(t) + r(t),     r ~ GP(0, k),     k = Matern 5/2.

The mean carries the hypothesis, m_gamma(t) = gamma_end * t and
m_beta(t) = beta_end * (1 - t), so the prior already satisfies the four
endpoint anchors and the data only has to bend the interior.  A GP with a
constant-zero prior mean would drift back to zero between nodes; with this mean
it drifts back to the annealing ramp, which is the point.

Observations.  The p = 1, 2, 3 sampled sets give nodes at different, generally
inconsistent, times.  They are given a shared noise variance sigma_n^2 that the
marginal likelihood estimates, which is what lets the posterior disagree with
any single set.  The two anchors are given a much smaller variance
(``anchor_noise``), so the posterior passes through them essentially exactly
but the linear algebra stays conditioned.

Hyperparameters.  The log marginal likelihood is maximised over a small
log-spaced grid in (lengthscale, signal std, noise std).  With at most a dozen
observations that is both cheaper and more reliable than a gradient search, and
it is deterministic, which the study needs for reproducibility.
"""
from __future__ import annotations

import numpy as np

__all__ = ["GP", "matern52", "fit_gp"]

_LOG2PI = float(np.log(2.0 * np.pi))


def matern52(a: np.ndarray, b: np.ndarray, ell: float, sf: float) -> np.ndarray:
    """Matern 5/2 covariance between two 1-D coordinate vectors."""
    r = np.abs(np.asarray(a, float)[:, None] - np.asarray(b, float)[None, :]) / max(ell, 1e-9)
    s5 = np.sqrt(5.0) * r
    return (sf ** 2) * (1.0 + s5 + 5.0 * r ** 2 / 3.0) * np.exp(-s5)


class GP:
    """Zero-mean GP on a 1-D input; the caller supplies the mean function."""

    def __init__(self, ell: float = 0.35, sf: float = 0.5, sn: float = 1e-2):
        self.ell = float(ell)
        self.sf = float(sf)
        self.sn = float(sn)
        self._fitted = False

    # ---------------------------------------------------------------- fit
    def fit(self, t: np.ndarray, y: np.ndarray, noise: np.ndarray | None = None) -> "GP":
        """Condition on residual observations ``y`` at times ``t``.

        ``noise`` gives a per-point standard deviation multiplier; the effective
        variance of point i is ``(noise[i] * sn) ** 2``.
        """
        self.t = np.asarray(t, float).ravel()
        self.y = np.asarray(y, float).ravel()
        if self.t.size != self.y.size:
            raise ValueError("t and y must have the same length")
        nz = np.ones_like(self.t) if noise is None else np.asarray(noise, float).ravel()
        self._nz = nz
        K = matern52(self.t, self.t, self.ell, self.sf)
        K[np.diag_indices_from(K)] += (nz * self.sn) ** 2 + 1e-10
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(self.L.T, np.linalg.solve(self.L, self.y))
        self._fitted = True
        return self

    def log_marginal_likelihood(self) -> float:
        if not self._fitted:
            raise RuntimeError("fit the GP first")
        n = self.y.size
        return float(-0.5 * self.y @ self.alpha
                     - np.log(np.diag(self.L)).sum()
                     - 0.5 * n * _LOG2PI)

    # ------------------------------------------------------------ predict
    def predict(self, ts: np.ndarray, full_cov: bool = False):
        """Posterior mean, and variance (or full covariance) of the residual."""
        if not self._fitted:
            raise RuntimeError("fit the GP first")
        ts = np.asarray(ts, float).ravel()
        Ks = matern52(ts, self.t, self.ell, self.sf)
        mu = Ks @ self.alpha
        V = np.linalg.solve(self.L, Ks.T)
        if full_cov:
            cov = matern52(ts, ts, self.ell, self.sf) - V.T @ V
            cov[np.diag_indices_from(cov)] += 1e-12
            return mu, cov
        var = np.maximum(self.sf ** 2 - (V ** 2).sum(axis=0), 1e-12)
        return mu, var

    def sample(self, ts: np.ndarray, rng: np.random.Generator, n_draws: int = 1) -> np.ndarray:
        """Draws from the posterior over the residual at ``ts``."""
        mu, cov = self.predict(ts, full_cov=True)
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:                      # numerically indefinite
            w, V = np.linalg.eigh(cov)
            L = V @ np.diag(np.sqrt(np.maximum(w, 0.0)))
        z = rng.standard_normal((mu.size, n_draws))
        out = mu[:, None] + L @ z
        return out.T if n_draws > 1 else out[:, 0]


def fit_gp(t, y, noise=None, ell_grid=None, sf_grid=None, sn_grid=None,
           y_scale: float | None = None) -> GP:
    """Type-II maximum likelihood over a small log-spaced hyperparameter grid.

    ``sf`` and ``sn`` are searched relative to the spread of the observations,
    so the grid is scale free and the same one works for gamma and for beta.
    """
    t = np.asarray(t, float).ravel()
    y = np.asarray(y, float).ravel()
    if t.size == 0:
        raise ValueError("no observations")
    scale = float(y_scale if y_scale is not None else max(np.std(y), np.max(np.abs(y)), 1e-6))

    ell_grid = np.asarray(ell_grid if ell_grid is not None
                          else [0.10, 0.18, 0.30, 0.50, 0.85, 1.40], float)
    sf_grid = np.asarray(sf_grid if sf_grid is not None
                         else [0.25, 0.5, 1.0, 2.0], float) * scale
    sn_grid = np.asarray(sn_grid if sn_grid is not None
                         else [0.01, 0.03, 0.10, 0.30], float) * scale

    best, best_ll = None, -np.inf
    for ell in ell_grid:
        for sf in sf_grid:
            for sn in sn_grid:
                gp = GP(ell, sf, sn)
                try:
                    ll = gp.fit(t, y, noise).log_marginal_likelihood()
                except np.linalg.LinAlgError:
                    continue
                if ll > best_ll:
                    best, best_ll = gp, ll
    if best is None:                                        # pathological data
        best = GP(0.3, scale, 0.1 * scale).fit(t, y, noise)
    return best
