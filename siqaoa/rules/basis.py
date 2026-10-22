"""
rules/basis.py -- the reparameterisations that express a schedule through a
truncated basis expansion, fitted to the sampled sets and re-evaluated at the
target depth.

    FOURIER      Zhou et al., PRX 10, 021067 (2020), App. B2
    dQA-CRAB     Pecci, Wang, Torta, Mbeng & Santoro, arXiv:2405.08630 (2024)
    LINXFER      Sakai, Taniguchi & Toshinari, 2025
    LOTUS        Nguyen, 2026
    IterInterp   Apte, Shaydulin & Pistoia, 2026 (Iterative Interpolation)

In the Sampling track these are used the way a depth-increase procedure uses
them: the expansion coefficients are estimated once from the sampled p = 1, 2, 3
sets and the depth-q schedule is the expansion re-evaluated on the depth-q grid.
Every fit is a least-squares problem over the pooled layers of all source sets,
so a rule with q_basis coefficients is over-determined by the 1 + 2 + 3 = 6
gamma layers and 6 beta layers, and no circuit is ever evaluated.

All five papers write the ansatz in the same convention ``engine.py`` uses, up
to an overall sign on gamma (Pecci et al.) or a cost normalisation (LINXFER's
kappa, LOTUS's frequency weights).  Because the fit is to angles that are
already in the engine convention, the conversion is absorbed into the fitted
coefficients and needs no explicit factor; the tests check each expansion
reproduces its own source set when q equals the source depth.
"""
from __future__ import annotations

import numpy as np

from .base import Rule, pooled_nodes, register, time_grid

__all__ = ["Fourier", "DQACrab", "LinXfer", "Lotus", "IterInterp"]


def _ridge_lstsq(A: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Least squares with an optional Tikhonov term, robust to rank deficiency."""
    if ridge > 0.0:
        A = np.vstack([A, np.sqrt(ridge) * np.eye(A.shape[1])])
        y = np.concatenate([y, np.zeros(A.shape[1])])
    return np.linalg.lstsq(A, y, rcond=None)[0]


def _stack(sets: dict, design):
    """Stack per-depth design matrices and target vectors over the source sets."""
    Ag, yg, Ab, yb = [], [], [], []
    for p in sorted(sets):
        g, b = np.asarray(sets[p][0], float), np.asarray(sets[p][1], float)
        dg, db = design(p)
        Ag.append(dg); yg.append(g)
        Ab.append(db); yb.append(b)
    return (np.vstack(Ag), np.concatenate(yg)), (np.vstack(Ab), np.concatenate(yb))


# ============================================================================
#  FOURIER
# ============================================================================
@register
class Fourier(Rule):
    """gamma_i = sum_k u_k sin[(k-1/2)(i-1/2) pi/p], beta_i = sum_k v_k cos[...].

    The amplitudes (u, v) are depth independent, which is the property the
    depth-increase procedure of Zhou et al. exploits: fit them once, then read
    the schedule off at any p.
    """

    name = "FOURIER"
    family = "baseline"
    citation = "zhou2020quantum"

    @classmethod
    def defaults(cls) -> dict:
        return dict(q_basis=3, ridge=1e-8)

    @staticmethod
    def basis(p: int, q: int):
        i = np.arange(1, p + 1)[:, None]
        k = np.arange(1, q + 1)[None, :]
        arg = (k - 0.5) * (i - 0.5) * np.pi / p
        return np.sin(arg), np.cos(arg)

    def expand(self, sets: dict, q: int, ctx=None):
        qb = int(self.cfg["q_basis"])
        (Ag, yg), (Ab, yb) = _stack(sets, lambda p: self.basis(p, qb))
        u = _ridge_lstsq(Ag, yg, self.cfg["ridge"])
        v = _ridge_lstsq(Ab, yb, self.cfg["ridge"])
        S, C = self.basis(int(q), qb)
        return S @ u, C @ v


# ============================================================================
#  dQA-CRAB
# ============================================================================
@register
class DQACrab(Rule):
    """gamma_i = x_i (C_0 + sum_n C^z_n f_n(x_i)), beta_i = (1-x_i)(C_0 + sum_n C^x_n f_n(x_i)).

        F-CRAB   f_n(x) = sin[n pi (1 + r_n) x]
        C-CRAB   f_n(x) = cos[n (1 + r_n) arccos x]
        x_i = (i - 1/2)/p,  r_n ~ U[-1/2, 1/2]

    C_0 is shared by gamma and beta, so the two are fitted jointly in one linear
    least-squares problem.  The random frequencies r_n are not given by the
    paper as a single draw; ``n_draws`` sets are tried and the one with the
    smallest residual is kept, which is the deterministic analogue of the
    paper's random-frequency restarts.  The x and (1-x) prefactors make the
    ansatz satisfy gamma(0) = 0 and beta(1) = 0 identically, so dQA-CRAB already
    carries the same two anchors as LogINTERP and neither of the other two.
    """

    name = "dQA-CRAB"
    family = "baseline"
    citation = "pecci2024beyond"
    stochastic = True

    @classmethod
    def defaults(cls) -> dict:
        return dict(kind="F", n_c=2, n_draws=8, ridge=1e-6)

    def _f(self, x: np.ndarray, r: np.ndarray) -> np.ndarray:
        n = np.arange(1, r.size + 1)[None, :]
        x = x[:, None]
        if self.cfg["kind"] == "F":
            return np.sin(n * np.pi * (1.0 + r[None, :]) * x)
        if self.cfg["kind"] == "C":
            return np.cos(n * (1.0 + r[None, :]) * np.arccos(np.clip(2.0 * x - 1.0, -1.0, 1.0)))
        raise ValueError("dQA-CRAB kind must be 'F' or 'C'")

    def _design(self, p: int, r: np.ndarray):
        x, _ = time_grid(p, a=0.5)                          # x_i = (i - 1/2)/p for both angles
        f = self._f(x, r)
        nc = r.size
        dg = np.zeros((p, 1 + 2 * nc))
        db = np.zeros((p, 1 + 2 * nc))
        dg[:, 0] = x
        db[:, 0] = 1.0 - x
        dg[:, 1:1 + nc] = x[:, None] * f
        db[:, 1 + nc:] = (1.0 - x)[:, None] * f
        return dg, db

    def expand(self, sets: dict, q: int, ctx=None):
        nc = int(self.cfg["n_c"])
        seed = 0 if ctx is None else ctx.seed
        rng = np.random.default_rng([int(seed), 0xC2AB, nc])
        best = None
        for _ in range(int(self.cfg["n_draws"])):
            r = rng.uniform(-0.5, 0.5, max(nc, 1))
            (Ag, yg), (Ab, yb) = _stack(sets, lambda p, r=r: self._design(p, r))
            A = np.vstack([Ag, Ab])
            y = np.concatenate([yg, yb])
            c = _ridge_lstsq(A, y, self.cfg["ridge"])
            res = float(np.sum((A @ c - y) ** 2))
            if best is None or res < best[0]:
                best = (res, c, r)
        _, c, r = best
        dg, db = self._design(int(q), r)
        return dg @ c, db @ c


# ============================================================================
#  LINXFER
# ============================================================================
@register
class LinXfer(Rule):
    """gamma_l = gamma_slope * l/p + gamma_intcp, beta_l = beta_slope * l/p + beta_intcp, l = 0..p-1.

    Four coefficients, fitted by least squares on the pooled source layers and
    transferred to depth q.  The paper fits them on a separate source instance
    and transfers zero-shot; here the transfer is across depth rather than
    across instance, which is the only form the Sampling track admits.
    """

    name = "LINXFER"
    family = "baseline"
    citation = "sakai2025transferring"

    @classmethod
    def defaults(cls) -> dict:
        return dict(ridge=0.0)

    @staticmethod
    def _design(p: int):
        l = np.arange(p, dtype=float) / p                   # l = 0 .. p-1
        d = np.column_stack([l, np.ones(p)])
        return d, d.copy()

    def expand(self, sets: dict, q: int, ctx=None):
        (Ag, yg), (Ab, yb) = _stack(sets, self._design)
        cg = _ridge_lstsq(Ag, yg, self.cfg["ridge"])
        cb = _ridge_lstsq(Ab, yb, self.cfg["ridge"])
        dg, db = self._design(int(q))
        return dg @ cg, db @ cb


# ============================================================================
#  LOTUS
# ============================================================================
@register
class Lotus(Rule):
    """gamma_l = sum_k a_k W_k sin(k pi x_l) + lam_g^(l-1) d_g, and the cosine analogue for beta.

    x_l = (l - 1/2)/p.  The frequency weights W_k are shared by gamma and beta,
    which is what makes the model identifiable: a_k W_k alone would be
    degenerate.  3K + 4 parameters, fitted with a bounded nonlinear least
    squares from ``n_starts`` starts; the first start is the linear solution
    obtained with W fixed to 1, so the fit never does worse than FOURIER's
    sine/cosine pair plus a geometric offset.
    """

    name = "LOTUS"
    family = "baseline"
    citation = "nguyen2026lotus"

    @classmethod
    def defaults(cls) -> dict:
        return dict(K=2, n_starts=6, max_nfev=2000)

    @staticmethod
    def _shape(p: int, K: int):
        x, _ = time_grid(p, a=0.5)
        k = np.arange(1, K + 1)[None, :]
        return np.sin(k * np.pi * x[:, None]), np.cos(k * np.pi * x[:, None])

    def _predict(self, theta: np.ndarray, p: int, K: int):
        a, b, W = theta[:K], theta[K:2 * K], theta[2 * K:3 * K]
        lam_g, lam_b, d_g, d_b = theta[3 * K:3 * K + 4]
        S, C = self._shape(p, K)
        l = np.arange(p, dtype=float)
        return (S @ (a * W) + np.clip(lam_g, -0.999, 0.999) ** l * d_g,
                C @ (b * W) + np.clip(lam_b, -0.999, 0.999) ** l * d_b)

    def expand(self, sets: dict, q: int, ctx=None):
        from scipy.optimize import least_squares

        K = int(self.cfg["K"])
        depths = sorted(sets)

        def residual(theta):
            r = []
            for p in depths:
                pg, pb = self._predict(theta, p, K)
                r.append(pg - np.asarray(sets[p][0], float))
                r.append(pb - np.asarray(sets[p][1], float))
            return np.concatenate(r)

        # start 1: W = 1, coefficients from the linear (FOURIER-like) solution
        (Ag, yg), (Ab, yb) = _stack(sets, lambda p: self._shape(p, K))
        a0 = _ridge_lstsq(Ag, yg, 1e-8)
        b0 = _ridge_lstsq(Ab, yb, 1e-8)
        starts = [np.concatenate([a0, b0, np.ones(K), [0.5, 0.5, 0.0, 0.0]])]

        scale = float(np.max(np.abs(np.concatenate([yg, yb]))) or 1.0)
        seed = 0 if ctx is None else ctx.seed
        rng = np.random.default_rng([int(seed), 0x107A5, K])
        for _ in range(int(self.cfg["n_starts"]) - 1):
            starts.append(np.concatenate([
                rng.normal(0.0, scale, K), rng.normal(0.0, scale, K),
                rng.uniform(0.5, 1.5, K), rng.uniform(0.0, 0.95, 2),
                rng.normal(0.0, 0.3 * scale, 2)]))

        lo = np.concatenate([np.full(3 * K, -np.inf), [-0.999, -0.999, -np.inf, -np.inf]])
        hi = np.concatenate([np.full(3 * K, np.inf), [0.999, 0.999, np.inf, np.inf]])
        best = None
        for x0 in starts:
            try:
                r = least_squares(residual, np.clip(x0, lo + 1e-9, hi - 1e-9),
                                  bounds=(lo, hi), max_nfev=int(self.cfg["max_nfev"]))
            except Exception:                                # a start that will not converge
                continue
            if best is None or r.cost < best.cost:
                best = r
        if best is None:
            return Fourier(q_basis=K).expand(sets, q, ctx)
        return self._predict(best.x, int(q), K)


# ============================================================================
#  Iterative Interpolation
# ============================================================================
@register
class IterInterp(Rule):
    """gamma_i = sum_j u_j f_j(i/p), beta_i = sum_j v_j f_j(i/p) on an orthonormal basis.

    ``basis`` selects the family; Chebyshev is the one the QOKit reference uses,
    evaluated after mapping i/p onto [-1, 1].  C is the number of retained
    functions.  The paper adapts C iteratively as the depth grows; here C is
    limited by the 6 sampled layers per angle, so it is fixed and the fit is a
    single linear solve.
    """

    name = "IterInterp"
    family = "baseline"
    citation = "apte2026iterative"

    @classmethod
    def defaults(cls) -> dict:
        return dict(C=3, basis="chebyshev", ridge=1e-8)

    def _design(self, p: int):
        i = np.arange(1, p + 1, dtype=float) / p
        z = 2.0 * i - 1.0                                   # [0, 1] -> [-1, 1]
        C = int(self.cfg["C"])
        name = self.cfg["basis"]
        if name == "chebyshev":
            cols = [np.polynomial.chebyshev.Chebyshev.basis(j)(z) for j in range(C)]
        elif name == "legendre":
            cols = [np.polynomial.legendre.Legendre.basis(j)(z) for j in range(C)]
        elif name == "fourier":
            cols = [np.ones_like(z)] + [
                (np.sin if j % 2 else np.cos)((j // 2 + 1) * np.pi * i) for j in range(1, C)]
        else:
            raise ValueError(f"unknown basis {name!r}")
        d = np.column_stack(cols)
        return d, d.copy()

    def expand(self, sets: dict, q: int, ctx=None):
        (Ag, yg), (Ab, yb) = _stack(sets, self._design)
        u = _ridge_lstsq(Ag, yg, self.cfg["ridge"])
        v = _ridge_lstsq(Ab, yb, self.cfg["ridge"])
        dg, db = self._design(int(q))
        return dg @ u, db @ v
