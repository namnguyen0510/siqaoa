"""
optimise.py -- the Optimised track.

Protocol.  COBYLA on the 2p angles, warm started along an INTERP ladder:
depth 1 is optimised from the best of a coarse grid plus a few random starts,
and every later depth in the sweep starts from the previous depth's optimum
raised by repeated application of Zhou et al.'s Eq. (B1).  At p = 40 a cold
COBYLA start in 80 dimensions is not a serious baseline; the ladder is what
makes the comparison fair to the Optimised protocol.

    ladder="sweep"  (default)  a COBYLA run at each reported depth only, warm
                               started from the previous reported depth.  Total
                               budget scales with the sum of the reported
                               depths.
    ladder="full"              a COBYLA run at every intermediate depth, which
                               is the literal INTERP protocol.  Stronger and far
                               more expensive; the budget then scales with
                               sum(1..p_max).

Budget.  ``budget_scale * p`` circuit evaluations per depth, capped at
``budget_cap``.  COBYLA is derivative free, so one evaluation is one circuit and
the count reported is exactly what the hardware would pay.

What is saved.  The final angles at every reported depth, the energy, the
metrics, the number of circuits spent at that depth and cumulatively, and a
thinned trace of the optimisation: every improvement of the best-so-far
objective, down-sampled to at most ``trace_max`` entries, each with its angles.
"""
from __future__ import annotations

import time

import numpy as np

from .rules.base import interp_step

__all__ = ["optimise_depth", "optimise_ladder", "OPTIMISERS"]

OPTIMISERS = ("COBYLA", "Nelder-Mead", "Powell", "L-BFGS-B")


class _BudgetReached(Exception):
    pass


class _Objective:
    """-<H_C> with a hard evaluation budget and a best-so-far trace."""

    def __init__(self, engine, p: int, budget: int, trace_max: int = 256):
        self.engine = engine
        self.p = int(p)
        self.budget = int(budget)
        self.trace_max = int(trace_max)
        self.n_eval = 0
        self.best = np.inf
        self.best_x = None
        self.trace = []

    def __call__(self, x) -> float:
        if self.n_eval >= self.budget:
            raise _BudgetReached
        x = np.asarray(x, float)
        self.n_eval += 1
        val = -float(self.engine.energy(x[None, :self.p], x[None, self.p:])[0])
        if val < self.best - 1e-12:
            self.best = val
            self.best_x = x.copy()
            self.trace.append((self.n_eval, val, x.copy()))
        return val

    def thinned_trace(self) -> list[dict]:
        tr = self.trace
        if len(tr) > self.trace_max:
            keep = np.unique(np.linspace(0, len(tr) - 1, self.trace_max).astype(int))
            tr = [tr[i] for i in keep]
        return [dict(n_eval=int(k), energy=float(-v),
                     gamma=[float(t) for t in x[:self.p]],
                     beta=[float(t) for t in x[self.p:]]) for k, v, x in tr]


def optimise_depth(engine, p: int, x0, budget: int, optimizer: str = "COBYLA",
                   rhobeg: float = 0.3, trace_max: int = 256, options: dict | None = None):
    """One local optimisation at depth p from the start ``x0``."""
    from scipy.optimize import minimize

    p = int(p)
    obj = _Objective(engine, p, budget, trace_max)
    x0 = np.asarray(x0, float)
    t0 = time.perf_counter()
    opts = dict(options or {})
    message = "ok"
    try:
        if optimizer == "COBYLA":
            minimize(obj, x0, method="COBYLA",
                     options=dict(maxiter=budget, rhobeg=rhobeg, tol=1e-8, **opts))
        elif optimizer in ("Nelder-Mead", "Powell"):
            minimize(obj, x0, method=optimizer,
                     options=dict(maxfev=budget, xatol=1e-8, fatol=1e-10, **opts))
        elif optimizer == "L-BFGS-B":
            minimize(lambda z: engine.neg_energy_and_grad(z, p), x0, jac=True,
                     method="L-BFGS-B", options=dict(maxiter=max(1, budget // (4 * p + 2)), **opts))
        else:
            raise ValueError(f"unknown optimizer {optimizer!r}; choose from {OPTIMISERS}")
    except _BudgetReached:
        message = "budget"
    except Exception as exc:                                  # a failed local solve is not fatal
        message = f"error: {type(exc).__name__}: {exc}"

    if obj.best_x is None:                                    # nothing was ever evaluated
        obj(x0)
    x = obj.best_x
    return dict(x=x, gamma=x[:p].copy(), beta=x[p:].copy(), energy=-obj.best,
                n_evals=obj.n_eval, seconds=time.perf_counter() - t0,
                trace=obj.thinned_trace(), message=message, optimizer=optimizer)


def _start_p1(engine, rng, restarts: int, grid=(41, 27), gamma_hi: float | None = None):
    """Starting points at p = 1: the best point of a coarse grid, plus random draws."""
    hi = float(gamma_hi if gamma_hi is not None else np.pi)
    gs = np.linspace(0.0, hi, int(grid[0]))
    bs = np.linspace(0.0, np.pi / 2, int(grid[1]))
    G, B = np.meshgrid(gs, bs)
    en = engine.energy(G.reshape(-1, 1), B.reshape(-1, 1))
    k = int(np.argmax(en))
    starts = [np.array([G.ravel()[k], B.ravel()[k]])]
    for _ in range(int(restarts)):
        starts.append(np.array([rng.uniform(0.0, hi), rng.uniform(0.0, np.pi / 2)]))
    return starts


def optimise_ladder(engine, depths, rng, restarts: int = 2, ctx=None,
                    report=None, optimizer: str = "COBYLA", ladder: str = "sweep",
                    budget_scale: int = 200, budget_cap: int = 20_000,
                    trace_max: int = 256, progress=None) -> list[dict]:
    """Run the whole ladder and return one row per reported depth.

    ``depths``  the depths to sweep, ascending.
    ``report``  the subset to emit rows for; defaults to ``depths``.
    """
    depths = sorted(int(p) for p in depths)
    report = set(depths if report is None else [int(p) for p in report])
    p_max = depths[-1]
    gamma_hi = None if ctx is None else max(np.pi, abs(ctx.gamma_end))

    if ladder == "full":
        run_at = list(range(1, p_max + 1))
    elif ladder == "sweep":
        run_at = sorted(set(depths) | {1})
    else:
        raise ValueError("ladder must be 'sweep' or 'full'")

    rows = []
    cum_evals = 0
    cum_seconds = 0.0
    g = b = None
    for p in run_at:
        budget = int(min(budget_scale * p, budget_cap))
        if p == 1:
            n0 = engine.n_evaluations
            best = None
            for k, x0 in enumerate(_start_p1(engine, rng, restarts, gamma_hi=gamma_hi)):
                if progress is not None:
                    progress.stage(f"p=1 {optimizer}: start {k + 1}")
                r = optimise_depth(engine, 1, x0, budget, optimizer, trace_max=trace_max)
                if best is None or r["energy"] > best["energy"]:
                    best = r
            res = best
            res["n_evals"] = engine.n_evaluations - n0            # grid + every restart
        else:
            while g.size < p:                                     # Eq. (B1) warm start
                g, b = interp_step(g), interp_step(b)
            if progress is not None:
                progress.stage(f"p={p} {optimizer}: warm start from p={g.size}, budget {budget}")
            res = optimise_depth(engine, p, np.concatenate([g[:p], b[:p]]), budget,
                                 optimizer, trace_max=trace_max)
        g, b = res["gamma"].copy(), res["beta"].copy()
        cum_evals += int(res["n_evals"])
        cum_seconds += float(res["seconds"])
        if p in report:
            m = engine.metrics(g, b)
            m.pop("p", None)                                      # supplied explicitly below
            rows.append(dict(p=p, gamma=g.copy(), beta=b.copy(),
                             n_evals=int(res["n_evals"]), cum_evals=int(cum_evals),
                             seconds=float(res["seconds"]), cum_seconds=float(cum_seconds),
                             optimizer=optimizer, message=res["message"],
                             trace=res["trace"], **m))
            if progress is not None:
                progress.result(f"p={p}: AR {m['ar']:.4f}, p_opt {m['p_opt']:.3e}, "
                                f"{res['n_evals']} circuits (cum {cum_evals})")
    return rows
