"""
problem.py -- a generated instance, shaped so siqaoa's engine and tracks run it.

The cost the QAOA sees
----------------------
Each family gives an energy E(x) to minimise.  With the X mixer that is
``objective + lambda * penalty`` and lambda is the verified weight from
``penalty.py``; with a constrained mixer it is ``objective`` alone, because the
mixer cannot leave the feasible set and there is nothing to penalise.  siqaoa's
convention is a cost to *maximise* with ``e^{-i gamma H_C}`` per layer, so

    H_C(x) = ( mu_E - E(x) ) / sigma_E

where mu_E and sigma_E are the mean and standard deviation of E over the states
the ansatz can actually reach -- all 2^n for the X mixer, the feasible subspace
for a constrained one.  Consequences, all the same as in the QOBLIB benchmark:

* ``ar = (mu_E - <E>) / (mu_E - E_opt)`` is 0 at the ansatz's own uniform state
  and 1 at the optimum, so it is comparable across families whose energies
  differ by orders of magnitude (a SK ground state and a knapsack profit are
  not on the same scale, and no approximation ratio in the MaxCut sense exists
  for either).
* ``sigma_E(H_C) = 1``, so ``gamma_end = pi / sigma_E = pi`` puts every family
  in the regime the anchors and the optimiser's initial step were set for.
* A constant shift is a global phase and the scale is absorbed by gamma, so the
  state at ``gamma`` is exactly the one ``e^{-i gamma' E}`` gives at
  ``gamma' = -gamma / sigma_E``.

Two optima, deliberately distinguished
--------------------------------------
``c_max`` is the largest H_C among the states that are both reachable and
feasible, so ``ar = 1`` means all the amplitude sits on the best-encoded
optimum.  ``optimal_states``, which sets p_opt, is instead every reachable and
feasible state that attains the *objective* optimum -- a user who measures one
of those has an optimal solution in hand, whatever the slack bits say.  The two
sets coincide for every family except the knapsack, whose slack register gives
an optimal item choice several encodings, only one of which has zero penalty.

If ``--penalty-factor`` is set below 1 the penalty is deliberately too weak; the
global minimum of E then sits outside the feasible set, ``ar`` can exceed 1, and
that is the intended diagnostic rather than a bug.  ``penalty.verified`` in the
record says which case a row is in.

Symmetry folds for T_p
----------------------
T_p sums |gamma| + |beta| over the shortest equivalent schedule, so the fold
must be exact for the output distribution:

* gamma has period ``2 pi sigma_E / g`` when every energy is an integer multiple
  of ``g``, which holds whenever the family's coefficients are commensurate;
* beta has period pi under the X mixer, and pi/2 as well when E is invariant
  under flipping every bit, which is the MaxCut case and essentially never
  happens once a linear field is present;
* beta has period 2 pi under either constrained mixer: adding pi to beta
  multiplies the paired amplitudes by -1 and leaves the unpaired ones alone,
  which is not a global phase.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from .families import InstanceData, cell_key, family_spec, generate
from .mixers import build_mixer
from .penalty import calibrate as calibrate_penalty

__all__ = ["ProblemInstance", "build_instance", "InstanceMismatch", "energy_sha1"]


class InstanceMismatch(RuntimeError):
    """A worker rebuilt an instance whose energies differ from the parent's."""


def energy_sha1(e: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(e, dtype="<f8").tobytes()).hexdigest()


def _coefficient_unit(poly, tol: float = 1e-9):
    """``g`` when every coefficient is an integer multiple of it, else ``None``.

    The energies then live on a lattice of spacing ``g`` and ``e^{-i 2 pi E/g}``
    is a global phase, which is what makes the gamma fold exact.  Only the
    integer case is claimed; anything else returns ``None`` and gamma gets no
    period, which costs a little T_p and never costs correctness.
    """
    coeffs = [abs(float(c)) for c in poly.terms.values() if abs(float(c)) > tol]
    coeffs.append(abs(float(poly.const)))
    coeffs = [c for c in coeffs if c > tol]
    if not coeffs:
        return None
    base = min(coeffs)
    scaled = [c / base for c in coeffs]
    if any(abs(s - round(s)) > 1e-7 * max(1.0, s) for s in scaled):
        return None
    g = 0
    for s in scaled:
        g = math.gcd(g, int(round(s)))
    return base * g if g else None


class ProblemInstance:
    """One generated instance under one mixer, with the fields the engine reads."""

    def __init__(self, data: InstanceData, mixer: str = "X", penalty_factor: float = 1.0,
                 spin_terms: bool = True):
        spec = family_spec(data.family)
        if mixer not in spec.mixers:
            raise ValueError(
                f"family {data.family!r} does not support the {mixer!r} mixer; "
                f"it supports {list(spec.mixers)}")
        self.data = data
        self.mixer_key = mixer
        self.mixer = build_mixer(mixer, data.n, data.mixer_data)
        reach = self.mixer.reachable()

        obj = data.objective_values()
        pen = data.penalty_values()
        constrained_mixer = mixer != "X"
        if constrained_mixer:
            self.penalty = dict(lam=0.0, minimal=0.0, sufficient=0.0, factor=0.0,
                                verified=True, iterations=0, method="mixer",
                                span=float(obj.max() - obj.min()), delta=0.0)
            E = obj
            leak = int(np.count_nonzero(reach & ~data.feasible))
            if leak:
                raise ValueError(
                    f"{data.name}: the {mixer} mixer reaches {leak} state(s) the family "
                    "calls infeasible; the mixer and the constraint disagree")
        else:
            self.penalty = dict(calibrate_penalty(obj, pen, data.feasible,
                                                  factor=penalty_factor))
            E = obj + self.penalty["lam"] * pen

        self.reachable = reach
        sub = E[reach]
        mu, sd = float(sub.mean()), float(sub.std())
        if not sd > 0:
            raise ValueError(f"{data.name}: the energy is constant on the reachable set")

        # ---- what siqaoa's engine, anchors and runner read
        self.name = data.name
        self.key = f"{data.family}|{data.ensemble}|n{data.n}|i{data.index:03d}"
        self.class_key = cell_key(data.family, data.ensemble)
        # the calibration class and the plotting facet.  The mixer is part of it:
        # a schedule's endpoint scales are a property of the ansatz, and the
        # independence mixer's beta scale is not the X mixer's.
        self.graph_type = f"{self.class_key}[{mixer}]"
        self.n = int(data.n)
        self.cuts = (mu - E) / sd
        self.weighted = True
        self.sigma_E = 1.0
        self.w_mean = 1.0
        self.seed = int(data.seed)

        target = reach & data.feasible
        if not target.any():
            raise ValueError(f"{data.name}: no reachable feasible state")
        self.target = target
        self.c_max = float(self.cuts[target].max())
        obj_opt = float(obj[target].min())
        tol = 1e-9 * max(1.0, abs(obj_opt))
        self.optimal_states = np.flatnonzero(target & (obj <= obj_opt + tol)).astype(int).tolist()

        # ---- physical units, for reporting
        self.energy_mu, self.energy_sigma = mu, sd
        self.energy_min, self.energy_max = float(sub.min()), float(sub.max())
        self.objective = obj
        self.objective_opt = obj_opt
        self.feasible = data.feasible
        self.sense = spec.sense
        #: the affine map from the minimised objective to the value the family's
        #: own literature reports (satisfied clauses, selected weight, ...)
        self.report_map = tuple(float(v) for v in data.report_map)
        self.reported_opt = float(self.report(obj_opt))

        # ---- folds
        self.z2_symmetric = False
        poly = data.objective if constrained_mixer else None
        if poly is None:
            poly = data.objective + (data.penalty * self.penalty["lam"])
        unit = _coefficient_unit(poly)
        self.gamma_period = (2.0 * math.pi * sd / unit) if unit else None
        if constrained_mixer:
            self.beta_period = 2.0 * math.pi
        else:
            flip = np.arange(1 << self.n) ^ ((1 << self.n) - 1)
            self.z2_symmetric = bool(np.allclose(self.cuts, self.cuts[flip], atol=1e-12))
            self.beta_period = (math.pi / 2) if self.z2_symmetric else math.pi

        self.spin = (poly.to_spin() if spin_terms and len(poly) <= 40000 else None)
        self.energy_sha1 = energy_sha1(self.cuts)
        self.meta = dict(data.report())
        self.meta.update(
            mixer=mixer, penalty=dict(self.penalty), energy_sha1=self.energy_sha1,
            energy_mu=mu, energy_sigma=sd, energy_min=self.energy_min,
            energy_max=self.energy_max, gamma_period=self.gamma_period,
            beta_period=self.beta_period, z2_symmetric=self.z2_symmetric,
            n_optimal=len(self.optimal_states), reported_opt=self.reported_opt,
            random_guess_ar=0.0)
        self.meta.update(self.mixer.describe())

    def report(self, objective_value):
        off, sign = self.report_map
        return off + sign * np.asarray(objective_value, float)

    # ---------------------------------------------- MaxCut-compatible fields
    @property
    def e_min(self) -> float:
        return self.energy_min

    @property
    def n_edges(self) -> int:
        return int(self.meta.get("objective_terms", 0))

    # --------------------------------------------------------------- folds
    def canonical_angles(self, gammas, betas):
        g = np.asarray(gammas, float).copy()
        b = np.asarray(betas, float).copy()
        if self.gamma_period:
            P = self.gamma_period
            g = np.mod(g + P / 2, P) - P / 2
        P = self.beta_period
        b = np.mod(b + P / 2, P) - P / 2
        return g, b

    # --------------------------------------------------------------- export
    def pauli_terms(self) -> list:
        """``[(qubits, coeff), ...]`` of H_C as Z-strings, for the exact circuit."""
        if self.spin is None:
            raise ValueError("built without spin terms (too many, or spin_terms=False)")
        return self.spin.pauli_terms(scale=-1.0 / self.energy_sigma)

    def to_record(self) -> dict:
        m = dict(self.meta)
        for heavy in ("edges", "clauses", "a", "weights", "mu", "options"):
            m.pop(heavy, None)
        return dict(key=self.key, name=self.name, family=self.data.family,
                    ensemble=self.data.ensemble, class_key=self.class_key,
                    graph_type=self.graph_type,
                    n=self.n, mixer=self.mixer_key, c_max=self.c_max,
                    energy_mu=self.energy_mu, energy_sigma=self.energy_sigma,
                    energy_min=self.energy_min, energy_max=self.energy_max,
                    objective_opt=self.objective_opt, reported_opt=self.reported_opt,
                    report_map=list(self.report_map), sense=self.sense, penalty=dict(self.penalty),
                    gamma_period=self.gamma_period, beta_period=self.beta_period,
                    z2_symmetric=self.z2_symmetric, seed=self.seed,
                    n_optimal=len(self.optimal_states),
                    optimal_states=self.optimal_states[:4096],
                    energy_sha1=self.energy_sha1, meta=m)


def build_instance(family: str, ensemble: str, n: int, index: int, seed: int,
                   mixer: str = "X", penalty_factor: float = 1.0,
                   options: dict | None = None, expect_sha1: str | None = None,
                   spin_terms: bool = True) -> ProblemInstance:
    """Generate, enumerate and wrap one instance; optionally check it against the parent's."""
    data = generate(family, ensemble, n, index, seed, options=options)
    prob = ProblemInstance(data, mixer=mixer, penalty_factor=penalty_factor,
                           spin_terms=spin_terms)
    if expect_sha1 and prob.energy_sha1 != expect_sha1:
        raise InstanceMismatch(
            f"{prob.name}: rebuilt energies differ from the ones the run was planned with "
            f"(sha1 {prob.energy_sha1} != {expect_sha1}). The generator, the options or "
            "numpy changed since this --out was created; use a new --out.")
    return prob
