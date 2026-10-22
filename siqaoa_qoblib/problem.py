"""
problem.py -- a mapped QOBLIB instance, shaped so siqaoa's engine and tracks run it.

The cost the QAOA sees
----------------------
The mapping gives an energy E(z) to *minimise* (MIP objective plus penalties, in
the model's own units).  siqaoa's convention is a cost H_C to *maximise*, with
``e^{-i gamma H_C}`` in every layer.  The benchmark uses

    H_C(z) = ( mu_E - E(z) ) / sigma_E,        mu_E, sigma_E = mean, std of E over all z

i.e. the gain over random guessing in units of the spectral width.  Three
consequences, all deliberate:

* ``ar = <H_C> / max H_C = (mu_E - <E>) / (mu_E - E_min)`` is 0 for the uniform
  superposition (p = 0) and 1 at the optimum.  An approximation ratio in the
  MaxCut sense does not exist here: E_min is 0 for market split and positive
  for LABS.  This is the quantity ``calibrate_grid`` calls ``r_norm``, and
  ``ar_minmax = (E_max - <E>)/(E_max - E_min)`` is reported beside it.  Both are
  affine in <E>, so every selection, optimisation and calibration decision is
  the one <E> itself would make.
* ``sigma_E(H_C) = 1``, so ``gamma_end = pi / sigma_E = pi`` and every instance
  sits in the regime the Optimised track's p = 1 grid and COBYLA ``rhobeg`` were
  set for.  QOBLIB energies span 1 to 10^6; without this, the grid would miss
  the region that matters by orders of magnitude.  Angles are therefore in units
  of 1/sigma_E: the physical angle is ``gamma / energy_sigma``.  The Sampling
  track is scale-equivariant and does not care.
* A constant shift is a global phase and the scale is absorbed by gamma, so the
  quantum state at (gamma, beta) is exactly the one ``e^{-i gamma' E}`` gives at
  gamma' = -gamma / sigma_E.

Symmetry folds for T_p (``canonical_angles``)
---------------------------------------------
siqaoa folds angles before summing T_p = sum|gamma| + |beta|.  Its MaxCut folds
are not all valid here, so this class supplies its own, each exact:

* beta mod pi, always: ``e^{-i pi sum X} = (-1)^n``, a global phase.
* beta mod pi/2 only when E(z) = E(not z) for every z (no odd-degree Walsh
  term).  The MaxCut fold inserts X^{(x)n}; with a linear field it does not
  commute with the cost, so applying it to a QUBO would change T_p for a
  schedule that is physically different.
* gamma mod 2 pi sigma_E / g when every E(z) - E_min is an integer multiple of
  g: ``e^{-i 2 pi E / g}`` is then a global phase.

``install_canonical_hook`` routes siqaoa's ``canonical_angles`` to these for
QOBLIB instances and leaves MaxCut instances exactly as they were.
"""
from __future__ import annotations

import math

import numpy as np

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa.engine import QAOAEngine, repetitions_to_solution   # noqa: E402

__all__ = ["QoblibProblem", "QoblibEngine", "install_canonical_hook", "build_problem",
           "InstanceMismatch"]


class InstanceMismatch(RuntimeError):
    """A worker rebuilt an instance whose energies differ from the parent's."""


# ============================================================================
#  The hook
# ============================================================================
def install_canonical_hook() -> None:
    """Make siqaoa's ``canonical_angles`` defer to an instance's own folds.

    siqaoa calls ``canonical_angles(instance, gammas, betas)`` from two modules
    (``engine`` for every metric row, ``adaptive`` for every draw).  Both
    bindings are replaced by a dispatcher that calls
    ``instance.canonical_angles(gammas, betas)`` when the instance has one and
    the original function otherwise, so MaxCut behaviour is untouched.
    Idempotent; runs on import of this module, hence in every worker process.
    """
    import siqaoa
    from siqaoa import adaptive as _adaptive
    from siqaoa import engine as _engine

    if getattr(_engine.canonical_angles, "_qoblib_hook", False):
        return
    base = _engine.canonical_angles

    def canonical_angles(instance, gammas, betas):
        own = getattr(instance, "canonical_angles", None)
        if callable(own):
            return own(gammas, betas)
        return base(instance, gammas, betas)

    canonical_angles._qoblib_hook = True
    canonical_angles._base = base
    canonical_angles.__doc__ = base.__doc__
    _engine.canonical_angles = canonical_angles
    _adaptive.canonical_angles = canonical_angles
    siqaoa.canonical_angles = canonical_angles


install_canonical_hook()


# ============================================================================
#  The problem
# ============================================================================
class QoblibProblem:
    """One mapped QOBLIB instance, with the attributes ``QAOAEngine`` reads."""

    def __init__(self, mapped, spin_terms: bool = True):
        spec, info = mapped.spec, mapped.info
        E = np.asarray(mapped.energies, float)
        mu, sd = float(E.mean()), float(E.std())
        if not sd > 0:
            raise ValueError(f"{spec.key}: the energy is constant over all 2^n states")

        # ---- what siqaoa's engine, anchors and runner read
        self.name = spec.instance
        self.key = spec.key
        self.graph_type = spec.class_key                     # the calibration class
        self.n = int(mapped.n)
        self.cuts = (mu - E) / sd                            # normalised gain, maximised
        self.c_max = float(self.cuts.max())
        tol = 1e-9 * max(1.0, float(np.abs(self.cuts).max()))
        self.optimal_states = np.flatnonzero(self.cuts >= self.c_max - tol).astype(int).tolist()
        self.weighted = True
        self.sigma_E = float(self.cuts.std())                # 1 up to rounding
        self.mu_E = float(self.cuts.mean())                  # 0 up to rounding
        self.w_mean = 1.0
        self.seed = None

        # ---- physical units, for reporting
        self.energy_mu, self.energy_sigma = mu, sd
        self.energy_min, self.energy_max = float(E.min()), float(E.max())

        # ---- MIP-level ground truth
        self.feasible = np.asarray(mapped.feasible, bool)
        self.mip_obj = np.asarray(mapped.mip_obj, float)
        self.obj_sense = int(mapped.obj_sense)
        self.mip_opt_mask = np.asarray(mapped.mip_opt_mask, bool)
        self.mip_opt = float(info["mip_opt"])

        # ---- symmetry folds
        self.z2_symmetric = bool(np.array_equal(
            self.cuts, self.cuts[np.arange(1 << self.n) ^ ((1 << self.n) - 1)]))
        g = info.get("gamma_unit")
        self.gamma_period = (2.0 * math.pi * sd / g) if g else None

        self.spec = spec
        self.encoding = mapped.encoding
        self.spin = mapped.spin if spin_terms else None
        self.meta = dict(info)
        self.meta.update(n_optimal=len(self.optimal_states),
                         random_guess_ar=0.0,
                         z2_symmetric_enumerated=self.z2_symmetric,
                         gamma_period=self.gamma_period)

    # ---------------------------------------------- MaxCut-compatible fields
    @property
    def e_min(self) -> float:
        """Minimum energy in physical units (penalties included)."""
        return self.energy_min

    @property
    def n_edges(self) -> int:
        return int(self.meta.get("n_terms", 0))

    # --------------------------------------------------------------- folds
    def canonical_angles(self, gammas, betas):
        """Shortest equivalent schedule for T_p; every fold is exact (module docstring)."""
        g = np.asarray(gammas, float).copy()
        b = np.asarray(betas, float).copy()
        if self.gamma_period:
            P = self.gamma_period
            g = np.mod(g + P / 2, P) - P / 2
        half = np.pi / 2 if self.z2_symmetric else np.pi
        b = np.mod(b + half / 2, half) - half / 2
        return g, b

    # --------------------------------------------------------------- export
    def pauli_terms(self) -> list:
        """``[(qubits, coeff), ...]`` of H_C = (mu_E - E)/sigma_E as Z-strings.

        E = mu_E + sum_S c_S Z_S in the Walsh basis (qubit bit 1 <-> Z = -1), so
        H_C = -sum_S (c_S / sigma_E) Z_S and the constant drops out.
        """
        if self.spin is None:
            raise ValueError("built without spin terms")
        return self.spin.pauli_terms(scale=-1.0 / self.energy_sigma)

    def to_record(self) -> dict:
        """JSON-able description: the spec, the ground truth, no 2^n arrays."""
        rec = dict(key=self.key, name=self.name, class_key=self.graph_type,
                   spec=self.spec.to_dict(), encoding=self.encoding, n=self.n,
                   c_max=self.c_max, energy_mu=self.energy_mu,
                   energy_sigma=self.energy_sigma, energy_min=self.energy_min,
                   energy_max=self.energy_max, mip_opt=self.mip_opt,
                   obj_sense="min" if self.obj_sense > 0 else "max",
                   z2_symmetric=self.z2_symmetric, gamma_period=self.gamma_period,
                   optimal_states=self.optimal_states[:4096], meta=self.meta)
        if self.spin is not None and len(self.spin) <= 20000:
            rec["ising_terms"] = [[list(k), float(c)] for k, c in sorted(self.spin.terms.items())]
        return rec


def build_problem(spec, max_qubits: int = 28, expect_sha1: str | None = None,
                  bkv_table: dict | None = None, spin_terms: bool = True) -> QoblibProblem:
    """Map, enumerate and wrap one instance; optionally check it against the parent's."""
    from .mapping import map_instance

    mi = map_instance(spec, max_qubits=max_qubits, bkv_table=bkv_table, with_spin=spin_terms)
    if expect_sha1 and mi.info.get("energy_sha1") != expect_sha1:
        raise InstanceMismatch(
            f"{spec.key}: rebuilt energies differ from the ones the run was planned with "
            f"(sha1 {mi.info.get('energy_sha1')} != {expect_sha1}). pylotus5 or the LP file "
            "changed since this --out was created; use a new --out.")
    return QoblibProblem(mi, spin_terms=spin_terms)


# ============================================================================
#  The engine
# ============================================================================
class QoblibEngine(QAOAEngine):
    """``QAOAEngine`` on a general diagonal cost, with MIP-level metrics.

    Only the ``numba`` and ``numpy`` backends apply ``exp(-i gamma H_C)`` from the
    cost vector itself, so only they run a QUBO with fields or a HUBO; the
    ``qiskit``/``qulacs`` paths of the parent build the cost layer from MaxCut
    edges.  ``circuit()`` is overridden to build the exact Qiskit circuit from
    the Walsh terms, which is how the cost layer is cross-checked against Aer.
    """

    BACKENDS = ("numba", "numpy")

    def __init__(self, problem: QoblibProblem, backend: str = "numba", threads: int = 1,
                 max_batch: int = 2048, max_bytes: int | None = None, shots: int = 1024):
        if backend not in self.BACKENDS:
            raise ValueError(
                f"backend {backend!r} cannot run a QOBLIB cost: its cost layer is built "
                "from MaxCut edges. Use 'numba' (default) or 'numpy', which apply "
                "exp(-i gamma H_C) from the exact cost vector.")
        super().__init__(problem, backend=backend, threads=threads, max_batch=max_batch,
                         max_bytes=max_bytes)
        self.problem = problem
        self.shots = int(shots)

    # ---------------------------------------------------------- metrics
    def mip_metrics(self, pr: np.ndarray) -> dict:
        """What a user sampling this state would see at the MIP level."""
        P = self.problem
        gain = float(pr @ self.cuts)
        e_mean = P.energy_mu - P.energy_sigma * gain
        span = P.energy_max - P.energy_min
        p_feas = float(pr[P.feasible].sum())
        p_opt_mip = float(pr[P.mip_opt_mask].sum())
        out = dict(
            energy_phys=e_mean,
            ar_minmax=(P.energy_max - e_mean) / span if span > 0 else float("nan"),
            p_feas=p_feas,
            p_opt_mip=p_opt_mip,
            shots99_mip=repetitions_to_solution(p_opt_mip),
            p_hit_shots=1.0 - (1.0 - p_opt_mip) ** self.shots if p_opt_mip < 1 else 1.0,
        )
        if p_feas > 0:
            of = float(pr[P.feasible] @ P.mip_obj[P.feasible]) / p_feas
            out["obj_mean_feasible"] = of
            out["obj_gap_feasible"] = abs(of - P.mip_opt) / max(1.0, abs(P.mip_opt))
        else:
            out["obj_mean_feasible"] = float("nan")
            out["obj_gap_feasible"] = float("nan")
        z = int(np.argmax(pr))
        out.update(mode_state=z, mode_prob=float(pr[z]),
                   mode_feasible=bool(P.feasible[z]),
                   mode_objective=float(P.mip_obj[z]),
                   mode_optimal=bool(P.mip_opt_mask[z]))
        return out

    def metrics_from_probs(self, pr: np.ndarray, g: np.ndarray, b: np.ndarray) -> dict:
        m = super().metrics_from_probs(pr, g, b)
        m.update(self.mip_metrics(pr))
        return m

    def uncounted_probabilities(self, gammas, betas) -> np.ndarray:
        """One distribution for reporting, not charged to ``n_evaluations``."""
        before = self.n_evaluations
        try:
            return self.probabilities(np.asarray(gammas, float)[None, :],
                                      np.asarray(betas, float)[None, :])[0]
        finally:
            self.n_evaluations = before

    # ---------------------------------------------------------- circuit
    def circuit(self, gammas, betas, measure: bool = False):
        """The exact Qiskit circuit: H, then per layer exp(-i gamma H_C) and RX(2 beta).

        ``exp(-i gamma H_C)`` is a ``PauliEvolutionGate`` of the Z-strings of
        ``QoblibProblem.pauli_terms`` (they commute, so it is exact).
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import PauliEvolutionGate
        from qiskit.quantum_info import SparsePauliOp

        terms = self.problem.pauli_terms()
        op = SparsePauliOp.from_sparse_list(
            [("Z" * len(q), q, c) for q, c in terms], num_qubits=self.n)
        qc = QuantumCircuit(self.n, name=f"qaoa_p{len(gammas)}")
        qc.h(range(self.n))
        for gm, bt in zip(gammas, betas):
            qc.append(PauliEvolutionGate(op, time=float(gm)), range(self.n))
            qc.rx(2 * float(bt), range(self.n))
        if measure:
            qc.measure_all()
        return qc
