"""
engine.py -- QAOA evaluation for a generated instance, under any of the mixers.

``QAOAEngine`` fuses the cost phase with the X mixer in a numba kernel, and its
qiskit/qulacs paths build the cost layer from MaxCut edges.  Neither survives a
general diagonal cost or a mixer that is not a product of single-qubit
rotations, so this subclass:

* restricts the backends to ``numba`` and ``numpy``, which apply
  ``exp(-i gamma H_C)`` from the cost vector itself and so run a QUBO with
  fields, a cubic SAT cost or a dense SK coupling equally well;
* routes any non-X mixer through its own numpy layer loop, which starts from
  the mixer's own initial state and calls the mixer between cost layers;
* adds the metrics a constrained problem needs -- how much of the distribution
  is feasible, what the objective looks like restricted to the feasible part,
  and what a single measurement would actually hand back.

The headline ``ar`` stays the one the circuit is optimising: the normalised
gain on the cost the schedule was selected against.  ``ar_feasible`` is the same
ratio computed inside the feasible subspace and is reported beside it, never
instead of it, so the two tracks and the MaxCut study stay on one scale.
"""
from __future__ import annotations

import numpy as np

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa.engine import QAOAEngine, repetitions_to_solution   # noqa: E402

__all__ = ["ProblemEngine"]


class ProblemEngine(QAOAEngine):
    """``QAOAEngine`` on a generated instance, with mixers and feasibility metrics."""

    BACKENDS = ("numba", "numpy")

    def __init__(self, problem, backend: str = "numba", threads: int = 1,
                 max_batch: int = 2048, max_bytes: int | None = None,
                 shots: int = 1024):
        if backend not in self.BACKENDS:
            raise ValueError(
                f"backend {backend!r} cannot run a generated cost: the qiskit and qulacs "
                "paths build the cost layer from MaxCut edges. Use 'numba' (default) or "
                "'numpy'.")
        mixer = problem.mixer
        if not mixer.fused and backend == "numba":
            # the fused kernel is the X mixer; saying so beats silently running
            # a different ansatz than the one that was asked for
            backend = "numpy"
        super().__init__(problem, backend=backend, threads=threads,
                         max_batch=max_batch, max_bytes=max_bytes)
        self.problem = problem
        self.mixer = mixer
        self.shots = int(shots)
        # the parent takes sigma over all 2^n; for a constrained mixer only the
        # reachable part is ever populated, and that is what the anchors use
        self.sigma_E = float(problem.sigma_E)
        self.feasible = np.asarray(problem.feasible, bool)
        self.objective = np.asarray(problem.objective, float)
        feas_obj = self.objective[self.feasible]
        self._obj_mu_feasible = float(feas_obj.mean())
        self._obj_opt = float(problem.objective_opt)
        self._psi0 = mixer.initial_state()

    # ------------------------------------------------------- evaluation
    def probabilities(self, G, B) -> np.ndarray:
        if self.mixer.fused:
            return super().probabilities(G, B)
        G, B = self._as_batch(G, B)
        if G.shape[0] == 0:
            return np.zeros((0, 1 << self.n))
        want = G.shape[0] * (1 << self.n) * 8
        if G.shape[0] > self.rows_per_chunk() and want > 8 * self.max_bytes:
            raise MemoryError(
                f"probabilities() asked for {G.shape[0]} x 2^{self.n} floats "
                f"= {want / 2**30:.2f} GiB, over the "
                f"{8 * self.max_bytes / 2**30:.2f} GiB ceiling. Use energy(), "
                "energy_and_popt() or best_by_group(), which chunk.")
        self.n_evaluations += G.shape[0]
        return self._probs_mixed(G, B)

    def _probs_mixed(self, G: np.ndarray, B: np.ndarray) -> np.ndarray:
        """The layer loop for a non-fused mixer: same structure, mixer swapped."""
        p = G.shape[1]
        dim = 1 << self.n
        out = np.empty((G.shape[0], dim))
        chunk = max(1, min(self.max_batch, (4 << 20) // (dim * 16)))
        table = self._cost_phase_table()
        for s in range(0, G.shape[0], chunk):
            g, b = G[s:s + chunk], B[s:s + chunk]
            m = g.shape[0]
            psi = np.repeat(self._psi0[None, :], m, axis=0)
            for l in range(p):
                gl = g[:, l]
                if table is not None:
                    uniq, inv = table
                    psi *= np.exp(-1j * gl[:, None] * uniq[None, :])[:, inv]
                else:
                    psi *= np.exp(-1j * gl[:, None] * self.cuts[None, :])
                self.mixer.apply(psi, b[:, l])
            np.abs(psi, out=out[s:s + m].view())
            out[s:s + m] **= 2
        return out

    # ---------------------------------------------------------- metrics
    def feasibility_metrics(self, pr: np.ndarray) -> dict:
        """What a user who measured this state once would actually get."""
        P = self.problem
        gain = float(pr @ self.cuts)
        e_mean = P.energy_mu - P.energy_sigma * gain
        span = P.energy_max - P.energy_min
        p_feas = float(pr[self.feasible].sum())
        out = dict(
            energy_phys=e_mean,
            ar_minmax=(P.energy_max - e_mean) / span if span > 0 else float("nan"),
            p_feas=p_feas,
        )
        if p_feas > 0:
            of = float(pr[self.feasible] @ self.objective[self.feasible]) / p_feas
            denom = self._obj_mu_feasible - self._obj_opt
            out["obj_mean_feasible"] = float(P.report(of))
            out["obj_gap_feasible"] = abs(of - self._obj_opt) / max(1.0, abs(self._obj_opt))
            out["ar_feasible"] = ((self._obj_mu_feasible - of) / denom
                                  if abs(denom) > 0 else float("nan"))
        else:
            out["obj_mean_feasible"] = float("nan")
            out["obj_gap_feasible"] = float("nan")
            out["ar_feasible"] = float("nan")
        z = int(np.argmax(pr))
        out.update(mode_state=z, mode_prob=float(pr[z]),
                   mode_feasible=bool(self.feasible[z]),
                   mode_objective=float(P.report(self.objective[z])),
                   mode_optimal=bool(self.opt_mask[z]),
                   shots99=repetitions_to_solution(float(pr[self.opt_mask].sum())),
                   p_hit_shots=1.0 - (1.0 - float(pr[self.opt_mask].sum())) ** self.shots)
        return out

    def metrics_from_probs(self, pr: np.ndarray, g: np.ndarray, b: np.ndarray) -> dict:
        m = super().metrics_from_probs(pr, g, b)
        m.update(self.feasibility_metrics(pr))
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
        """The exact Qiskit circuit: the mixer's own initial state and layers.

        The cost layer is a ``PauliEvolutionGate`` over the commuting Z-strings
        of ``ProblemInstance.pauli_terms``, so it is exact rather than
        Trotterised, and the mixer appends whatever gates it defines itself.
        This is the circuit the statevector path is cross-checked against.
        """
        from qiskit import QuantumCircuit
        from qiskit.circuit.library import PauliEvolutionGate
        from qiskit.quantum_info import SparsePauliOp

        terms = self.problem.pauli_terms()
        op = SparsePauliOp.from_sparse_list(
            [("Z" * len(q), list(q), c) for q, c in terms], num_qubits=self.n)
        qc = QuantumCircuit(self.n, name=f"qaoa_p{len(gammas)}")
        qc.initialize(self._psi0, range(self.n))
        for gm, bt in zip(gammas, betas):
            qc.append(PauliEvolutionGate(op, time=float(gm)), range(self.n))
            self.mixer.qiskit_layer(qc, float(bt))
        if measure:
            qc.measure_all()
        return qc

    # -------------------------------------------------------- diagnostics
    def leakage(self, gammas, betas) -> float:
        """Probability outside the mixer's subspace; must be 0 to machine precision."""
        pr = self.uncounted_probabilities(gammas, betas)
        return float(pr[~self.problem.reachable].sum())

    def describe(self) -> dict:
        return dict(n=self.n, backend=self.backend, mixer=self.mixer.key,
                    dim=1 << self.n, reachable=int(self.problem.reachable.sum()),
                    feasible=int(self.feasible.sum()),
                    n_optimal=len(self.problem.optimal_states),
                    c_max=self.c_max, sigma_E=self.sigma_E,
                    gamma_period=self.problem.gamma_period,
                    beta_period=self.problem.beta_period,
                    penalty=dict(self.problem.penalty))
