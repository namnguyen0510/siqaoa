"""
engine.py -- exact QAOA evaluation for one MaxCut instance.

Convention (Farhi et al. 2014; Zhou et al., PRX 10, 021067 (2020), Eqs. 3-7)

    |psi_p(gamma, beta)> = e^{-i beta_p H_B} e^{-i gamma_p H_C} ... e^{-i beta_1 H_B} e^{-i gamma_1 H_C} |+>^n
    H_C = sum_{(i,j)} w_ij (1 - Z_i Z_j) / 2        (the cut value, maximised)
    H_B = sum_j X_j

so e^{-i gamma H_C} is a global phase times prod_edges RZZ(-w_ij gamma), and
e^{-i beta H_B} = prod_q RX(2 beta).

Backends
--------
``qiskit``  (the default) Aer's statevector method with batched parameter
    binds: one Aer call evaluates a whole batch of angle sets.
    ``tests/test_engine.py`` checks the circuit against Qiskit's own
    ``QAOAAnsatz`` and <H_C> against ``EstimatorV2``.
``qulacs``  the same circuit on the qulacs C++ simulator.
``numpy``   the same unitary applied by direct vectorised algebra.
``numba``   the same unitary in a JIT-compiled kernel (``kernels.py``).  Fastest
    of the four for the single-circuit calls that dominate this study; see
    ``benchmark_backends.py`` for measured numbers.

The four are the same model, not four models: ``tests/test_engine.py`` asserts
that every alternative agrees with Aer to 1e-10 in the probabilities, on
weighted and unweighted graphs alike.  That check matters most for qulacs, whose
gate conventions differ from Qiskit's in two ways that cancel only if both are
handled:

    * qulacs rotations are exp(+i theta P / 2) where Qiskit's are
      exp(-i theta P / 2), so every angle enters negated;
    * the whole cost layer is applied as one diagonal-observable rotation
      rather than one gate per edge, which is what makes it fast on dense
      graphs.

Both simulators are little-endian, so the bit order of ``cut_values`` needs no
adjustment for either.

Metrics (per schedule)
----------------------
    ar          <H_C> / C_max                                     Zhou et al. Eq. (6)
    p_opt       probability of an optimal cut, complements included
    T_p         sum |gamma_i| + |beta_i| on the symmetry-canonical schedule
    tts99       T_p * max(1, ln(0.01) / ln(1 - p_opt))            Zhou et al. Eq. (12)
    tts_layers  p / p_opt                                          Apte et al. Eq. (2)

``tts_calls``, the protocol-aware time to solution, is added by the track that
produced the schedule: it prices one run at the number of circuits the protocol
spent to obtain those angles, so an optimiser's search cost and a sampler's
selection cost enter on the same footing.
"""
from __future__ import annotations

import math
import os

import numpy as np

__all__ = ["QAOAEngine", "canonical_angles", "repetitions_to_solution", "P_TARGET"]

#: success probability in the TTS definition (Zhou et al. Eq. 12: "taken to be 99%")
P_TARGET = 0.99


def repetitions_to_solution(p_success: float, p_target: float = P_TARGET) -> float:
    """ln(1 - p_d) / ln(1 - p_GS), floored at 1 because one run is always needed.

    ``log1p(-p)``, not ``log(1 - p)``: below p = 1.1e-16 the subtraction rounds
    to exactly 1.0, the log to exactly 0.0, and the division raises.  A MaxCut
    schedule never reaches a p_opt that small, but a constrained mixer started
    from the empty set at shallow depth does, and the answer there is a large
    finite number -- ln(100)/p -- not a crash.  ``log1p`` is accurate down to
    the smallest normal float and agrees with the old form to machine precision
    everywhere above p ~ 1e-8, so no previously computed result changes.
    """
    if p_success <= 0.0:
        return math.inf
    if p_success >= p_target:
        return 1.0
    return max(1.0, math.log1p(-p_target) / math.log1p(-p_success))


def canonical_angles(instance, gammas, betas):
    """The shortest equivalent schedule, used for T_p.

    Different rules return different members of one symmetry class and
    sum |gamma| + |beta| is not invariant across the class.  Each fold below is
    exact for the output distribution and for p_opt:

      * beta_i -> beta_i + pi/2 inserts X^{(x)n}, which commutes with H_C and
        H_B and maps the optimal set onto itself (complements);
      * unweighted with every degree even: e^{-i pi H_C} = 1, so gamma has period pi;
      * unweighted with every degree odd: e^{-i pi H_C} = Z^{(x)n}; commuting it
        to the end flips the sign of every later beta and the trailing Z^{(x)n}
        only changes phases.

    Continuous weights give gamma no period, so only the beta fold applies.
    """
    g = np.asarray(gammas, float).copy()
    b = np.asarray(betas, float).copy()
    if not instance.weighted:
        if instance.meta.get("all_degrees_even"):
            g = np.mod(g + np.pi / 2, np.pi) - np.pi / 2
        elif instance.meta.get("all_degrees_odd"):
            for i in range(g.size):
                k = int(np.floor((g[i] + np.pi / 2) / np.pi))
                g[i] -= k * np.pi
                if k % 2:
                    b[i:] = -b[i:]
    b = np.mod(b + np.pi / 4, np.pi / 2) - np.pi / 4
    return g, b


# ============================================================================
#  numpy backend
# ============================================================================
def _mix(psi: np.ndarray, beta: np.ndarray, n: int, scratch=None) -> np.ndarray:
    """e^{-i beta sum_q X_q} applied row-wise to a (m, 2^n) batch of states.

    The naive form copies both halves of the amplitude pair at every qubit,
    which allocates 2 * 2^n complex numbers per qubit per layer -- at n = 16 and
    p = 40 that is 80 allocations of 1 MB each, and the allocator, not the
    arithmetic, ends up dominating.  Here one scratch buffer is reused and the
    updates are written in place.
    """
    m = psi.shape[0]
    c = np.cos(beta)[:, None, None]
    s = (1j * np.sin(beta))[:, None, None]
    half = psi.size // 2
    if scratch is None or scratch.size < half:
        scratch = np.empty(half, dtype=psi.dtype)
    for q in range(n):
        v = psi.reshape(m, -1, 2, 1 << q)
        a0 = v[:, :, 0, :]
        a1 = v[:, :, 1, :]
        t = scratch[:a0.size].reshape(a0.shape)
        np.multiply(a0, c, out=t)          # t   = c*a0
        t -= s * a1                        # t   = c*a0 - s*a1
        a1 *= c                            # a1  = c*a1
        a1 -= s * a0                       # a1  = c*a1 - s*a0
        a0[...] = t
    return psi


# ============================================================================
#  Engine
# ============================================================================
class QAOAEngine:
    """Exact evaluator for one :class:`~siqaoa.instances.MaxCutInstance`."""

    #: simulator backends; all four agree to 1e-10 (tests/test_engine.py)
    BACKENDS = ("qiskit", "qulacs", "numpy", "numba")

    #: bytes one evaluation call may allocate for output distributions.  The
    #: reducing helpers below chunk against this, so a worker's peak is bounded
    #: whatever a caller asks for.  Override per process with SIQAOA_MAX_BYTES.
    DEFAULT_MAX_BYTES = 256 << 20

    def __init__(self, instance, backend: str = "qiskit", threads: int = 1,
                 max_batch: int = 2048, max_bytes: int | None = None):
        if backend not in self.BACKENDS:
            raise ValueError(f"backend must be one of {self.BACKENDS}")
        if backend == "numba":
            from . import kernels
            if not kernels.available():
                raise RuntimeError(
                    "backend='numba' needs numba installed (pip install numba); "
                    f"the import failed with: {kernels.NUMBA_ERROR}")
        self.inst = instance
        self.n = int(instance.n)
        self.backend = backend
        #: simulator threads.  1 is right under ``run_study.py``, where the
        #: parallelism is across tasks and letting each worker thread as well
        #: oversubscribes the machine.  0 lets the simulator decide, which is
        #: what a single-instance benchmark wants.  qulacs reads OMP_NUM_THREADS
        #: at import, so setting this above 1 for qulacs also needs that in the
        #: environment before the process starts.
        self.threads = int(threads)
        self.max_batch = int(max_batch)
        self.max_bytes = int(max_bytes if max_bytes is not None
                             else os.environ.get("SIQAOA_MAX_BYTES",
                                                 self.DEFAULT_MAX_BYTES))
        self.cuts = instance.cuts
        self.c_max = float(instance.c_max)
        self.sigma_E = float(self.cuts.std())
        self.opt_mask = np.zeros(1 << self.n, dtype=bool)
        self.opt_mask[instance.optimal_states] = True
        self._phase = None
        self._circuits: dict[int, tuple] = {}
        self._sim = None
        self._cut_table = None     # distinct cut values, for the numpy backend
        self._qobs = None          # qulacs cost observable, built on first use
        self._qplus = None
        self._qstate = None
        #: number of circuits evaluated; the protocols read it to price a run
        self.n_evaluations = 0

    # ------------------------------------------------------------- qiskit
    def _simulator(self):
        if self._sim is None:
            from qiskit_aer import AerSimulator
            self._sim = AerSimulator(method="statevector", precision="double",
                                     max_parallel_threads=self.threads,
                                     max_parallel_experiments=1)
        return self._sim

    def _circuit(self, p: int):
        """Parameterised depth-p circuit with ``save_probabilities`` attached."""
        if p not in self._circuits:
            from qiskit import QuantumCircuit
            from qiskit.circuit import ParameterVector
            # the explicit instruction, rather than the QuantumCircuit method Aer
            # monkey-patches on import, so the circuit can be built before the
            # simulator exists
            from qiskit_aer.library import SaveProbabilities
            gam, bet = ParameterVector("g", p), ParameterVector("b", p)
            qc = QuantumCircuit(self.n, name=f"qaoa_p{p}")
            qc.h(range(self.n))
            for l in range(p):
                for i, j, w in self.inst.edges:
                    qc.rzz(-w * gam[l], i, j)
                qc.rx(2 * bet[l], range(self.n))
            sampled = qc.copy()
            sampled.append(SaveProbabilities(self.n, label="probs"), range(self.n))
            self._circuits[p] = (qc, sampled, gam, bet)
        return self._circuits[p]

    def circuit(self, gammas, betas, measure: bool = False):
        """A bound circuit, for drawing, transpiling or hardware execution."""
        from qiskit import QuantumCircuit
        qc = QuantumCircuit(self.n, name=f"qaoa_p{len(gammas)}")
        qc.h(range(self.n))
        for g, b in zip(gammas, betas):
            for i, j, w in self.inst.edges:
                qc.rzz(-w * float(g), i, j)
            qc.rx(2 * float(b), range(self.n))
        if measure:
            qc.measure_all()
        return qc

    def _probs_qiskit(self, G: np.ndarray, B: np.ndarray) -> np.ndarray:
        p = G.shape[1]
        _, sampled, gam, bet = self._circuit(p)
        sim = self._simulator()
        out = np.empty((G.shape[0], 1 << self.n))
        for s in range(0, G.shape[0], self.max_batch):
            g, b = G[s:s + self.max_batch], B[s:s + self.max_batch]
            binds = [{**{gam[l]: g[:, l].tolist() for l in range(p)},
                      **{bet[l]: b[:, l].tolist() for l in range(p)}}]
            res = sim.run(sampled, parameter_binds=binds, shots=1).result()
            for k in range(g.shape[0]):
                out[s + k] = np.asarray(res.data(k)["probs"], float)
        return out

    # -------------------------------------------------------------- qulacs
    def _qulacs_cost(self):
        """The cost observable sum_edges w_ij Z_i Z_j, built once.

        ``e^{-i gamma H_C}`` with ``H_C = sum w (1 - Z Z)/2`` equals, up to a
        global phase that no probability sees,
        ``prod_edges e^{+i gamma w Z_i Z_j / 2}``.  qulacs applies
        ``e^{+i theta O / 2}`` for a diagonal observable ``O``, so the whole
        layer is one gate at ``theta = gamma`` -- independent of how many edges
        the graph has, which is where the speed on dense graphs comes from.
        """
        if getattr(self, "_qobs", None) is None:
            from qulacs import Observable

            obs = Observable(self.n)
            for i, j, w in self.inst.edges:
                obs.add_operator(float(w), f"Z {int(i)} Z {int(j)}")
            self._qobs = obs
        return self._qobs

    def _probs_qulacs(self, G: np.ndarray, B: np.ndarray) -> np.ndarray:
        from qulacs import QuantumCircuit as QCircuit
        from qulacs import QuantumState

        p = G.shape[1]
        obs = self._qulacs_cost()
        if getattr(self, "_qplus", None) is None:
            self._qplus = np.full(1 << self.n, 2.0 ** (-self.n / 2), dtype=complex)
            self._qstate = QuantumState(self.n)
        out = np.empty((G.shape[0], 1 << self.n))
        for k in range(G.shape[0]):
            st = self._qstate
            st.load(self._qplus)                       # |+>^n, no H gates needed
            qc = QCircuit(self.n)
            for l in range(p):
                qc.add_diagonal_observable_rotation_gate(obs, float(G[k, l]))
                mix = -2.0 * float(B[k, l])            # qulacs RX is exp(+i t X/2)
                for q in range(self.n):
                    qc.add_RX_gate(q, mix)
            qc.update_quantum_state(st)
            v = st.get_vector()
            out[k] = (v.real ** 2 + v.imag ** 2)
        return out

    # -------------------------------------------------------------- numpy
    def _cost_phase_table(self):
        """Distinct cut values and the index that maps them back, or ``None``.

        The cost layer is a multiply by ``exp(-i gamma C(z))``.  Computing that
        directly costs 2^n complex exponentials per layer, and on an unweighted
        graph it is enormously redundant: the cut takes only ``|E| + 1`` distinct
        values, 25 of them at n = 16 on a 3-regular graph against 65 536
        amplitudes.  Exponentiating the distinct values and gathering is exact
        and about three orders of magnitude fewer transcendentals.

        Weighted graphs have generically distinct cut values, so the table would
        be as large as the state and buy nothing; there it returns ``None`` and
        the direct form is used.
        """
        if self._cut_table is None:
            uniq, inv = np.unique(self.cuts, return_inverse=True)
            # only worth it when the table is much smaller than the state
            self._cut_table = ((uniq, inv.astype(np.int32))
                               if uniq.size * 8 <= self.cuts.size else False)
        return self._cut_table or None

    def _probs_numpy(self, G: np.ndarray, B: np.ndarray) -> np.ndarray:
        p = G.shape[1]
        dim = 1 << self.n
        out = np.empty((G.shape[0], dim))
        table = self._cost_phase_table()
        # chunk by BYTES, not by element count: a batch of m states occupies
        # m * 2^n * 16 bytes, and once that leaves cache the mixer becomes
        # memory bound and a big batch is slower per item than a small one.
        # Measured at n = 16, p = 40: 16 states per call is ~30% slower per
        # item than 2.  ~4 MB keeps the working set in L2/L3.
        chunk = max(1, min(self.max_batch, (4 << 20) // (dim * 16)))
        scratch = np.empty((min(chunk, G.shape[0]) * dim) // 2, dtype=complex)
        phase = np.empty(dim, dtype=complex)
        for s in range(0, G.shape[0], chunk):
            g, b = G[s:s + chunk], B[s:s + chunk]
            m = g.shape[0]
            psi = np.full((m, dim), 2.0 ** (-self.n / 2), dtype=complex)
            for l in range(p):
                gl = g[:, l]
                if m == 1:
                    if table is not None:
                        uniq, inv = table
                        np.take(np.exp(-1j * gl[0] * uniq), inv, out=phase)
                    else:
                        np.exp(-1j * gl[0] * self.cuts, out=phase)
                    psi *= phase
                elif table is not None:
                    uniq, inv = table
                    psi *= np.exp(-1j * gl[:, None] * uniq[None, :])[:, inv]
                else:
                    psi *= np.exp(-1j * gl[:, None] * self.cuts[None, :])
                _mix(psi, b[:, l], self.n, scratch)
            np.abs(psi, out=out[s:s + m].view())
            out[s:s + m] **= 2
        return out

    # -------------------------------------------------------------- numba
    def _probs_numba(self, G: np.ndarray, B: np.ndarray) -> np.ndarray:
        """The same algebra as ``_probs_numpy``, compiled.

        NumPy cannot fuse, so one mixer qubit costs about eight traversals of
        the state where the arithmetic needs one.  ``kernels.py`` writes the
        butterfly out in real arithmetic and keeps the pair in registers; it
        shares the distinct-cut-value table with the numpy path, so the two
        differ only in how the identical operations are scheduled.
        """
        from . import kernels
        return kernels.qaoa_probs(self.cuts, self._cost_phase_table(),
                                  G, B, self.n, threads=self.threads)

    # --------------------------------------------------------- evaluation
    @staticmethod
    def _as_batch(G, B):
        G = np.atleast_2d(np.asarray(G, float))
        B = np.atleast_2d(np.asarray(B, float))
        if G.shape != B.shape:
            raise ValueError(f"gamma batch {G.shape} and beta batch {B.shape} must match")
        if G.size and not (np.all(np.isfinite(G)) and np.all(np.isfinite(B))):
            raise ValueError("non-finite angle in the batch")
        return G, B

    def probabilities(self, G, B) -> np.ndarray:
        """Output distributions for a batch of angle sets, shape (m, 2^n).

        This returns the whole matrix, so it is the one method that cannot
        bound its own memory.  A request far above the budget is refused here
        rather than left to the OS, because an out-of-memory kill inside a
        worker surfaces as ``BrokenProcessPool`` with no traceback and is
        nearly impossible to diagnose from the parent.  Use :meth:`energy`,
        :meth:`energy_and_popt` or :meth:`best_by_group` for large batches;
        they chunk internally and return the reduction.
        """
        G, B = self._as_batch(G, B)
        if G.shape[0] == 0:
            return np.zeros((0, 1 << self.n))
        want = G.shape[0] * (1 << self.n) * 8
        # never refuse a request the chunker itself could produce.  One row is
        # the smallest possible call and has no cheaper alternative, so a tiny
        # budget must still let it through rather than deadlocking the caller.
        if G.shape[0] > self.rows_per_chunk() and want > 8 * self.max_bytes:
            raise MemoryError(
                f"probabilities() asked for {G.shape[0]} x 2^{self.n} floats "
                f"= {want / 2**30:.2f} GiB, over the {8 * self.max_bytes / 2**30:.2f} GiB "
                f"ceiling. Use energy(), energy_and_popt() or best_by_group(), which "
                f"chunk to {self.rows_per_chunk()} rows, or raise SIQAOA_MAX_BYTES.")
        self.n_evaluations += G.shape[0]
        if self.backend == "qiskit":
            return self._probs_qiskit(G, B)
        if self.backend == "qulacs":
            return self._probs_qulacs(G, B)
        if self.backend == "numba":
            return self._probs_numba(G, B)
        return self._probs_numpy(G, B)

    # ------------------------------------------------- reducing evaluation
    #
    # Everything below evaluates a batch WITHOUT ever holding the whole
    # (m, 2^n) distribution matrix.  That matrix is what killed 64-worker runs
    # at n = 18: the Sampling track asks for 17 rules x 64 draws = 1088 rows,
    # which is 2.1 GiB per worker, and the pool is OOM-killed with no Python
    # traceback.  None of the callers needs the matrix.  They need a reduction
    # of it -- an energy per row, a success probability per row, or the single
    # best row -- so the reduction is done chunk by chunk and only the
    # reduction is kept.
    #
    def rows_per_chunk(self) -> int:
        """How many rows may be evaluated at once under the memory budget."""
        per_row = (1 << self.n) * 8
        return max(1, min(self.max_batch, self.max_bytes // per_row))

    def _chunks(self, G, B):
        G, B = self._as_batch(G, B)
        step = self.rows_per_chunk()
        for s in range(0, G.shape[0], step):
            yield s, self.probabilities(G[s:s + step], B[s:s + step])

    def _row_energies(self, pr: np.ndarray) -> np.ndarray:
        """``pr @ cuts``, row by row, so the result cannot depend on the chunk.

        ``pr @ cuts`` on a (k, 2^n) block is not the same in the last bits as
        the same rows reduced in two blocks, because BLAS picks a different
        path for a tall matrix than for a single row; measured at 7e-15 on real
        distributions.  A per-row dot gives each row a reduction that depends on
        that row alone, which makes the whole study invariant to ``max_bytes``,
        to ``--workers`` and to the batch a caller happens to pass.  It costs
        about 0.5% of the evaluation it accompanies.
        """
        return np.array([np.dot(pr[j], self.cuts) for j in range(pr.shape[0])])

    def energy(self, G, B) -> np.ndarray:
        """<H_C> for each row of the batch, without materialising the batch."""
        G, B = self._as_batch(G, B)
        out = np.empty(G.shape[0])
        for s, pr in self._chunks(G, B):
            out[s:s + pr.shape[0]] = self._row_energies(pr)
        return out

    def ar(self, G, B) -> np.ndarray:
        """Approximation ratio for each row of the batch."""
        return self.energy(G, B) / self.c_max

    def energy_and_popt(self, G, B):
        """``(energy, p_opt)`` per row.  Two reductions in one pass."""
        G, B = self._as_batch(G, B)
        m = G.shape[0]
        en, po = np.empty(m), np.empty(m)
        for s, pr in self._chunks(G, B):
            k = pr.shape[0]
            en[s:s + k] = self._row_energies(pr)
            po[s:s + k] = [pr[j, self.opt_mask].sum() for j in range(k)]
        return en, po

    def best_by_group(self, G, B, owner):
        """Best row of each group, and that row's distribution.

        ``owner[k]`` is the group label of row ``k``.  Returns
        ``(energy, {label: (row_index, probabilities)})``.  At most one
        distribution per group is ever held, so the peak is
        ``n_groups * 2^n * 8`` bytes instead of ``m * 2^n * 8``.  With 17 rules
        at n = 18 that is 34 MiB rather than 2.1 GiB.
        """
        G, B = self._as_batch(G, B)
        owner = list(owner)
        if len(owner) != G.shape[0]:
            raise ValueError(f"owner has {len(owner)} labels for {G.shape[0]} rows")
        en = np.empty(G.shape[0])
        best: dict = {}
        for s, pr in self._chunks(G, B):
            e = self._row_energies(pr)
            en[s:s + e.size] = e
            for j in range(e.size):
                lab = owner[s + j]
                cur = best.get(lab)
                if cur is None or e[j] > en[cur[0]]:
                    best[lab] = (s + j, pr[j].copy())
        return en, best

    def neg_energy_and_grad(self, x: np.ndarray, p: int, h: float = 1e-5):
        """-<H_C> and its central-difference gradient, in one batched call.

        Used by the Optimised track for gradient-based polishing; COBYLA itself
        is derivative free and calls :meth:`energy` directly.
        """
        x = np.asarray(x, float)
        E = np.eye(2 * p) * h
        X = np.vstack([x, x + E, x - E])
        en = self.energy(X[:, :p], X[:, p:])
        return -float(en[0]), -(en[1:1 + 2 * p] - en[1 + 2 * p:]) / (2 * h)

    # ------------------------------------------------------------ metrics
    def metrics(self, gammas, betas) -> dict:
        """Full metric set for one schedule."""
        g = np.asarray(gammas, float)
        b = np.asarray(betas, float)
        pr = self.probabilities(g[None, :], b[None, :])[0]
        return self.metrics_from_probs(pr, g, b)

    def metrics_from_probs(self, pr: np.ndarray, g: np.ndarray, b: np.ndarray) -> dict:
        energy = float(pr @ self.cuts)
        p_opt = float(pr[self.opt_mask].sum())
        cg, cb = canonical_angles(self.inst, g, b)
        T_p = float(np.abs(cg).sum() + np.abs(cb).sum())
        reps = repetitions_to_solution(p_opt)
        return dict(
            p=int(g.size),
            energy=energy,
            cost=-energy,                                    # Ising cost, comparable to e_min
            ar=energy / self.c_max,
            p_opt=p_opt,
            T_p=T_p,
            T_p_raw=float(np.abs(g).sum() + np.abs(b).sum()),
            repetitions_99=reps,
            tts99=T_p * reps if math.isfinite(reps) else math.inf,
            tts_layers=(g.size / p_opt) if p_opt > 0 else math.inf,
        )

    def metrics_batch(self, G, B) -> list[dict]:
        """Metrics for a batch, streamed so the whole matrix is never held."""
        G, B = self._as_batch(G, B)
        out = []
        for s, pr in self._chunks(G, B):
            out += [self.metrics_from_probs(pr[k], G[s + k], B[s + k])
                    for k in range(pr.shape[0])]
        return out
