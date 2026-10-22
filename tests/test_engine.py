"""
Engine checks: the circuit is the QAOA ansatz Qiskit itself builds, <H_C> is the
value Qiskit's own estimator returns, every alternative backend reproduces Aer,
the symmetry folds used for T_p are exact, and the brute-force optimum is right.
"""
from __future__ import annotations

import numpy as np
import pytest

from siqaoa.engine import QAOAEngine, canonical_angles, repetitions_to_solution
from siqaoa.instances import cut_values, make_instance


@pytest.fixture(scope="module")
def u3r8():
    return make_instance("3-regular", 8, np.random.default_rng(7), "u3r_n8_t", seed=7)


@pytest.fixture(scope="module")
def w3r8():
    return make_instance("weighted-3-regular", 8, np.random.default_rng(11), "w3r_n8_t", seed=11)


def test_brute_force_is_exhaustive(u3r8, w3r8):
    for inst in (u3r8, w3r8):
        inst.verify()
        c = cut_values(inst.n, inst.edges)
        assert inst.c_max == pytest.approx(c.max())
        assert inst.e_min == pytest.approx(-c.max())
        assert set(inst.optimal_states) == set(np.flatnonzero(np.isclose(c, c.max())).tolist())
        # MaxCut is invariant under global complement, so optima come in pairs
        assert len(inst.optimal_states) % 2 == 0


def test_circuit_matches_qiskit_qaoa_ansatz(u3r8):
    from qiskit.circuit.library import QAOAAnsatz
    from qiskit.quantum_info import SparsePauliOp, Statevector

    eng = QAOAEngine(u3r8, backend="qiskit")
    p = 3
    rng = np.random.default_rng(0)
    g, b = rng.uniform(0.0, 1.2, p), rng.uniform(-0.6, 0.6, p)

    H_C = SparsePauliOp.from_sparse_list(
        [("", [], sum(w for *_, w in u3r8.edges) / 2)]
        + [("ZZ", [i, j], -w / 2) for i, j, w in u3r8.edges], num_qubits=u3r8.n).simplify()
    ansatz = QAOAAnsatz(cost_operator=H_C, reps=p)
    values = [b[int(str(x)[2:-1])] if str(x).startswith("β") else g[int(str(x)[2:-1])]
              for x in ansatz.parameters]
    ref = Statevector(ansatz.assign_parameters(values).decompose(reps=4)).probabilities()

    ours = eng.probabilities(g[None, :], b[None, :])[0]
    assert np.allclose(ours, ref, atol=1e-10)


def test_expectation_matches_qiskit_estimator(u3r8):
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer.primitives import EstimatorV2

    eng = QAOAEngine(u3r8, backend="qiskit")
    p = 2
    rng = np.random.default_rng(1)
    g, b = rng.uniform(0.0, 1.0, p), rng.uniform(0.0, 0.8, p)

    H_C = SparsePauliOp.from_sparse_list(
        [("", [], sum(w for *_, w in u3r8.edges) / 2)]
        + [("ZZ", [i, j], -w / 2) for i, j, w in u3r8.edges], num_qubits=u3r8.n).simplify()
    qc, _, gam, bet = eng._circuit(p)
    row = [dict(zip(list(gam) + list(bet), np.r_[g, b]))[x] for x in qc.parameters]
    ev = EstimatorV2().run([(qc, H_C, np.array([row]))]).result()[0].data.evs[0]

    assert float(eng.energy(g[None, :], b[None, :])[0]) == pytest.approx(float(ev), abs=1e-9)


@pytest.mark.parametrize("fixture", ["u3r8", "w3r8"])
@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_alternative_backend_matches_aer(fixture, backend, request):
    """Every backend is the same model, to 1e-10 in the probabilities.

    The unweighted and weighted fixtures exercise both cost-layer paths: the
    distinct-cut-value table applies to the first and not to the second.
    """
    if backend == "numba":
        pytest.importorskip("numba")
    inst = request.getfixturevalue(fixture)
    qk = QAOAEngine(inst, backend="qiskit")
    alt = QAOAEngine(inst, backend=backend)
    rng = np.random.default_rng(3)
    for p in (1, 4, 7):
        G = rng.uniform(-2.0, 2.0, (5, p))
        B = rng.uniform(-1.0, 1.0, (5, p))
        assert np.allclose(qk.probabilities(G, B), alt.probabilities(G, B), atol=1e-10)
        assert np.allclose(qk.energy(G, B), alt.energy(G, B), atol=1e-9)


@pytest.mark.parametrize("fixture", ["u3r8", "w3r8"])
def test_numba_parallel_path_is_bit_identical(fixture, request):
    """The threaded kernel must not be a different answer, only a faster one.

    ``threads`` picks between two compilations of the same loop nest; each row
    of the batch is evolved independently, so equality here is exact, not
    approximate, and ``assert_array_equal`` is the right check.
    """
    pytest.importorskip("numba")
    inst = request.getfixturevalue(fixture)
    eng = QAOAEngine(inst, backend="numba")
    rng = np.random.default_rng(17)
    G, B = rng.uniform(-2.0, 2.0, (6, 5)), rng.uniform(-1.0, 1.0, (6, 5))
    eng.threads = 1
    serial = eng.probabilities(G, B)
    eng.threads = 0
    np.testing.assert_array_equal(serial, eng.probabilities(G, B))


def test_batched_equals_one_at_a_time(u3r8):
    eng = QAOAEngine(u3r8, backend="qiskit")
    rng = np.random.default_rng(5)
    G, B = rng.uniform(0, 1.5, (6, 3)), rng.uniform(0, 0.9, (6, 3))
    batch = eng.energy(G, B)
    single = np.array([eng.energy(G[k][None, :], B[k][None, :])[0] for k in range(6)])
    assert np.allclose(batch, single, atol=1e-12)


@pytest.mark.parametrize("fixture", ["u3r8", "w3r8"])
def test_canonical_angles_preserve_the_distribution(fixture, request):
    """The folds used for T_p must not change <H_C> or p_opt."""
    inst = request.getfixturevalue(fixture)
    eng = QAOAEngine(inst, backend="numpy")
    rng = np.random.default_rng(9)
    for p in (1, 3, 5):
        g, b = rng.uniform(-4, 4, p), rng.uniform(-2, 2, p)
        cg, cb = canonical_angles(inst, g, b)
        m0 = eng.metrics(g, b)
        m1 = eng.metrics(cg, cb)
        assert m1["energy"] == pytest.approx(m0["energy"], abs=1e-9)
        assert m1["p_opt"] == pytest.approx(m0["p_opt"], abs=1e-9)
        assert m1["T_p"] <= m0["T_p_raw"] + 1e-9


def test_repetitions_to_solution():
    assert repetitions_to_solution(0.0) == np.inf
    assert repetitions_to_solution(0.999) == 1.0
    assert repetitions_to_solution(0.5) == pytest.approx(np.log(0.01) / np.log(0.5))
    assert repetitions_to_solution(1e-6) > 1e6


def test_zero_angles_give_the_uniform_mixture(u3r8):
    """gamma = beta = 0 leaves |+>^n, so <H_C> is the mean cut."""
    eng = QAOAEngine(u3r8, backend="qiskit")
    z = np.zeros((1, 4))
    assert float(eng.energy(z, z)[0]) == pytest.approx(u3r8.cuts.mean(), abs=1e-9)


# ============================================================================
#  memory bounding and chunk invariance
# ============================================================================
@pytest.mark.parametrize("fixture", ["u3r8", "w3r8"])
def test_reductions_are_exactly_chunk_invariant(fixture, request):
    """A study must not depend on how much memory a worker was given.

    The reducing helpers chunk against ``max_bytes``. If the reduction were a
    plain matmul over whatever block arrived, BLAS would pick a different path
    for a tall block than for a single row and the answer would shift in the
    last bits. Measured at 7e-15 before the per-row reduction was introduced,
    which is enough to flip an argmax between two near-tied candidates.
    """
    inst = request.getfixturevalue(fixture)
    eng = QAOAEngine(inst, backend="numpy")
    rng = np.random.default_rng(23)
    G, B = rng.uniform(-2, 2, (40, 5)), rng.uniform(-1, 1, (40, 5))
    owner = [f"r{k % 4}" for k in range(40)]

    ref = None
    for max_bytes in (1 << 30, 1 << 16, 4096, 1):          # 40 rows down to 1 per chunk
        eng.max_bytes = max_bytes
        e = eng.energy(G, B)
        e2, po = eng.energy_and_popt(G, B)
        e3, best = eng.best_by_group(G, B, owner)
        cur = (e, e2, po, e3, {k: (v[0], v[1]) for k, v in best.items()})
        if ref is None:
            ref = cur
            assert eng.rows_per_chunk() >= 1
            continue
        for a, b in zip(ref[:4], cur[:4]):
            np.testing.assert_array_equal(a, b)
        for lab in ref[4]:
            assert ref[4][lab][0] == cur[4][lab][0]
            np.testing.assert_array_equal(ref[4][lab][1], cur[4][lab][1])


def test_reductions_agree_with_the_direct_computation(u3r8):
    """Chunked or not, the reduction is the energy of each row."""
    eng = QAOAEngine(u3r8, backend="numpy")
    rng = np.random.default_rng(29)
    G, B = rng.uniform(-2, 2, (12, 4)), rng.uniform(-1, 1, (12, 4))
    pr = eng.probabilities(G, B)
    eng.max_bytes = 4096
    assert np.allclose(eng.energy(G, B), pr @ u3r8.cuts, atol=1e-12)
    e, po = eng.energy_and_popt(G, B)
    assert np.allclose(po, pr[:, eng.opt_mask].sum(axis=1), atol=1e-14)
    _, best = eng.best_by_group(G, B, ["a"] * 6 + ["b"] * 6)
    for lab, lo, hi in (("a", 0, 6), ("b", 6, 12)):
        k, row = best[lab]
        assert k == lo + int(np.argmax((pr @ u3r8.cuts)[lo:hi]))
        np.testing.assert_array_equal(row, pr[k])


def test_oversized_batch_raises_instead_of_being_killed(u3r8):
    """An out-of-memory kill in a worker reaches the parent with no traceback.

    Refusing the request in Python is the difference between a diagnosable
    error and a BrokenProcessPool that says nothing about its cause.
    """
    eng = QAOAEngine(u3r8, backend="numpy", max_bytes=1024)
    rng = np.random.default_rng(31)
    G, B = rng.uniform(-2, 2, (5000, 3)), rng.uniform(-1, 1, (5000, 3))
    with pytest.raises(MemoryError, match="chunk"):
        eng.probabilities(G, B)
    eng.energy(G, B)          # the reducing path handles the same batch fine
