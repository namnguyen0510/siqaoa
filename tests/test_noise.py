"""
Noise checks: the kernel is the NoiseModel's channel, level 0 is the noiseless
study, the EPG matching hits its target, readout is the ReadoutError map, shots
are the hardware's sampling law, re-scoring is never charged, and the paired
statistics say what they claim.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from siqaoa.engine import QAOAEngine
from siqaoa.instances import make_instance
from siqaoa_noise import dmkernel
from siqaoa_noise.engine import NoisyQAOAEngine
from siqaoa_noise.model import (PRESETS, NoiseSpec, apply_readout, build_program,
                                compile_program, gate_counts, program_circuit)
from siqaoa_noise.report import _holm, paired_table
from siqaoa_noise.study import SIQAOA, NoiseStudyConfig

needs_numba = pytest.mark.skipif(not dmkernel.available(), reason="numba not installed")


@pytest.fixture(scope="module")
def graphs():
    return {gt: make_instance(gt, 6, np.random.default_rng(5), f"t_{gt}", seed=5)
            for gt in ("3-regular", "weighted-3-regular", "erdos-renyi")}


def _angles(p, m=2, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.2, 1.2, (m, p)), rng.uniform(-1.2, 1.2, (m, p))


def _aer_dm(inst, spec, G, B, form="kraus"):
    from qiskit_aer import AerSimulator

    p = G.shape[1]
    qc, gam, bet = program_circuit(build_program(inst, p, spec.gate_set), inst.n, p)
    sim = AerSimulator(method="density_matrix", noise_model=spec.noise_model(form=form),
                       max_parallel_threads=1)
    binds = [{**{gam[l]: G[:, l].tolist() for l in range(p)},
              **{bet[l]: B[:, l].tolist() for l in range(p)}}]
    res = sim.run(qc, parameter_binds=binds, shots=1).result()
    return np.array([np.asarray(res.data(k)["probs"]) for k in range(G.shape[0])])


def _kernel(inst, spec, G, B):
    p = G.shape[1]
    c = compile_program(build_program(inst, p, spec.gate_set), inst.n, p, spec)
    out = np.empty((G.shape[0], 1 << inst.n))
    dmkernel.dm_probs_batch(G, B, inst.n, c.pass_qa, c.pass_qb, c.pass_off, c.kind, c.s0,
                            c.s1, c.layer, c.cg, c.cb, c.c0, c.par, out)
    return out


# ============================================================================
#  The kernel is the NoiseModel's channel
# ============================================================================
@needs_numba
@pytest.mark.parametrize("gate_set", ["cx", "rzz"])
@pytest.mark.parametrize("components", [("depol",), ("relax",), ("depol", "relax")])
@pytest.mark.parametrize("preset", ["heron-r2", "eagle-r3"])
def test_kernel_matches_aer_noise_model(graphs, gate_set, components, preset):
    for inst in graphs.values():
        spec = NoiseSpec.from_preset(preset, level=3.0, gate_set=gate_set,
                                     components=components)
        G, B = _angles(3)
        assert np.abs(_kernel(inst, spec, G, B) - _aer_dm(inst, spec, G, B)).max() < 1e-12


@needs_numba
@pytest.mark.parametrize("gate_set", ["cx", "rzz"])
def test_kernel_matches_gate_by_gate_quantum_info(graphs, gate_set):
    """Independent of Aer: evolve a DensityMatrix gate by gate, error after gate."""
    from qiskit.quantum_info import DensityMatrix

    inst = graphs["weighted-3-regular"]
    spec = NoiseSpec.from_preset("heron-r2", level=1.0, gate_set=gate_set)
    G, B = _angles(2, m=1, seed=4)
    p = 2
    qc, gam, bet = program_circuit(build_program(inst, p, gate_set), inst.n, p)
    bound = qc.assign_parameters({**{gam[l]: G[0, l] for l in range(p)},
                                  **{bet[l]: B[0, l] for l in range(p)}})
    e1, e2 = spec.quantum_errors()
    noisy = {"cx": {"sx": e1, "cx": e2}, "rzz": {"h": e1, "rx": e1, "rzz": e2}}[gate_set]
    rho = DensityMatrix.from_label("0" * inst.n)
    for ins in bound.data:
        name = ins.operation.name
        if name == "save_probabilities":
            continue
        q = [bound.find_bit(x).index for x in ins.qubits]
        rho = rho.evolve(ins.operation, qargs=q)
        if name in noisy:
            rho = rho.evolve(noisy[name].to_quantumchannel(), qargs=q)
    ref = np.real(np.diag(rho.data))
    assert np.abs(_kernel(inst, spec, G, B)[0] - ref).max() < 1e-12


def test_aer_standard_form_is_the_same_channel_to_1e_7(graphs):
    """Aer drops mixture terms below ~1e-8; the Kraus form is exact."""
    inst = graphs["3-regular"]
    spec = NoiseSpec.from_preset("heron-r2", level=1.0)
    G, B = _angles(2, m=1)
    a = _aer_dm(inst, spec, G, B, form="kraus")
    b = _aer_dm(inst, spec, G, B, form="standard")
    assert np.abs(a - b).max() < 1e-7


@needs_numba
@pytest.mark.parametrize("gate_set", ["cx", "rzz"])
def test_decomposition_is_the_ideal_circuit(graphs, gate_set):
    """With every channel off, the compiled program is the ideal QAOA circuit."""
    for inst in graphs.values():
        spec = NoiseSpec.from_preset("heron-r2", level=0.0, gate_set=gate_set)
        G, B = _angles(4, m=3, seed=2)
        ideal = QAOAEngine(inst, backend="numpy").probabilities(G, B)
        assert np.abs(_kernel(inst, spec, G, B) - ideal).max() < 1e-12


def test_level_zero_is_bit_identical_to_the_ideal_engine(graphs):
    backend = "numba" if dmkernel.available() else "numpy"
    for inst in graphs.values():
        G, B = _angles(5, m=3)
        ref = QAOAEngine(inst, backend=backend).probabilities(G, B)
        for nb in ("aer",) + (("numba",) if dmkernel.available() else ()):
            eng = NoisyQAOAEngine(inst, NoiseSpec.from_preset("heron-r2", level=0.0),
                                  noise_backend=nb, ideal_backend=backend)
            assert np.array_equal(eng.probabilities(G, B), ref)


@needs_numba
def test_noisy_distribution_is_a_distribution(graphs):
    inst = graphs["erdos-renyi"]
    eng = NoisyQAOAEngine(inst, NoiseSpec.from_preset("eagle-r3", level=4.0))
    P = eng.exact_probabilities(*_angles(6, m=4))
    assert np.all(P >= 0.0)
    assert np.allclose(P.sum(axis=1), 1.0, atol=1e-12)


# ============================================================================
#  The channel parameters
# ============================================================================
@pytest.mark.parametrize("preset", sorted(PRESETS))
@pytest.mark.parametrize("level", [0.1, 1.0, 3.0])
def test_epg_matching_hits_the_target(preset, level):
    from qiskit.quantum_info import average_gate_fidelity

    spec = NoiseSpec.from_preset(preset, level=level)
    eff = spec.effective()
    e1, e2 = spec.quantum_errors()
    for err, tgt, clipped in ((e1, eff["epg1_target"], eff["epg1_clipped"]),
                              (e2, eff["epg2_target"], eff["epg2_clipped"])):
        if err is None or clipped:
            continue
        r = 1.0 - average_gate_fidelity(err.to_quantumchannel())
        assert r == pytest.approx(tgt, rel=1e-9, abs=1e-14)


def test_level_scales_every_rate():
    a = NoiseSpec.from_preset("heron-r2", level=1.0).effective()
    b = NoiseSpec.from_preset("heron-r2", level=0.5).effective()
    assert b["epg2_target"] == pytest.approx(0.5 * a["epg2_target"])
    assert b["readout_p01"] == pytest.approx(0.5 * a["readout_p01"])
    assert b["t1_us"] == pytest.approx(2.0 * a["t1_us"])
    assert NoiseSpec.from_preset("heron-r2", level=0.0).is_ideal


def test_components_switch_channels_off():
    spec = NoiseSpec.from_preset("heron-r2", level=1.0, components=("depol",))
    e = spec.effective()
    assert e["relax2"] == (0.0, 1.0) and e["readout_p01"] == 0.0
    # with relaxation off, depolarisation carries the whole EPG
    assert e["depol2"] == pytest.approx(PRESETS["heron-r2"]["epg2"] * 4 / 3)
    ro = NoiseSpec.from_preset("heron-r2", level=1.0, components=("readout",))
    assert not ro.has_gate_noise and not ro.is_ideal


def test_spec_roundtrip_keeps_infinities():
    spec = NoiseSpec.from_preset("depolarizing", level=2.0, gate_set="rzz")
    back = NoiseSpec.from_dict(spec.to_dict())
    assert back == spec and math.isinf(back.t1_us)


def test_gate_counts(graphs):
    inst = graphs["3-regular"]
    E, n, p = inst.n_edges, inst.n, 3
    assert gate_counts(inst, p, "cx") == dict(n_1q=n + 2 * n * p, n_2q=2 * E * p)
    assert gate_counts(inst, p, "rzz") == dict(n_1q=n + n * p, n_2q=E * p)


# ============================================================================
#  Readout and shots
# ============================================================================
def test_readout_is_the_kronecker_confusion_map():
    n = 4
    rng = np.random.default_rng(1)
    P = rng.dirichlet(np.ones(1 << n), size=3)
    A = np.array([[0.97, 0.05], [0.03, 0.95]])            # asymmetric on purpose
    full = np.array([[1.0]])
    for _ in range(n):
        full = np.kron(A, full)
    assert np.abs(apply_readout(P, A, n) - P @ full.T).max() < 1e-15


def test_readout_matches_aer_readout_error_counts(graphs):
    """The analytic map against Aer measuring with the ReadoutError attached."""
    from qiskit_aer import AerSimulator

    inst = graphs["3-regular"]
    spec = NoiseSpec.from_preset("heron-r2", level=6.0, components=("readout",))
    g, b = np.array([0.4, 0.7]), np.array([0.5, 0.2])
    exact = NoisyQAOAEngine(inst, spec, noise_backend="aer").exact_probabilities(g, b)[0]
    qc = QAOAEngine(inst, backend="numpy").circuit(g, b, measure=True)
    shots = 200_000
    counts = AerSimulator(noise_model=spec.noise_model(form="standard"),
                          seed_simulator=11).run(qc, shots=shots).result().get_counts()
    emp = np.zeros(1 << inst.n)
    for key, c in counts.items():
        emp[int(key.replace(" ", ""), 2)] += c / shots
    assert 0.5 * np.abs(emp - exact).sum() < 0.015


def test_shots_are_multinomial_and_reproducible(graphs):
    inst = graphs["weighted-3-regular"]
    spec = NoiseSpec.from_preset("heron-r2", level=0.0)
    G, B = _angles(3, m=2)
    a = NoisyQAOAEngine(inst, spec, shots=256, seed=[3, 1]).probabilities(G, B)
    b = NoisyQAOAEngine(inst, spec, shots=256, seed=[3, 1]).probabilities(G, B)
    assert np.array_equal(a, b)
    assert np.allclose(a.sum(axis=1), 1.0)
    assert np.allclose(a * 256, np.round(a * 256))
    eng = NoisyQAOAEngine(inst, spec, shots=64, seed=9)
    exact = eng.exact_probabilities(G[:1], B[:1])[0]
    mean = np.mean([eng.probabilities(G[:1], B[:1])[0] for _ in range(1000)], axis=0)
    assert 0.5 * np.abs(mean - exact).sum() < 0.03


def test_rescoring_is_never_charged(graphs):
    inst = graphs["erdos-renyi"]
    eng = NoisyQAOAEngine(inst, NoiseSpec.from_preset("heron-r2", level=0.0), shots=128,
                          seed=2)
    g, b = np.array([0.3, 0.6]), np.array([0.4, 0.1])
    eng.energy(g[None, :], b[None, :])
    before = eng.n_evaluations
    m = eng.exact_metrics(g, b)
    mi = eng.ideal_metrics(g, b)
    assert eng.n_evaluations == before
    assert m["ar"] == pytest.approx(mi["ar"], abs=1e-12)      # level 0: exact = ideal


# ============================================================================
#  The report
# ============================================================================
def test_holm():
    p = np.array([0.01, 0.04, 0.03, np.nan, 0.5])
    h = _holm(p)
    assert h[0] == pytest.approx(0.04)                         # 4 x 0.01
    assert h[2] == pytest.approx(0.09)                         # 3 x 0.03
    assert h[1] == pytest.approx(0.09)                         # max(2 x 0.04, 0.09)
    assert h[4] == pytest.approx(0.5)
    assert np.isnan(h[3])


def test_paired_table_signs_and_counts():
    import pandas as pd

    rows = []
    for i in range(6):
        for m, ar in ((SIQAOA, 0.90 + 0.01 * i), ("RIVAL", 0.89 + 0.01 * i + (0.02 if i == 5 else 0))):
            rows.append(dict(noise_level=1.0, shots=0, graph_type="3-regular", n=6, p=4,
                             instance=i, method=m, family="x",
                             protocol="Sampling", ar=ar, p_opt=0.1, ar_ideal=ar,
                             circuits=100.0))
    t = paired_table(pd.DataFrame(rows))
    r = t.iloc[0]
    assert r["method"] == "RIVAL" and r["wins"] == 5 and r["losses"] == 1
    assert r["delta_median"] == pytest.approx(0.01)


def test_config_roundtrip():
    from siqaoa.study import StudyConfig

    ncfg = NoiseStudyConfig(study=StudyConfig(nodes=(6,), depths=(4,), n_instances=2),
                            levels=(1, 0, 0.5), shots=(0, 256), preset="eagle-r3",
                            overrides=dict(readout=[0.02]))
    back = NoiseStudyConfig.from_dict(ncfg.to_dict())
    assert back.levels == (0.0, 0.5, 1.0) and back.shots == (0, 256)
    assert back.overrides["readout"] == (0.02, 0.02)
    assert [c.tag for c in back.conditions()][:2] == ["L0.000", "L0.000-s256"]
