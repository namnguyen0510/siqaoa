"""tests/test_qoblib.py -- the QOBLIB layer: mapping, ground truth, cost, folds, runner.

Skipped as a whole when pylotus5 (codebase_v5) or the QOBLIB checkout cannot be
found; see siqaoa_qoblib/paths.py for where they are looked for.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from siqaoa_qoblib import paths

try:
    paths.ensure_pylotus5()
    QROOT = paths.find_qoblib()
except (FileNotFoundError, ImportError) as _exc:          # pragma: no cover
    pytest.skip(f"pylotus5 / QOBLIB not found: {_exc}", allow_module_level=True)

from pylotus5 import TIGHT, mip_to_qubo, read_lp           # noqa: E402

from siqaoa_qoblib.bkv import load_bkv                     # noqa: E402
from siqaoa_qoblib.hubo import substitute_defined_variables  # noqa: E402
from siqaoa_qoblib.mapping import InstanceSpec, map_instance  # noqa: E402
from siqaoa_qoblib.polynomial import PBPoly, bit_arrays    # noqa: E402
from siqaoa_qoblib.problem import (InstanceMismatch, QoblibEngine,  # noqa: E402
                                   build_problem)

BKV = load_bkv(QROOT)


def _spec(rel_key: str) -> InstanceSpec:
    from pylotus5.qoblib.catalog import discover
    fam = rel_key.split("/")[0]
    for mf in discover(QROOT, kinds=("lp",), families=[fam]):
        if mf.key == rel_key:
            return InstanceSpec.from_model_file(mf)
    pytest.skip(f"{rel_key} not in this QOBLIB checkout")


def _labs_path(n: int) -> str:
    p = os.path.join(QROOT, "02-labs", "models", "integer", "lp_files", f"labs{n:03d}.lp.xz")
    if not os.path.exists(p):
        pytest.skip(f"{p} missing")
    return p


def _labs_direct(n: int) -> np.ndarray:
    idx = np.arange(1 << n)
    s = [1 - 2 * ((idx >> i) & 1) for i in range(n)]
    E = np.zeros(1 << n)
    for k in range(1, n):
        E += np.sum([s[i] * s[i + k] for i in range(n - k)], axis=0).astype(float) ** 2
    return E


# ============================================================================
#  Polynomials
# ============================================================================
def test_bit_and_spin_bases_agree_and_closed_forms_hold():
    rng = np.random.default_rng(0)
    n = 7
    p = PBPoly.constant(rng.normal())
    for _ in range(25):
        k = rng.integers(1, 5)
        p.add_term(tuple(rng.choice(n, size=k, replace=False)), rng.normal())
    bits = bit_arrays(n, 0, 1 << n)
    vx = p.evaluate(bits)
    s = p.to_spin()
    vs = s.evaluate(bits)
    assert np.allclose(vx, vs, atol=1e-12)
    assert abs(s.mu - vx.mean()) < 1e-12
    assert abs(s.sigma - vx.std()) < 1e-12


# ============================================================================
#  MIP -> HUBO
# ============================================================================
@pytest.mark.parametrize("n", [5, 8, 11])
def test_labs_hubo_is_the_native_labs_energy(n):
    model = read_lp(_labs_path(n))
    hm, why = substitute_defined_variables(model, TIGHT)
    assert hm is not None, why
    assert hm.n == n                                   # N qubits, no auxiliaries
    ok, reason, _ = hm.check_domains()
    assert ok, reason
    E = hm.energies()
    # qubit q is the model variable x#(perm[q] + 1)
    perm = [int(name.split("#")[1]) - 1 for name in hm.qubit_names]
    idx = np.arange(1 << n)
    j = np.zeros(1 << n, dtype=np.int64)
    for q, i in enumerate(perm):
        j |= ((idx >> q) & 1) << i
    assert np.array_equal(E, _labs_direct(n)[j])
    sp = hm.spin_poly()
    assert sp.degree() == 4 and sp.is_z2_symmetric()
    assert abs(sp.sigma - E.std()) < 1e-9 * E.std()
    # the minimum is QOBLIB's optimal LABS energy, and it decodes to a feasible MIP point
    bkv = BKV.get(("02-labs", f"labs{n:03d}"))
    assert bkv is not None and E.min() == bkv["value"]
    x = hm.decode(((int(np.argmin(E)) >> np.arange(n)) & 1).astype(float))
    assert model.is_feasible(x) and np.isclose(model.objective(x), E.min())


def test_substitution_domain_guard_rejects_market_split_slacks():
    """s_i = d_i - a_i.x is structurally 'defined' but not >= 0 for every x."""
    p = os.path.join(QROOT, "01-marketsplit", "models", "binary_linear", "lp_files",
                     "ms_03_050_002.lp.xz")
    if not os.path.exists(p):
        pytest.skip("market split BLP missing")
    hm, why = substitute_defined_variables(read_lp(p), TIGHT)
    assert hm is not None, why
    ok, reason, ranges = hm.check_domains()
    assert not ok and "outside its bounds" in reason


# ============================================================================
#  MIP -> QUBO ground truth
# ============================================================================
def test_mis_ground_truth_matches_qoblib():
    mi = map_instance(_spec("07-independentset/binary_linear/farm"), 20, bkv_table=BKV)
    info = mi.info
    assert mi.encoding == "qubo" and mi.n == 17
    assert info["penalty_exact"] and info["ground_energy_is_objective"]
    assert info["mip_opt"] == 10.0 and info["bkv_match"]
    ground = np.flatnonzero(mi.energies == mi.energies.min())
    assert np.all(mi.mip_opt_mask[ground])
    assert not np.any(mi.mip_opt_mask & ~mi.feasible)
    assert 0 < info["n_feasible"] < 1 << 17            # the clique penalty binds


def test_market_split_optimum_is_the_qoblib_solution():
    mi = map_instance(_spec("01-marketsplit/binary_unconstrained/ms_03_050_002"), 20,
                      bkv_table=BKV)
    assert mi.info["energy_min"] == 0.0 and mi.info["bkv_match"]
    sol = os.path.join(QROOT, "01-marketsplit", "solutions", "ms_03_050_002.opt.sol")
    if os.path.exists(sol):
        xs = [int(float(t)) for t in open(sol).read().split()]
        model = read_lp(mi.spec.path)
        # qubit q is the q-th variable of pylotus5's presolved model; map by name
        order = mip_to_qubo(model, TIGHT).varmap.presolve.orig_index
        names = [model.var_names[k] for k in order]
        z = sum(xs[int(nm.split("#")[1]) - 1] << q for q, nm in enumerate(names))
        assert mi.energies[z] == 0.0


def test_worker_refuses_a_changed_mapping():
    spec = _spec("02-labs/integer/labs008")
    with pytest.raises(InstanceMismatch):
        build_problem(spec, expect_sha1="0" * 40)


# ============================================================================
#  The cost the QAOA sees
# ============================================================================
def test_normalised_cost_and_its_ar():
    P = build_problem(_spec("07-independentset/binary_linear/farm"))
    assert abs(P.cuts.mean()) < 1e-12 and abs(P.cuts.std() - 1.0) < 1e-12
    eng = QoblibEngine(P, backend="numpy")
    m0 = eng.metrics(np.zeros(1), np.zeros(1))          # the uniform superposition
    assert abs(m0["ar"]) < 1e-12
    assert abs(m0["p_feas"] - P.meta["feasible_fraction"]) < 1e-12
    pr = np.zeros(1 << P.n)
    pr[P.optimal_states[0]] = 1.0
    m1 = eng.metrics_from_probs(pr, np.zeros(1), np.zeros(1))
    assert abs(m1["ar"] - 1.0) < 1e-12 and m1["p_opt_mip"] == 1.0
    assert m1["p_feas"] == 1.0 and m1["obj_gap_feasible"] == 0.0 and m1["mode_optimal"]


@pytest.mark.parametrize("key", ["02-labs/integer/labs009",
                                 "07-independentset/binary_linear/mammalia-kangaroo-interactions"])
def test_backends_agree(key):
    P = build_problem(_spec(key))
    rng = np.random.default_rng(3)
    G, B = rng.uniform(0, 2, (3, 5)), rng.uniform(0, 1, (3, 5))
    a = QoblibEngine(P, backend="numpy").probabilities(G, B)
    try:
        b = QoblibEngine(P, backend="numba").probabilities(G, B)
    except RuntimeError:
        pytest.skip("numba not installed")
    assert np.abs(a - b).max() < 1e-12


@pytest.mark.parametrize("key", ["02-labs/integer/labs006",                   # quartic HUBO
                                 "02-labs/quadratic_unconstrained/labs004",   # QUBO, fields
                                 "03-birkhoff/integer_linear/bhD-03/bhD-03-003"])
def test_cost_layer_matches_qiskit(key):
    pytest.importorskip("qiskit")
    from qiskit.quantum_info import Statevector
    P = build_problem(_spec(key))
    eng = QoblibEngine(P, backend="numpy")
    rng = np.random.default_rng(5)
    g, b = rng.uniform(0, 1.5, 3), rng.uniform(0, 0.8, 3)
    sv = Statevector(eng.circuit(g, b)).data
    assert np.abs(np.abs(sv) ** 2 - eng.probabilities(g[None], b[None])[0]).max() < 1e-10


# ============================================================================
#  Symmetry folds used for T_p
# ============================================================================
def test_folds_are_exact_and_the_maxcut_beta_fold_is_not_used_on_fields():
    import siqaoa.engine as E
    P = build_problem(_spec("07-independentset/binary_linear/farm"))
    assert not P.z2_symmetric and P.gamma_period
    eng = QoblibEngine(P, backend="numpy")
    rng = np.random.default_rng(7)
    g, b = rng.uniform(0, 1.5, 3), rng.uniform(0, 0.8, 3)
    base = eng.probabilities(g[None], b[None])[0]
    # beta -> beta + pi and gamma -> gamma + period: identical distributions
    assert np.abs(eng.probabilities(g[None], (b + np.pi)[None])[0] - base).max() < 1e-12
    gg = g.copy(); gg[1] += P.gamma_period
    assert np.abs(eng.probabilities(gg[None], b[None])[0] - base).max() < 1e-10
    # beta -> beta + pi/2 is NOT a symmetry here (a linear field), so it must not be folded
    bb = b.copy(); bb[0] += np.pi / 2
    assert abs(eng.probabilities(g[None], bb[None])[0] @ eng.cuts - base @ eng.cuts) > 1e-3
    cg, cb = E.canonical_angles(P, g, bb)
    assert not np.allclose(cb, E.canonical_angles(P, g, b)[1])
    # the folds that are exact leave T_p unchanged
    cg1, cb1 = E.canonical_angles(P, gg, b + np.pi)
    cg0, cb0 = E.canonical_angles(P, g, b)
    assert np.allclose(np.abs(cg1).sum() + np.abs(cb1).sum(),
                       np.abs(cg0).sum() + np.abs(cb0).sum())


def test_labs_is_z2_symmetric_and_gets_the_half_beta_fold():
    P = build_problem(_spec("02-labs/integer/labs008"))
    assert P.z2_symmetric
    eng = QoblibEngine(P, backend="numpy")
    g, b = np.array([0.3, 0.9]), np.array([0.5, 0.2])
    e0 = eng.probabilities(g[None], b[None])[0] @ eng.cuts
    e1 = eng.probabilities(g[None], (b + [np.pi / 2, 0])[None])[0] @ eng.cuts
    assert abs(e0 - e1) < 1e-12


def test_hook_leaves_maxcut_untouched():
    import siqaoa.engine as E
    from siqaoa.instances import make_instance
    assert getattr(E.canonical_angles, "_qoblib_hook", False)
    inst = make_instance("3-regular", 8, np.random.default_rng(1), "t")
    g, b = np.array([3.5, -2.0]), np.array([1.9, -0.7])
    assert all(np.array_equal(x, y) for x, y in
               zip(E.canonical_angles(inst, g, b), E.canonical_angles._base(inst, g, b)))


# ============================================================================
#  Leave-one-out calibration
# ============================================================================
def test_leave_one_out_plan_never_uses_the_target():
    from siqaoa_qoblib.calibration import plan_sources
    recs = [dict(key=f"A/{i}", class_key="A", n=n) for i, n in enumerate([10, 10, 10, 12])] + \
           [dict(key="B/0", class_key="B", n=10)]
    p0 = plan_sources(recs, window=0)
    assert p0["A/0"] == ["A/1", "A/2"] and p0["A/3"] == [] and p0["B/0"] == []
    p2 = plan_sources(recs, window=2)
    assert p2["A/3"] == ["A/0", "A/1", "A/2"]
    assert all(k not in v for k, v in p2.items())


def test_target_calibration_aggregates_its_sources_only():
    from siqaoa.calibrate import CalibrationSpec, _aggregate
    from siqaoa_qoblib.calibration import scan_key, target_calibration
    spec = CalibrationSpec()
    scans = {}
    for key, kg in (("A/0", 0.5), ("A/1", 1.0), ("A/2", 2.0)):
        scans[scan_key(key, 4)] = dict(instance=key, name=key, n=10, p=4, kappa_gamma=kg,
                                       kappa_beta=0.4, ar=0.9, n_evals=674, seconds=1.0)
    cal = target_calibration(dict(key="A/0", class_key="A", n=10), ["A/1", "A/2"], scans,
                             [4], spec, (0.35, 1.6), (0.2, 1.1))
    cell = cal.get("A", 10, 4)
    centre, rng = _aggregate([1.0, 2.0], spec)
    assert np.isclose(cell.kappa_gamma, centre) and np.allclose(cell.kappa_gamma_range, rng)
    assert cell.n_evals == 2 * 674 and cell.n_instances == 2
    assert target_calibration(dict(key="A/9", class_key="A", n=10), [], scans, [4], spec,
                              (0.35, 1.6), (0.2, 1.1)) is None


# ============================================================================
#  End to end
# ============================================================================
def test_run_qoblib_end_to_end_and_resume(tmp_path):
    from siqaoa_qoblib.report import write_qoblib_reports
    from siqaoa_qoblib.runner import run_qoblib_study
    from siqaoa_qoblib.study import QoblibConfig

    out = str(tmp_path / "run")
    cfg = QoblibConfig(qoblib_root=QROOT, pylotus5_path=paths.find_pylotus5(),
                       families=("02",), min_qubits=7, max_qubits=8, depths=(2, 3),
                       n_samples=3, adaptive_budget=12, budget_scale=4, cal_window=1,
                       cal_grid=(4, 3), cal_refine=1, workers=1, out=out, verbose=0,
                       status_every=0, backend="numpy")
    res = run_qoblib_study(cfg)
    assert res["failed"] == 0 and res["ran"] == 4           # labs007, labs008 x 2 tracks
    rows = [json.loads(line) for line in open(os.path.join(out, "records.jsonl"))]
    methods = {r["method"] for r in rows}
    assert {"COBYLA", "siQAOA", "LogINTERP", "BayesInt", "RAMP"} <= methods
    assert len(methods) == 18                               # 16 rules + siQAOA + COBYLA
    for r in rows:
        assert r["status"] == "ok"
        assert 0.0 <= r["p_opt_mip"] <= 1.0 + 1e-12 and r["p_feas"] > 0.99
        assert r["ar"] <= 1.0 + 1e-12
    sampled = [r for r in rows if r["protocol"] == "Sampling"]
    assert all(r["calibration"] is not None for r in sampled)   # window 1: each has a source
    assert all(r["instance_key"] not in r["calibration_sources"] for r in sampled)
    assert run_qoblib_study(cfg)["ran"] == 0                    # resumes: nothing to do
    info = write_qoblib_reports(out, verbose=False)
    assert info["methods"] == 18
    for f in ("coverage.csv", "summary_qoblib.csv", "summary_table.csv", "calibration.json"):
        assert os.path.exists(os.path.join(out, f)), f
