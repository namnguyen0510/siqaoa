"""
test_problems.py -- the generated-problem benchmark, checked against brute force.

Everything here is verified against something independent of the code under
test: a hand-written enumeration, an exact Qiskit circuit, or a property that
must hold by construction (a unitary preserves the norm; a feasibility-
preserving mixer leaks nothing).  The point is that a wrong cost polynomial or a
wrong mixer would still produce plausible-looking approximation ratios, so
plausibility is not evidence.

    python -m pytest tests/test_problems.py -q
    python tests/test_problems.py                  # unittest, no pytest needed
"""
from __future__ import annotations

import itertools
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from siqaoa_problems import penalty as pen_mod                        # noqa: E402
from siqaoa_problems.engine import ProblemEngine                      # noqa: E402
from siqaoa_problems.families import FAMILIES, generate               # noqa: E402
from siqaoa_problems.mixers import build_mixer                        # noqa: E402
from siqaoa_problems.problem import ProblemInstance, build_instance   # noqa: E402

SMALL = 8          # qubits for the exhaustive checks
TINY = 6           # qubits for the Qiskit cross-checks


def _all_bits(n):
    return [np.array(b, dtype=float) for b in itertools.product([0, 1], repeat=n)]


def _index(bits):
    return int(sum(int(b) << q for q, b in enumerate(bits)))


def _have(module: str) -> bool:
    import importlib.util
    return importlib.util.find_spec(module) is not None


def _cases(n=SMALL):
    for fam, spec in FAMILIES.items():
        for ens in spec.ensembles:
            yield fam, ens, spec, generate(fam, ens, n, 0, 1234)


# ============================================================================
#  The cost polynomials
# ============================================================================
class TestGenerators(unittest.TestCase):

    def test_objective_matches_term_by_term_evaluation(self):
        """The vectorised 2^n evaluation equals a plain loop over assignments."""
        for fam, ens, _, d in _cases(TINY):
            with self.subTest(family=fam, ensemble=ens):
                vec = d.objective_values()
                for bits in _all_bits(d.n):
                    z = _index(bits)
                    self.assertAlmostEqual(vec[z], d.objective.value(bits), places=9,
                                           msg=f"{fam}/{ens} at state {z}")

    def test_penalty_is_non_negative_and_vanishes_on_feasible(self):
        for fam, ens, _, d in _cases():
            with self.subTest(family=fam, ensemble=ens):
                pen = d.penalty_values()
                self.assertGreaterEqual(float(pen.min()), -1e-9)
                # the penalty must be zero somewhere inside the feasible set, or
                # no weight can make the QUBO reproduce the problem
                self.assertTrue(np.any((pen <= 1e-9) & d.feasible),
                                f"{fam}/{ens}: penalty never vanishes on a feasible state")

    def test_mis_ground_truth_by_enumerating_independent_sets(self):
        """The MIS optimum equals the best weight over all independent subsets.

        Enumerated from the edge list directly, not from the cost polynomial the
        benchmark builds, so a wrong polynomial cannot agree with it by
        construction.
        """
        for ens in FAMILIES["mis"].ensembles:
            with self.subTest(ensemble=ens):
                d = generate("mis", ens, SMALL, 3, 99)
                edges = {tuple(e) for e in d.meta["edges"]}
                w = np.asarray(d.meta["weights"], float)
                best = 0.0
                for k in range(d.n + 1):
                    for sub in itertools.combinations(range(d.n), k):
                        if any((min(a, b), max(a, b)) in edges
                               for a, b in itertools.combinations(sub, 2)):
                            continue
                        best = max(best, float(w[list(sub)].sum()))
                opt, _ = d.optimum()
                self.assertAlmostEqual(-opt, best, places=9, msg=f"mis/{ens}")

    def test_graph_ensembles_have_the_shape_they_claim(self):
        for ens in ("erdos-renyi", "3-regular", "unit-disk"):
            with self.subTest(ensemble=ens):
                d = generate("mis", ens, 10, 0, 44)
                edges = [tuple(e) for e in d.meta["edges"]]
                deg = np.zeros(d.n, int)
                for a, b in edges:
                    self.assertNotEqual(a, b)
                    deg[a] += 1
                    deg[b] += 1
                self.assertEqual(len(edges), len(set(edges)), "a repeated edge")
                if ens == "3-regular":
                    self.assertTrue(np.all(deg == 3), f"degrees are {deg.tolist()}")
                # connected: every vertex reachable from 0
                seen, stack = {0}, [0]
                adj = {v: set() for v in range(d.n)}
                for a, b in edges:
                    adj[a].add(b)
                    adj[b].add(a)
                while stack:
                    for u in adj[stack.pop()]:
                        if u not in seen:
                            seen.add(u)
                            stack.append(u)
                self.assertEqual(len(seen), d.n, "the graph is disconnected")

    def test_vertex_cover_is_the_complement_of_an_independent_set(self):
        d = generate("vertex-cover", "erdos-renyi", SMALL, 1, 5)
        idx = np.arange(1 << d.n)
        for z in idx[d.feasible][:200]:
            chosen = {q for q in range(d.n) if (z >> q) & 1}
            for a, b in [tuple(e) for e in d.meta["edges"]]:
                self.assertTrue(a in chosen or b in chosen,
                                f"state {z} is called feasible but leaves ({a},{b}) uncovered")

    def test_sat_reports_satisfied_clauses(self):
        """The reported optimum is m - min unsatisfied, not the raw cost."""
        for k in (2, 3):
            d = generate(f"max-{k}-sat", "random", SMALL, 0, 17)
            opt, _ = d.optimum()
            m = d.meta["n_clauses"]
            self.assertAlmostEqual(float(d.reported(opt)), m - opt, places=9)
            self.assertLessEqual(float(d.reported(opt)), m)
            # a clause is unsatisfied exactly when every literal is false
            vec = d.objective_values()
            for bits in _all_bits(d.n)[:64]:
                unsat = sum(1 for cl in d.meta["clauses"]
                            if all(bits[v] != p for v, p in cl))
                self.assertAlmostEqual(vec[_index(bits)], unsat, places=9)

    def test_knapsack_feasibility_is_the_weight_budget(self):
        d = generate("qknapsack", "random", 12, 0, 7)
        w = np.asarray(d.meta["weights"], float)
        cap = d.meta["capacity"]
        for z in range(0, 1 << d.n, 37):
            load = sum(w[i] for i in range(d.meta["n_items"]) if (z >> i) & 1)
            self.assertEqual(bool(d.feasible[z]), load <= cap + 1e-9)

    def test_instances_are_reproducible_and_distinct(self):
        a = build_instance("mis", "erdos-renyi", SMALL, 0, 11, spin_terms=False)
        b = build_instance("mis", "erdos-renyi", SMALL, 0, 11, spin_terms=False)
        c = build_instance("mis", "erdos-renyi", SMALL, 1, 11, spin_terms=False)
        self.assertEqual(a.energy_sha1, b.energy_sha1)
        self.assertNotEqual(a.energy_sha1, c.energy_sha1)

    def test_rebuild_mismatch_is_refused(self):
        from siqaoa_problems.problem import InstanceMismatch
        with self.assertRaises(InstanceMismatch):
            build_instance("mis", "erdos-renyi", SMALL, 0, 11, expect_sha1="deadbeef",
                           spin_terms=False)


# ============================================================================
#  The penalty weight
# ============================================================================
class TestPenalty(unittest.TestCase):

    def test_verified_weight_reproduces_the_constrained_optimum(self):
        for fam in ("mis", "max-clique", "vertex-cover", "portfolio", "qknapsack"):
            ens = FAMILIES[fam].ensembles[0]
            with self.subTest(family=fam):
                d = generate(fam, ens, SMALL if fam != "qknapsack" else 12, 2, 21)
                P = ProblemInstance(d, mixer="X", spin_terms=False)
                self.assertTrue(P.penalty["verified"])
                obj, pen = d.objective_values(), d.penalty_values()
                E = obj + P.penalty["lam"] * pen
                best = np.flatnonzero(E <= E.min() + 1e-9)
                self.assertTrue(np.all(d.feasible[best]),
                                f"{fam}: the penalised minimiser is infeasible")
                self.assertAlmostEqual(float(obj[best].min()), P.objective_opt, places=8)

    def test_the_minimal_weight_is_minimal(self):
        """Just below the bisection's answer, the guarantee must actually fail."""
        d = generate("mis", "erdos-renyi", SMALL, 4, 33)
        obj, pen = d.objective_values(), d.penalty_values()
        res = pen_mod.calibrate(obj, pen, d.feasible)
        self.assertTrue(pen_mod.verify(obj, pen, d.feasible, res["minimal"]))
        self.assertFalse(pen_mod.verify(obj, pen, d.feasible, res["minimal"] * 0.9))

    def test_closed_form_bound_is_sufficient(self):
        for fam in ("mis", "portfolio", "qknapsack"):
            ens = FAMILIES[fam].ensembles[0]
            d = generate(fam, ens, 10 if fam != "qknapsack" else 12, 0, 8)
            obj, pen = d.objective_values(), d.penalty_values()
            lam = pen_mod.sufficient_lambda(obj, pen)
            self.assertTrue(pen_mod.verify(obj, pen, d.feasible, lam), fam)

    def test_too_weak_a_penalty_is_reported_not_hidden(self):
        d = generate("mis", "erdos-renyi", SMALL, 4, 33)
        P = ProblemInstance(d, mixer="X", penalty_factor=0.2, spin_terms=False)
        self.assertFalse(P.penalty["verified"])
        # the ground truth stays the constrained optimum, so the reward for
        # leaving the feasible set shows up as ar above 1 rather than silently
        self.assertGreater(float(P.cuts.max()), P.c_max)


# ============================================================================
#  The mixers
# ============================================================================
class TestMixers(unittest.TestCase):

    def _psi(self, mixer, m=3, seed=0):
        rng = np.random.default_rng(seed)
        psi = (rng.normal(size=(m, 1 << mixer.n))
               + 1j * rng.normal(size=(m, 1 << mixer.n)))
        psi /= np.linalg.norm(psi, axis=1, keepdims=True)
        return psi

    def test_every_mixer_is_unitary(self):
        for fam, ens, spec, d in _cases():
            for key in spec.mixers:
                with self.subTest(family=fam, mixer=key):
                    mx = build_mixer(key, d.n, d.mixer_data)
                    psi = self._psi(mx)
                    before = np.linalg.norm(psi, axis=1)
                    mx.apply(psi, np.array([0.3, -1.1, 2.0]))
                    np.testing.assert_allclose(np.linalg.norm(psi, axis=1), before,
                                               rtol=0, atol=1e-12)

    def test_constrained_mixers_never_leave_their_subspace(self):
        for fam, ens, spec, d in _cases():
            for key in spec.mixers:
                if key == "X":
                    continue
                with self.subTest(family=fam, mixer=key):
                    P = ProblemInstance(d, mixer=key, spin_terms=False)
                    eng = ProblemEngine(P, backend="numpy")
                    rng = np.random.default_rng(4)
                    for _ in range(3):
                        g = rng.uniform(-2, 2, size=5)
                        b = rng.uniform(-2, 2, size=5)
                        self.assertLess(eng.leakage(g, b), 1e-24,
                                        f"{fam}[{key}] put amplitude outside its subspace")

    def test_constrained_subspace_is_the_feasible_set(self):
        for fam, ens, spec, d in _cases():
            for key in spec.mixers:
                if key == "X":
                    continue
                with self.subTest(family=fam, mixer=key):
                    mx = build_mixer(key, d.n, d.mixer_data)
                    reach = mx.reachable()
                    self.assertTrue(np.all(d.feasible[reach]),
                                    f"{fam}[{key}] reaches an infeasible state")
                    self.assertGreater(int(reach.sum()), 0)

    def test_initial_state_is_normalised_and_inside(self):
        for fam, ens, spec, d in _cases():
            for key in spec.mixers:
                mx = build_mixer(key, d.n, d.mixer_data)
                psi = mx.initial_state()
                self.assertAlmostEqual(float(np.vdot(psi, psi).real), 1.0, places=12)
                self.assertLess(float(np.abs(psi[~mx.reachable()]).max(initial=0.0)), 1e-15)

    def test_matches_an_exact_qiskit_circuit(self):
        try:
            from qiskit.quantum_info import Statevector
        except ImportError:
            self.skipTest("qiskit not installed")

        rng = np.random.default_rng(6)
        for fam, ens, spec, d in _cases(TINY):
            for key in spec.mixers:
                with self.subTest(family=fam, ensemble=ens, mixer=key):
                    P = ProblemInstance(d, mixer=key)
                    eng = ProblemEngine(P, backend="numpy")
                    g = rng.uniform(-1.2, 1.2, size=3)
                    b = rng.uniform(-1.2, 1.2, size=3)
                    pr = eng.uncounted_probabilities(g, b)
                    sv = np.abs(Statevector(eng.circuit(g, b)).data) ** 2
                    np.testing.assert_allclose(pr, sv, rtol=0, atol=1e-9)


# ============================================================================
#  The engine
# ============================================================================
class TestEngine(unittest.TestCase):

    def test_numpy_and_numba_agree(self):
        if not _have("numba"):
            self.skipTest("numba not installed")
        from siqaoa import kernels
        if not kernels.available():
            self.skipTest("numba not usable: " + str(kernels.NUMBA_ERROR))
        rng = np.random.default_rng(2)
        for fam, ens, spec, d in _cases():
            with self.subTest(family=fam, ensemble=ens):
                P = ProblemInstance(d, mixer="X", spin_terms=False)
                a = ProblemEngine(P, backend="numpy")
                b = ProblemEngine(P, backend="numba")
                g = rng.uniform(-1, 1, size=4)
                bt = rng.uniform(-1, 1, size=4)
                np.testing.assert_allclose(a.uncounted_probabilities(g, bt),
                                           b.uncounted_probabilities(g, bt),
                                           rtol=0, atol=1e-12)

    def test_constrained_mixer_forces_the_numpy_backend(self):
        d = generate("mis", "erdos-renyi", SMALL, 0, 2)
        P = ProblemInstance(d, mixer="independence", spin_terms=False)
        eng = ProblemEngine(P, backend="numba")
        self.assertEqual(eng.backend, "numpy")

    def test_ar_is_zero_at_the_uniform_state_and_one_at_the_optimum(self):
        for fam, ens, spec, d in _cases():
            with self.subTest(family=fam, ensemble=ens):
                P = ProblemInstance(d, mixer="X", spin_terms=False)
                eng = ProblemEngine(P, backend="numpy")
                flat = np.full(1 << P.n, 2.0 ** -P.n)
                self.assertAlmostEqual(eng.metrics_from_probs(
                    flat, np.zeros(1), np.zeros(1))["ar"], 0.0, places=9)
                # ar = 1 at the best-ENCODED optimum, the one c_max is taken at
                best = int(np.flatnonzero(P.target)[
                    int(np.argmax(P.cuts[P.target]))])
                point = np.zeros(1 << P.n)
                point[best] = 1.0
                m = eng.metrics_from_probs(point, np.zeros(1), np.zeros(1))
                self.assertAlmostEqual(m["ar"], 1.0, places=9)
                self.assertAlmostEqual(m["p_opt"], 1.0, places=9)
                self.assertAlmostEqual(m["p_feas"], 1.0, places=9)

    def test_every_optimal_state_hands_back_an_optimal_solution(self):
        """p_opt counts an optimal assignment even where the encoding is not unique.

        The knapsack's slack register gives an optimal item choice several
        encodings; only one has zero penalty, so only that one reaches ar = 1.
        A user who measures any of them still holds an optimal knapsack, which
        is what p_opt is for, so all of them count.
        """
        for fam, ens, spec, d in _cases():
            with self.subTest(family=fam, ensemble=ens):
                P = ProblemInstance(d, mixer="X", spin_terms=False)
                eng = ProblemEngine(P, backend="numpy")
                obj = d.objective_values()
                for z in P.optimal_states[:8]:
                    point = np.zeros(1 << P.n)
                    point[z] = 1.0
                    m = eng.metrics_from_probs(point, np.zeros(1), np.zeros(1))
                    self.assertAlmostEqual(obj[z], P.objective_opt, places=9)
                    self.assertAlmostEqual(m["p_opt"], 1.0, places=9)
                    self.assertAlmostEqual(m["p_feas"], 1.0, places=9)
                    self.assertLessEqual(m["ar"], 1.0 + 1e-9)

    def test_p_opt_counts_only_feasible_optima(self):
        d = generate("mis", "erdos-renyi", SMALL, 0, 12)
        P = ProblemInstance(d, mixer="X", spin_terms=False)
        obj = d.objective_values()
        for z in P.optimal_states:
            self.assertTrue(d.feasible[z])
            self.assertAlmostEqual(obj[z], P.objective_opt, places=9)

    def test_symmetry_folds_leave_the_physics_alone(self):
        rng = np.random.default_rng(8)
        for fam, ens, spec, d in _cases():
            for key in spec.mixers:
                with self.subTest(family=fam, mixer=key):
                    P = ProblemInstance(d, mixer=key, spin_terms=False)
                    eng = ProblemEngine(P, backend="numpy")
                    g = rng.uniform(-8, 8, size=4)
                    b = rng.uniform(-8, 8, size=4)
                    cg, cb = P.canonical_angles(g, b)
                    np.testing.assert_allclose(eng.uncounted_probabilities(g, b),
                                               eng.uncounted_probabilities(cg, cb),
                                               rtol=0, atol=1e-10)
                    self.assertLessEqual(np.abs(cg).sum() + np.abs(cb).sum(),
                                         np.abs(g).sum() + np.abs(b).sum() + 1e-9)

    def test_gamma_period_is_a_real_period(self):
        for fam, ens, spec, d in _cases():
            P = ProblemInstance(d, mixer="X", spin_terms=False)
            if not P.gamma_period:
                continue
            with self.subTest(family=fam, ensemble=ens):
                eng = ProblemEngine(P, backend="numpy")
                g = np.array([0.4, -0.9, 1.3])
                b = np.array([0.3, 0.7, -0.2])
                shifted = g + P.gamma_period
                np.testing.assert_allclose(eng.uncounted_probabilities(g, b),
                                           eng.uncounted_probabilities(shifted, b),
                                           rtol=0, atol=1e-10)

    def test_beta_period_is_a_real_period(self):
        for fam, ens, spec, d in _cases():
            for key in spec.mixers:
                with self.subTest(family=fam, mixer=key):
                    P = ProblemInstance(d, mixer=key, spin_terms=False)
                    eng = ProblemEngine(P, backend="numpy")
                    g = np.array([0.4, -0.9, 1.3])
                    b = np.array([0.3, 0.7, -0.2])
                    np.testing.assert_allclose(
                        eng.uncounted_probabilities(g, b),
                        eng.uncounted_probabilities(g, b + P.beta_period),
                        rtol=0, atol=1e-10)


# ============================================================================
#  End to end
# ============================================================================
class TestStudy(unittest.TestCase):

    def test_tiny_run_and_resume(self):
        from siqaoa_problems.report import write_problem_reports
        from siqaoa_problems.runner import run_problem_study
        from siqaoa_problems.study import ProblemConfig

        # the Optimised track's COBYLA comes from scipy; without it the run is
        # still a complete test of the pipeline, just of one track
        tracks = ("optimised", "sampling") if _have("scipy") else ("sampling",)
        out = tempfile.mkdtemp(prefix="siqaoa-problems-")
        try:
            cfg = ProblemConfig(
                families=("mis",), ensembles=("erdos-renyi",), mixers=("X", "constrained"),
                tracks=tracks,
                nodes=(8,), depths=(3,), n_instances=1, n_samples=4,
                adaptive_budget=8, cal_instances=1, cal_grid=(4, 4), cal_refine=0,
                rules=(("INTERP", {}), ("LogINTERP", {})),
                budget_scale=6, budget_cap=40, opt_restarts=1,
                workers=1, backend="numpy", out=out, verbose=0)
            first = run_problem_study(cfg)
            self.assertEqual(first["failed"], 0, "a task failed in the end-to-end run")
            self.assertGreater(first["ran"], 0)
            res = write_problem_reports(out, verbose=False)
            self.assertGreater(res["rows"], 0)
            for name in ("records.jsonl", "records_flat.csv", "study.json",
                         "instances.jsonl", "calibration.json",
                         "summary_by_family.csv", "summary_mixer.csv"):
                self.assertTrue(os.path.exists(os.path.join(out, name)), name)

            import pandas as pd
            df = pd.read_csv(os.path.join(out, "records_flat.csv"))
            self.assertEqual(int(df["p_feas"].isna().sum()), 0,
                             "some rows arrived without feasibility metrics")
            self.assertTrue(set(df["mixer"]) >= {"X", "independence"})
            # the constrained mixer is feasible by construction
            self.assertTrue(np.allclose(df[df["mixer"] == "independence"]["p_feas"], 1.0))

            again = run_problem_study(cfg)
            self.assertEqual(again["ran"], 0, "a resumed run repeated finished work")
        finally:
            shutil.rmtree(out, ignore_errors=True)

    def test_config_change_is_refused(self):
        from siqaoa_problems.runner import run_problem_study
        from siqaoa_problems.study import ProblemConfig

        out = tempfile.mkdtemp(prefix="siqaoa-problems-")
        try:
            base = dict(families=("mis",), ensembles=("erdos-renyi",), mixers=("X",),
                        tracks=("sampling",),
                        nodes=(8,), depths=(3,), n_instances=1, n_samples=4,
                        adaptive=False, calibrate=False,
                        rules=(("INTERP", {}),), budget_scale=4, budget_cap=20,
                        opt_restarts=1, workers=1, backend="numpy", out=out, verbose=0)
            run_problem_study(ProblemConfig(**base))
            with self.assertRaises(SystemExit):
                run_problem_study(ProblemConfig(**{**base, "seed": 999}))
        finally:
            shutil.rmtree(out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
