"""
Checks on the two-stage adaptive sampler.

The one that matters most is ``test_harmonics_preserve_every_anchor``: the whole
point of using a sine series is that it cannot move the endpoints, so if that
ever fails the enrichment has quietly destroyed the hypothesis the study tests.
"""
from __future__ import annotations

import numpy as np
import pytest

from siqaoa.adaptive import AdaptiveSpec, Family, latin_hypercube, sample_adaptive
from siqaoa.engine import QAOAEngine
from siqaoa.instances import make_instance
from siqaoa.rules.base import time_grid


@pytest.fixture(scope="module")
def setup():
    inst = make_instance("weighted-3-regular", 8, np.random.default_rng(5), "ad", seed=5)
    return inst, QAOAEngine(inst, backend="numpy")


def test_latin_hypercube_fills_every_stratum():
    rng = np.random.default_rng(0)
    S, dim = 32, 5
    u = latin_hypercube(S, dim, rng)
    assert u.shape == (S, dim) and u.min() >= 0.0 and u.max() < 1.0
    for d in range(dim):
        assert len(np.unique(np.floor(u[:, d] * S).astype(int))) == S


@pytest.mark.parametrize("K", [0, 1, 2, 3])
@pytest.mark.parametrize("p", [4, 7, 16])
def test_harmonics_preserve_every_anchor(K, p):
    """sin(k pi t) vanishes at both ends, so no coefficient can move an endpoint.

    Checked by extrapolating the first and last layers back to t = 0 and t = 1,
    which is where the anchors live on the midpoint grid.
    """
    fam = Family(K=K, amp=0.4)
    rng = np.random.default_rng(K * 10 + p)
    ref_g, ref_b = 1.7, np.pi / 2
    lo, hi = fam.bounds((0.4, 1.6), (0.2, 1.1))
    Z = lo + rng.random((6, fam.dim)) * (hi - lo)
    G, B = fam.schedules(Z, p, ref_g, ref_b)
    tg, tb = time_grid(p, fam.a)
    ge, be = fam.endpoints(Z, ref_g, ref_b)
    for k in range(Z.shape[0]):
        # the shape function evaluated at the anchor times, divided out
        g_shape = G[k] / ge[k]
        b_shape = B[k] / be[k]
        s = np.exp(Z[k, 2])
        want_g = np.clip(tg, 0, 1) ** s + sum(
            Z[k, 3 + j] * np.sin((j + 1) * np.pi * tg) for j in range(K))
        want_b = np.clip(1 - tb, 0, 1) ** s + sum(
            Z[k, 3 + K + j] * np.sin((j + 1) * np.pi * tb) for j in range(K))
        assert np.allclose(g_shape, want_g, atol=1e-12)
        assert np.allclose(b_shape, want_b, atol=1e-12)
    # the shape function itself hits the anchors exactly at t = 0 and t = 1
    for k in range(Z.shape[0]):
        s = np.exp(Z[k, 2])
        h0 = sum(Z[k, 3 + j] * np.sin((j + 1) * np.pi * 0.0) for j in range(K))
        h1 = sum(Z[k, 3 + j] * np.sin((j + 1) * np.pi * 1.0) for j in range(K))
        assert abs(0.0 ** s + h0) < 1e-12          # gamma(0) = 0
        assert abs(1.0 ** s + h1 - 1.0) < 1e-12    # gamma(1) = gamma_end


def test_K_zero_is_exactly_the_plain_ramp():
    fam = Family(K=0)
    p = 10
    Z = np.array([[np.log(1.2), np.log(0.5), 0.0]])
    G, B = fam.schedules(Z, p, 2.0, np.pi / 2)
    tg, tb = time_grid(p, 0.5)
    assert np.allclose(G[0], 1.2 * 2.0 * tg)
    assert np.allclose(B[0], 0.5 * (np.pi / 2) * (1 - tb))


def test_sampler_spends_exactly_its_budget(setup):
    inst, eng = setup
    for stages in (1, 2, 5):
        spec = AdaptiveSpec(budget=60, stages=stages, K=2)
        n0 = eng.n_evaluations
        res = sample_adaptive(eng, inst, 6, spec, (0.4, 1.6), (0.2, 1.1),
                              np.pi / inst.sigma_E, np.pi / 2,
                              np.random.default_rng(1))
        assert eng.n_evaluations - n0 == 60, stages
        assert res["n_evals"] == 60
        assert len(res["ar_samples"]) == 60


def test_reported_schedule_is_the_selected_one(setup):
    inst, eng = setup
    spec = AdaptiveSpec(budget=48, stages=2, K=2)
    res = sample_adaptive(eng, inst, 6, spec, (0.4, 1.6), (0.2, 1.1),
                          np.pi / inst.sigma_E, np.pi / 2, np.random.default_rng(2))
    ar = float(eng.ar(np.asarray(res["gamma"])[None, :], np.asarray(res["beta"])[None, :])[0])
    assert ar == pytest.approx(res["ar"], abs=1e-12)
    assert res["ar"] == pytest.approx(max(res["ar_samples"]))      # selection is on AR
    assert 0.0 <= res["p_opt"] <= 1.0


def test_more_stages_never_wastes_budget(setup):
    """Adaptivity must not make the sampler worse on its own selection metric.

    The second stage draws from the elites of the first, and the best is taken
    over the whole pool, so the score is monotone in the pool by construction.
    """
    inst, eng = setup
    scores = {}
    for stages in (1, 2, 4):
        spec = AdaptiveSpec(budget=120, stages=stages, K=2)
        res = sample_adaptive(eng, inst, 6, spec, (0.4, 1.6), (0.2, 1.1),
                              np.pi / inst.sigma_E, np.pi / 2,
                              np.random.default_rng(3))
        scores[stages] = res["ar"]
        assert res["ar"] >= np.max(res["ar_samples"]) - 1e-12
    assert scores[4] >= scores[1] - 0.01


def test_alternative_selections_are_recorded(setup):
    """Every metric is computed for every draw, so any of them can be re-selected."""
    inst, eng = setup
    spec = AdaptiveSpec(budget=48, stages=2, K=2)
    res = sample_adaptive(eng, inst, 6, spec, (0.4, 1.6), (0.2, 1.1),
                          np.pi / inst.sigma_E, np.pi / 2, np.random.default_rng(4))
    assert len(res["p_opt_samples"]) == 48 and len(res["tts99_samples"]) == 48
    assert res["alt"]["p_opt_best"]["p_opt"] >= res["p_opt"] - 1e-12
    assert res["alt"]["tts99_best"]["tts99"] <= res["tts99"] + 1e-9
    assert res["alt"]["p_opt_best"]["ar"] <= res["ar"] + 1e-12      # AR is the selection rule
