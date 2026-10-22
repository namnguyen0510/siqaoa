"""
Rule checks.

The central one is ``test_loginterp_doubling_equals_resampling``: it is what
licenses evaluating LogINTERP at depths that are not a power of two times the
source, and therefore what makes it comparable with every other rule at
p = 4, 10, 16, 22, 28, 34, 40.  The rest check that each expansion reproduces its
own source set when asked for the source depth, that the anchored rules sit on
their anchors, and that the GP posterior does what the model says it does.
"""
from __future__ import annotations

import numpy as np
import pytest

from siqaoa.anchors import anchors_for
from siqaoa.instances import make_instance
from siqaoa.rules import (RULES, build_rules, make_rule, ramp_schedule,
                          variant_label)
from siqaoa.rules.base import (Context, anchored_nodes, interp_step, log_double,
                               resample, time_grid)


@pytest.fixture(scope="module")
def ctx_u3r():
    inst = make_instance("3-regular", 8, np.random.default_rng(7), "u3r_n8_t", seed=7)
    return Context(anchors=anchors_for(inst, "auto"), weighted=inst.weighted,
                   sigma_E=inst.sigma_E, w_mean=inst.w_mean, seed=13)


@pytest.fixture(scope="module")
def ctx_w3r():
    inst = make_instance("weighted-3-regular", 8, np.random.default_rng(11), "w3r_n8_t", seed=11)
    return Context(anchors=anchors_for(inst, "auto"), weighted=inst.weighted,
                   sigma_E=inst.sigma_E, w_mean=inst.w_mean, seed=17)


def _sets(rng, depths=(1, 2, 3)):
    return {p: (rng.uniform(0.1, 1.2, p), rng.uniform(0.1, 0.7, p)) for p in depths}


# ============================================================================
#  the equivalence LogINTERP rests on
# ============================================================================
@pytest.mark.parametrize("p", [1, 2, 3, 5, 7])
def test_loginterp_doubling_equals_resampling(p):
    """Eqs. (18)-(19) are exactly linear resampling on the a = 0 staggered grid."""
    rng = np.random.default_rng(p)
    g, b = rng.normal(size=p), rng.normal(size=p)
    nodes = anchored_nodes(g, b, p, 0.0, 0.0, 0.0,
                           left_gamma=True, right_gamma=False,
                           left_beta=False, right_beta=True)

    gd, bd = log_double(g, b)
    rg, rb = resample(*nodes, 2 * p, 0.0)
    assert np.allclose(gd, rg, atol=1e-12)
    assert np.allclose(bd, rb, atol=1e-12)

    gdd, bdd = log_double(gd, bd)                          # doubling twice
    rg4, rb4 = resample(*nodes, 4 * p, 0.0)                # equals resampling once
    assert np.allclose(gdd, rg4, atol=1e-12)
    assert np.allclose(bdd, rb4, atol=1e-12)


@pytest.mark.parametrize("p", [1, 2, 4, 6])
@pytest.mark.parametrize("a", [0.0, 0.5])
def test_resampling_at_the_source_depth_is_the_identity(p, a):
    rng = np.random.default_rng(100 + p)
    g, b = rng.normal(size=p), rng.normal(size=p)
    nodes = anchored_nodes(g, b, p, a, 0.0, 0.0,
                           left_gamma=True, right_gamma=False,
                           left_beta=False, right_beta=True)
    rg, rb = resample(*nodes, p, a)
    assert np.allclose(rg, g, atol=1e-12)
    assert np.allclose(rb, b, atol=1e-12)


def test_interp_step_matches_equation_b1():
    v = np.array([0.3, 0.7, 1.1])
    out = interp_step(v)
    p = v.size
    pad = np.concatenate([[0.0], v, [0.0]])
    ref = [(i - 1) / p * pad[i - 1] + (p - i + 1) / p * pad[i] for i in range(1, p + 2)]
    assert np.allclose(out, ref)
    assert out.size == p + 1


def test_time_grids():
    tg, tb = time_grid(4, 0.0)
    assert np.allclose(tg, [0.25, 0.5, 0.75, 1.0])         # gamma_p sits at t = 1
    assert np.allclose(tb, [0.0, 0.25, 0.5, 0.75])         # beta_1 sits at t = 0
    tg, tb = time_grid(4, 0.5)
    assert np.allclose(tg, tb)                              # midpoint grid: they coincide
    assert np.allclose(tg, [0.125, 0.375, 0.625, 0.875])


# ============================================================================
#  every rule
# ============================================================================
@pytest.mark.parametrize("name", sorted(RULES))
def test_every_rule_returns_q_finite_angles(name, ctx_w3r):
    rng = np.random.default_rng(21)
    sets = _sets(rng)
    rule = make_rule(name)
    for q in (4, 10, 22, 40):
        g, b = rule.expand(sets, q, ctx_w3r)
        g, b = np.asarray(g), np.asarray(b)
        assert g.shape == (q,) and b.shape == (q,), name
        assert np.all(np.isfinite(g)) and np.all(np.isfinite(b)), name


@pytest.mark.parametrize("name", ["INTERP", "LogINTERP", "A-LogINTERP", "A-LogINTERP-P"])
def test_rules_reproduce_their_source_set(name, ctx_u3r):
    """Asked for the source depth, an interpolation rule must return it unchanged.

    A-LogINTERP is the exception by design at its two pinned layers, so it is
    checked with the endpoint anchors switched off.
    """
    rng = np.random.default_rng(31)
    sets = _sets(rng, depths=(3,))
    cfg = {"anchor_ends": False} if name.startswith("A-") else {}
    if name.startswith("A-"):
        cfg["a"] = 0.0
    g, b = make_rule(name, **cfg).expand(sets, 3, ctx_u3r)
    assert np.allclose(g, sets[3][0], atol=1e-10), name
    assert np.allclose(b, sets[3][1], atol=1e-10), name


@pytest.mark.parametrize("name", ["FOURIER", "LINXFER", "IterInterp"])
def test_linear_rules_fit_their_own_ansatz_exactly(name, ctx_u3r):
    """Data generated by the ansatz must be recovered by the fit."""
    rule = make_rule(name)
    p_src, q = 6, 10
    if name == "FOURIER":
        S, C = rule.basis(p_src, rule.cfg["q_basis"])
        u, v = np.array([0.8, -0.3, 0.1]), np.array([0.5, 0.2, -0.05])
        sets = {p_src: (S @ u, C @ v)}
        Sq, Cq = rule.basis(q, rule.cfg["q_basis"])
        ref = (Sq @ u, Cq @ v)
    else:
        dg, db = rule._design(p_src)
        cg = np.linspace(0.4, -0.2, dg.shape[1])
        cb = np.linspace(-0.3, 0.5, db.shape[1])
        sets = {p_src: (dg @ cg, db @ cb)}
        dgq, dbq = rule._design(q)
        ref = (dgq @ cg, dbq @ cb)
    g, b = rule.expand(sets, q, ctx_u3r)
    assert np.allclose(g, ref[0], atol=1e-8), name
    assert np.allclose(b, ref[1], atol=1e-8), name


def test_build_rules_and_labels():
    labels = [lab for lab, _ in build_rules()]
    assert len(labels) == len(set(labels))
    assert "dQA-CRAB[F]" in labels and "dQA-CRAB[C]" in labels
    assert variant_label("LogINTERP", {}) == "LogINTERP"


# ============================================================================
#  the anchored rules
# ============================================================================
def test_anchored_nodes_replace_a_colliding_node():
    """On the a = 0 grid the new anchors overwrite gamma_p and beta_1."""
    g, b = np.array([0.1, 0.2, 0.9]), np.array([0.7, 0.4, 0.1])
    (tg, vg), (tb, vb) = anchored_nodes(g, b, 3, 0.0, 3.0, 1.5,
                                        left_gamma=True, right_gamma=True,
                                        left_beta=True, right_beta=True)
    assert vg[np.argmin(np.abs(tg - 1.0))] == pytest.approx(3.0)   # gamma_3 replaced
    assert vg[np.argmin(np.abs(tg - 0.0))] == pytest.approx(0.0)
    assert vb[np.argmin(np.abs(tb - 0.0))] == pytest.approx(1.5)   # beta_1 replaced
    assert vb[np.argmin(np.abs(tb - 1.0))] == pytest.approx(0.0)
    assert tg.size == 4 and tb.size == 4                            # no duplicate times


def test_anchored_nodes_add_a_node_on_the_midpoint_grid():
    g, b = np.array([0.1, 0.2, 0.9]), np.array([0.7, 0.4, 0.1])
    (tg, _), (tb, _) = anchored_nodes(g, b, 3, 0.5, 3.0, 1.5,
                                      left_gamma=True, right_gamma=True,
                                      left_beta=True, right_beta=True)
    assert tg.size == 5 and tb.size == 5                            # 3 interior + 2 anchors
    assert np.all(np.diff(tg) > 0) and np.all(np.diff(tb) > 0)


@pytest.mark.parametrize("name", ["A-LogINTERP", "A-LogINTERP-P", "A-LogINTERP-BMA",
                                  "BayesInt", "RAMP"])
def test_anchored_rules_land_on_the_anchors(name, ctx_w3r):
    """The endpoints of the expansion must extrapolate to the anchor values."""
    rng = np.random.default_rng(41)
    sets = _sets(rng)
    q = 24
    g, b = make_rule(name).expand(sets, q, ctx_w3r)
    tg, tb = time_grid(q, 0.5)
    ge, be = ctx_w3r.gamma_end, ctx_w3r.beta_end
    # linear extrapolation of the last two layers to t = 1 (and the first two to t = 0)
    slope_g = (g[-1] - g[-2]) / (tg[-1] - tg[-2])
    end_g = g[-1] + slope_g * (1.0 - tg[-1])
    slope_b = (b[1] - b[0]) / (tb[1] - tb[0])
    start_b = b[0] - slope_b * tb[0]
    assert end_g == pytest.approx(ge, rel=0.12), f"{name}: gamma(1) = {end_g}, want {ge}"
    assert start_b == pytest.approx(be, rel=0.12), f"{name}: beta(0) = {start_b}, want {be}"


def test_ramp_is_the_bare_hypothesis(ctx_u3r):
    q = 10
    g, b = ramp_schedule(q, ctx_u3r.gamma_end, ctx_u3r.beta_end, 0.5)
    tg, tb = time_grid(q, 0.5)
    assert np.allclose(g, ctx_u3r.gamma_end * tg)
    assert np.allclose(b, ctx_u3r.beta_end * (1.0 - tb))
    assert np.all(np.diff(g) > 0) and np.all(np.diff(b) < 0)


def test_anchor_ends_off_recovers_loginterp(ctx_u3r):
    rng = np.random.default_rng(51)
    sets = _sets(rng)
    a_off = make_rule("A-LogINTERP", a=0.0, anchor_ends=False)
    logi = make_rule("LogINTERP")
    for q in (4, 16, 40):
        assert np.allclose(np.r_[a_off.expand(sets, q, ctx_u3r)],
                           np.r_[logi.expand(sets, q, ctx_u3r)], atol=1e-12)


def test_bma_weights_on_a_consistent_ladder_follow_the_depth_prior(ctx_u3r):
    """Every residual is zero, so only pi_p = p^prior_power is left."""
    rule = make_rule("A-LogINTERP-BMA")
    a = rule.cfg["a"]
    ge, be = ctx_u3r.gamma_end, ctx_u3r.beta_end
    sets = {p: ramp_schedule(p, ge, be, a) for p in (1, 2, 3)}
    w = rule.weights(sets, ctx_u3r)
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w[3] == max(w.values())
    assert w[1] == pytest.approx(1 / 6) and w[3] == pytest.approx(3 / 6)


def test_bma_identifies_the_inconsistent_source(ctx_u3r):
    """Corrupt one source of an all-informative ladder; it must lose weight.

    The ladder is (2, 3, 4) rather than (1, 2, 3) because a p = 1 source carries
    no information once both endpoints are anchored -- see the next test.
    """
    rule = make_rule("A-LogINTERP-BMA", prior_power=0.0)   # isolate the residual term
    a = rule.cfg["a"]
    ge, be = ctx_u3r.gamma_end, ctx_u3r.beta_end
    depths = (2, 3, 4)
    sets = {p: ramp_schedule(p, ge, be, a) for p in depths}
    assert all(abs(v - 1 / 3) < 1e-9 for v in rule.weights(sets, ctx_u3r).values())

    for corrupt in depths:
        mean_w = {p: 0.0 for p in depths}
        for seed in range(16):
            rng = np.random.default_rng(600 + seed)
            noisy = dict(sets)
            noisy[corrupt] = (sets[corrupt][0] + rng.normal(0, 0.6 * abs(ge), corrupt),
                              sets[corrupt][1] + rng.normal(0, 0.6 * abs(be), corrupt))
            for p, v in rule.weights(noisy, ctx_u3r).items():
                mean_w[p] += v / 16
        assert min(mean_w, key=mean_w.get) == corrupt, (corrupt, mean_w)


def test_a_p1_source_is_anchor_determined_when_both_ends_are_pinned(ctx_u3r):
    """A structural consequence of anchoring on LogINTERP's own grid.

    At a = 0 the single gamma of a p = 1 set sits at t = 1 and its single beta at
    t = 0, which are exactly the two new anchor times.  Pinning therefore
    overwrites both, and the expansion no longer depends on what was sampled.
    So a p = 1 draw informs the baseline rules, which do not pin the endpoints,
    but contributes nothing to the anchored ones.
    """
    from siqaoa.rules.anchored import _expand_one

    ge, be = ctx_u3r.gamma_end, ctx_u3r.beta_end
    real = {1: (np.array([0.4]), np.array([0.3]))}
    junk = {1: (np.array([99.0]), np.array([-77.0]))}
    for kind in ("linear", "pchip"):
        a = np.r_[_expand_one(real, 1, 12, 0.0, kind, ge, be, True)]
        b = np.r_[_expand_one(junk, 1, 12, 0.0, kind, ge, be, True)]
        assert np.allclose(a, b), kind
    # without the endpoint anchors the sampled values do matter again
    a = np.r_[_expand_one(real, 1, 12, 0.0, "linear", ge, be, False)]
    b = np.r_[_expand_one(junk, 1, 12, 0.0, "linear", ge, be, False)]
    assert not np.allclose(a, b)
    # and on the midpoint grid the p = 1 layer is interior, so it survives
    a = np.r_[_expand_one(real, 1, 12, 0.5, "linear", ge, be, True)]
    b = np.r_[_expand_one(junk, 1, 12, 0.5, "linear", ge, be, True)]
    assert not np.allclose(a, b)


# ============================================================================
#  BayesInt
# ============================================================================
def test_bayesint_posterior_passes_through_the_anchors(ctx_w3r):
    """With a tiny anchor noise the posterior must hit both endpoints."""
    rule = make_rule("BayesInt", anchor_noise=1e-6)
    rng = np.random.default_rng(71)
    sets = _sets(rng)
    gp_g, gp_b, _, _ = rule.posterior(sets, 16, ctx_w3r)
    mu_g0 = gp_g.predict(np.array([0.0]))[0][0]
    mu_g1 = gp_g.predict(np.array([1.0]))[0][0]
    mu_b0 = gp_b.predict(np.array([0.0]))[0][0]
    mu_b1 = gp_b.predict(np.array([1.0]))[0][0]
    # the GP models the residual from the mean function
    assert mu_g0 == pytest.approx(0.0, abs=1e-3)
    assert mu_g1 == pytest.approx(0.0, abs=1e-3)
    assert mu_b0 == pytest.approx(0.0, abs=1e-3)
    assert mu_b1 == pytest.approx(0.0, abs=1e-3)


def test_bayesint_recovers_the_ramp_from_ramp_data(ctx_u3r):
    """Sets that are exactly the ramp must expand back to the ramp."""
    ge, be = ctx_u3r.gamma_end, ctx_u3r.beta_end
    sets = {p: ramp_schedule(p, ge, be, 0.5) for p in (1, 2, 3)}
    g, b = make_rule("BayesInt").expand(sets, 20, ctx_u3r)
    rg, rb = ramp_schedule(20, ge, be, 0.5)
    assert np.allclose(g, rg, atol=0.05 * abs(ge))
    assert np.allclose(b, rb, atol=0.05 * abs(be))


def test_bayesint_ts_is_stochastic_and_centred_on_the_mean(ctx_w3r):
    rng = np.random.default_rng(81)
    sets = _sets(rng)
    mean_g, mean_b = make_rule("BayesInt").expand(sets, 16, ctx_w3r)
    draws = []
    for s in range(24):
        c = Context(anchors=ctx_w3r.anchors, weighted=ctx_w3r.weighted,
                    sigma_E=ctx_w3r.sigma_E, w_mean=ctx_w3r.w_mean, seed=1000 + s)
        draws.append(np.r_[make_rule("BayesInt-TS").expand(sets, 16, c)])
    draws = np.array(draws)
    assert draws.std(axis=0).max() > 1e-6                  # genuinely stochastic
    assert np.allclose(draws.mean(axis=0), np.r_[mean_g, mean_b],
                       atol=0.5 * draws.std(axis=0).max() + 1e-3)


def test_gp_interpolates_a_known_function():
    from siqaoa.gp import fit_gp

    t = np.linspace(0, 1, 9)
    y = np.sin(3 * t)
    gp = fit_gp(t, y, noise=np.full(t.size, 1e-3))
    ts = np.linspace(0, 1, 41)
    mu, var = gp.predict(ts)
    assert np.max(np.abs(mu - np.sin(3 * ts))) < 0.05
    assert np.all(var > 0)
