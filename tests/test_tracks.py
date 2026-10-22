"""
Track and reporting checks: the Optimised track improves what it starts from,
the Sampling track spends exactly S circuits per rule and depth, the priors are
reproducible, and the report builds the requested table.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from siqaoa.anchors import anchors_for
from siqaoa.engine import QAOAEngine
from siqaoa.instances import make_instance
from siqaoa.optimise import optimise_depth, optimise_ladder
from siqaoa.priors import PriorSpec, draw_sets
from siqaoa.rules import build_rules
from siqaoa.rules.base import Context
from siqaoa.sampling import run_sampling, sample_sets


@pytest.fixture(scope="module")
def setup():
    inst = make_instance("3-regular", 8, np.random.default_rng(3), "u3r_n8_track", seed=3)
    eng = QAOAEngine(inst, backend="numpy")
    ctx = Context(anchors=anchors_for(inst, "auto"), weighted=inst.weighted,
                  sigma_E=inst.sigma_E, w_mean=inst.w_mean, seed=5)
    return inst, eng, ctx


# ============================================================================
#  Optimised track
# ============================================================================
def test_optimise_depth_improves_and_respects_the_budget(setup):
    _, eng, _ = setup
    x0 = np.array([0.2, 0.2, 0.3, 0.3])
    e0 = float(eng.energy(x0[None, :2], x0[None, 2:])[0])
    r = optimise_depth(eng, 2, x0, budget=150, optimizer="COBYLA")
    assert r["energy"] >= e0 - 1e-9
    assert r["n_evals"] <= 150
    assert r["gamma"].size == 2 and r["beta"].size == 2
    assert len(r["trace"]) >= 1
    assert all({"n_eval", "energy", "gamma", "beta"} <= set(t) for t in r["trace"])


def test_optimise_ladder_reports_every_requested_depth(setup):
    _, eng, ctx = setup
    rows = optimise_ladder(eng, depths=(2, 4), rng=np.random.default_rng(0), restarts=1,
                           ctx=ctx, budget_scale=40, budget_cap=200)
    assert [r["p"] for r in rows] == [2, 4]
    for r in rows:
        assert r["gamma"].size == r["p"] and r["beta"].size == r["p"]
        assert 0.0 < r["ar"] <= 1.0
        assert r["cum_evals"] >= r["n_evals"] > 0
    assert rows[1]["cum_evals"] > rows[0]["cum_evals"]


def test_deeper_is_not_worse_on_the_ladder(setup):
    """The INTERP warm start makes the ladder monotone up to optimiser noise."""
    _, eng, ctx = setup
    rows = optimise_ladder(eng, depths=(1, 2, 3, 4), rng=np.random.default_rng(1),
                           restarts=2, ctx=ctx, budget_scale=200, budget_cap=2000)
    ars = [r["ar"] for r in rows]
    assert all(b >= a - 0.02 for a, b in zip(ars, ars[1:])), ars
    assert ars[-1] > ars[0]


# ============================================================================
#  priors
# ============================================================================
@pytest.mark.parametrize("name", ["anchored-ramp", "bs01", "uniform-box"])
def test_priors_are_reproducible_and_well_shaped(name, setup):
    _, _, ctx = setup
    spec = PriorSpec(name=name)
    u = np.array([0.3, 0.6, 0.4])
    a, an_a, _ = draw_sets(spec, ctx, np.random.default_rng([1, 2]), u=u)
    b, an_b, _ = draw_sets(spec, ctx, np.random.default_rng([1, 2]), u=u)
    for p in spec.depths:
        assert a[p][0].size == p and a[p][1].size == p
        assert np.allclose(a[p][0], b[p][0]) and np.allclose(a[p][1], b[p][1])
    assert an_a.gamma_end == an_b.gamma_end and an_a.beta_end == an_b.beta_end


def test_anchored_ramp_is_monotone_and_hits_its_drawn_endpoints(setup):
    _, _, ctx = setup
    spec = PriorSpec(name="anchored-ramp", s_jitter=0.0, s_shape=0.0)
    sets, anchors, _ = draw_sets(spec, ctx, np.random.default_rng(0),
                                 u=np.array([0.5, 0.5, 0.5]))
    g, b = sets[3]
    assert np.all(np.diff(g) > 0) and np.all(np.diff(b) < 0)
    # on the a = 0 grid gamma_p sits at t = 1 and beta_1 at t = 0, so with no
    # jitter the sampled set lands exactly on the endpoints that draw chose
    assert g[-1] == pytest.approx(anchors.gamma_end)
    assert b[0] == pytest.approx(anchors.beta_end)


def test_endpoint_scales_are_searched_and_stratified(setup):
    """The S draws must cover the two scale ranges, not cluster at one point."""
    from siqaoa.priors import draw_design

    _, _, ctx = setup
    spec = PriorSpec()
    S = 48
    rng = np.random.default_rng(4)
    design = draw_design(spec, S, rng)
    ends = []
    for s in range(S):
        _, an, _ = draw_sets(spec, ctx, np.random.default_rng([4, s]), u=design[s])
        ends.append((an.gamma_end / ctx.anchors.gamma_end, an.beta_end / ctx.anchors.beta_end))
    kg, kb = np.array(ends).T
    assert kg.min() < 0.5 and kg.max() > 1.2          # spans the gamma range
    assert kb.min() < 0.3 and kb.max() > 0.9          # spans the beta range
    # a Latin hypercube puts one point in each of the S strata of each axis
    assert len(np.unique(np.floor(design[:, 0] * S).astype(int))) == S
    assert len(np.unique(np.floor(design[:, 1] * S).astype(int))) == S


def test_uniform_box_has_no_ramp_structure(setup):
    _, _, ctx = setup
    spec = PriorSpec(name="uniform-box")
    slopes = []
    for s in range(40):
        sets, _, _ = draw_sets(spec, ctx, np.random.default_rng([9, s]))
        slopes.append(np.polyfit(np.arange(3), sets[3][0], 1)[0])
    assert abs(np.mean(slopes)) < 0.5 * np.std(slopes) + 0.1     # no systematic rise


def test_sample_sets_are_distinct_across_draws(setup):
    _, _, ctx = setup
    sets, anchors, cost = sample_sets(PriorSpec(), ctx, 6, base_seed=[7])
    assert cost == 0 and len(sets) == 6 and len(anchors) == 6
    firsts = np.array([s[3][0] for s in sets])
    assert firsts.std(axis=0).max() > 1e-9
    assert len({a.gamma_end for a in anchors}) == 6


# ============================================================================
#  Sampling track
# ============================================================================
def test_sampling_costs_exactly_s_circuits_per_rule(setup):
    inst, eng, ctx = setup
    rules = build_rules([("LogINTERP", {}), ("BayesInt", {}), ("RAMP", {})])
    S = 4
    n0 = eng.n_evaluations
    rows, base_sets = run_sampling(eng, inst, depths=(6, 10), rules=rules,
                                   prior=PriorSpec(), ctx=ctx, n_samples=S,
                                   base_seed=[1])
    assert eng.n_evaluations - n0 == S * len(rules) * 2      # 2 depths, one batch each
    assert set(base_sets) == {6, 10}
    assert all(len(v) == S for v in base_sets.values())
    assert all("anchors" in d and "sets" in d for v in base_sets.values() for d in v)
    assert len(rows) == len(rules) * 2
    for r in rows:
        assert r["status"] == "ok"
        assert r["n_samples"] == S and r["n_evals"] == S
        assert len(r["ar_samples"]) == S
        assert r["ar"] == pytest.approx(max(r["ar_samples"]))          # best of S
        assert r["ar"] >= r["ar_mean"] - 1e-12
        assert len(r["gamma"]) == r["p"] and len(r["beta"]) == r["p"]


def test_sampling_best_schedule_is_the_reported_one(setup):
    inst, eng, ctx = setup
    rules = build_rules([("A-LogINTERP", {})])
    rows, _ = run_sampling(eng, inst, depths=(8,), rules=rules, prior=PriorSpec(),
                           ctx=ctx, n_samples=5, base_seed=[2])
    r = rows[0]
    ar = float(eng.ar(np.array(r["gamma"])[None, :], np.array(r["beta"])[None, :])[0])
    assert ar == pytest.approx(r["ar"], abs=1e-10)


def test_a_broken_rule_is_recorded_not_fatal(setup):
    inst, eng, ctx = setup
    from siqaoa.rules.base import Rule

    class Broken(Rule):
        name = "broken"

        def expand(self, sets, q, ctx=None):
            raise RuntimeError("deliberate")

    rows, _ = run_sampling(eng, inst, depths=(4,), rules=[("broken", Broken()),
                                                         ("RAMP", build_rules([("RAMP", {})])[0][1])],
                           prior=PriorSpec(), ctx=ctx, n_samples=3, base_seed=[3])
    by = {r["method"]: r for r in rows}
    assert by["broken"]["status"] == "failed" and by["broken"]["errors"]
    assert by["RAMP"]["status"] == "ok"


# ============================================================================
#  end to end
# ============================================================================
def test_end_to_end_study_and_report(tmp_path):
    from siqaoa.report import load_records, records_to_frame, summarise, write_reports
    from siqaoa.runner import run_study
    from siqaoa.study import StudyConfig

    out = str(tmp_path / "run")
    cfg = StudyConfig(nodes=(6,), depths=(4,), graph_types=("3-regular",), n_instances=1,
                      n_samples=3, workers=1, backend="numpy", budget_scale=30,
                      budget_cap=200, opt_restarts=0, out=out, verbose=0, status_every=0)
    counts = run_study(cfg)
    assert counts["failed"] == 0 and counts["ran"] == 2       # one task per track

    for f in ("study.json", "records.jsonl", "base_sets.jsonl"):
        assert os.path.exists(os.path.join(out, f)), f
    meta = json.load(open(os.path.join(out, "study.json"), encoding="utf-8"))
    assert meta["design"]["n_cells"] == 1
    assert "ensembles" in meta and "convention" in meta

    rows = load_records(os.path.join(out, "records.jsonl"))
    assert rows and all("gamma" in r and "beta" in r for r in rows if r["status"] == "ok")
    assert {r["protocol"] for r in rows} == {"Optimised", "Sampling"}

    df = records_to_frame(rows)
    summary = summarise(df)
    assert set(summary.columns) >= {"cell_label", "method", "protocol", "ar_median",
                                    "tts99_median", "tts_calls_median"}
    assert (summary.cell_label == "(6,4)").all()

    write_reports(out, verbose=False)
    for f in ("summary_table.csv", "summary_by_cell.csv", "summary_best.csv"):
        assert os.path.exists(os.path.join(out, f)), f

    # the winner of each (cell, protocol) is named, and it really is the winner
    from siqaoa.report import best_by_cell
    best = best_by_cell(summary)
    assert set(best.protocol) == {"Optimised", "Sampling"}
    for _, r in best.iterrows():
        block = summary[(summary.cell_label == r.cell_label)
                        & (summary.protocol == r.protocol)]
        assert r.ar_median == block.ar_median.max()
        assert r.best_method == block.sort_values("ar_median", ascending=False).iloc[0].method
        if r.n_methods > 1:
            assert r.margin >= 0

    # resuming does nothing
    again = run_study(cfg)
    assert again["ran"] == 0
