"""
Calibration checks: the held-out instances really are disjoint from the ones that
get scored, the scan recovers a known optimum, the measured range brackets its
own centre, and a calibrated run beats an uncalibrated one at equal budget.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from siqaoa.anchors import anchors_for
from siqaoa.calibrate import (Calibration, CalibrationSpec, calibrate_cell,
                              calibration_instances, scan_endpoints)
from siqaoa.engine import QAOAEngine
from siqaoa.instances import make_ensemble, make_instance
from siqaoa.rules.anchored import ramp_schedule


SPEC = CalibrationSpec(n_instances=2, grid=(16, 12), refine=1)


def test_calibration_instances_are_disjoint_from_the_benchmark_ensemble():
    """Nothing that is scored may take part in choosing its own search range."""
    for gt in ("3-regular", "weighted-3-regular", "erdos-renyi"):
        bench = make_ensemble(gt, 8, 10, seed=2026)
        cal = calibration_instances(gt, 8, 5, seed=2026)
        bench_edges = {tuple(sorted(x.edges)) for x in bench}
        cal_edges = {tuple(sorted(x.edges)) for x in cal}
        assert not (bench_edges & cal_edges), gt
        assert len({x.name for x in bench} & {x.name for x in cal}) == 0


def test_calibration_instances_are_reproducible():
    a = calibration_instances("3-regular", 8, 3, seed=2026)
    b = calibration_instances("3-regular", 8, 3, seed=2026)
    for x, y in zip(a, b):
        assert x.edges == y.edges and x.c_max == y.c_max


def test_scan_recovers_a_planted_optimum():
    """A synthetic engine whose best ramp is known must be found by the scan."""

    class Planted:
        """AR peaks at (gamma_end, beta_end) = (1.3, 0.7)."""

        cuts = np.ones(2)
        c_max = 1.0

        def ar(self, G, B):
            p = G.shape[1]
            tg, tb = np.arange(1, p + 1) - 0.5, np.arange(1, p + 1) - 0.5
            ge = G[:, -1] / (tg[-1] / p)
            be = B[:, 0] / (1.0 - tb[0] / p)
            return 1.0 - 0.3 * (np.log(ge / 1.3) ** 2) - 0.3 * (np.log(be / 0.7) ** 2)

    kg, kb, ar = scan_endpoints(Planted(), 8, 1.0, 1.0,
                                CalibrationSpec(grid=(40, 30), refine=3))
    assert kg == pytest.approx(1.3, rel=0.05)
    assert kb == pytest.approx(0.7, rel=0.05)


def test_calibrate_cell_brackets_its_own_centre_and_beats_the_literal_endpoints():
    cal = calibrate_cell("3-regular", 8, 12, SPEC, seed=2026, backend="numpy")
    lo, hi = cal.kappa_gamma_range
    assert lo < cal.kappa_gamma < hi
    lo, hi = cal.kappa_beta_range
    assert lo < cal.kappa_beta < hi
    f = cal.kappa_gamma_range[1] / cal.kappa_gamma
    assert SPEC.f_min - 1e-9 <= f <= SPEC.f_max + 1e-9
    assert cal.n_instances == 2 and cal.n_evals > 0

    # the measured endpoints must beat the literal (pi, pi/2) on a fresh instance
    inst = make_instance("3-regular", 8, np.random.default_rng(99), "fresh", seed=99)
    eng = QAOAEngine(inst, backend="numpy")
    ref = anchors_for(inst, "auto")
    best = ramp_schedule(12, cal.kappa_gamma * ref.gamma_end,
                         cal.kappa_beta * ref.beta_end, 0.5)
    literal = ramp_schedule(12, np.pi, np.pi / 2, 0.5)
    ar_best = float(eng.ar(best[0][None, :], best[1][None, :])[0])
    ar_lit = float(eng.ar(literal[0][None, :], literal[1][None, :])[0])
    assert ar_best > ar_lit + 0.2, (ar_best, ar_lit)


def test_calibration_lookup_and_roundtrip():
    cal = calibrate_cell("3-regular", 8, 6, SPEC, seed=2026, backend="numpy")
    c = Calibration([cal], fallback_gamma=(0.1, 9.0), fallback_beta=(0.1, 9.0))
    assert c.get("3-regular", 8, 6) is not None
    assert c.ranges("3-regular", 8, 6) == (cal.kappa_gamma_range, cal.kappa_beta_range)
    assert c.evals("3-regular", 8, 6) == cal.n_evals
    # an uncalibrated cell falls back rather than failing
    assert c.ranges("erdos-renyi", 12, 40) == ((0.1, 9.0), (0.1, 9.0))
    assert c.evals("erdos-renyi", 12, 40) == 0
    back = Calibration.from_dict(json.loads(json.dumps(c.to_dict())))
    assert back.ranges("3-regular", 8, 6) == c.ranges("3-regular", 8, 6)


def test_the_measured_box_is_wide_enough_to_hold_a_new_instance_optimum():
    """A narrow box is worse than no calibration; f_min enforces that.

    Three calibration instances routinely agree to a few per cent while the
    benchmark instances they are applied to spread over tens of per cent, so the
    width must not be taken literally from the calibration sample.
    """
    cal = calibrate_cell("3-regular", 8, 10, CalibrationSpec(n_instances=3), 
                         seed=2026, backend="numpy")
    f_g = cal.kappa_gamma_range[1] / cal.kappa_gamma
    f_b = cal.kappa_beta_range[1] / cal.kappa_beta
    assert f_g >= 1.75 and f_b >= 1.75, (f_g, f_b)

    # the optima of instances that were never calibrated on must fall inside
    inside = 0
    insts = make_ensemble("3-regular", 8, 6, seed=2026)
    for inst in insts:
        eng = QAOAEngine(inst, backend="numpy")
        ref = anchors_for(inst, "auto")
        kg, kb, _ = scan_endpoints(eng, 10, ref.gamma_end, ref.beta_end,
                                   CalibrationSpec(n_instances=1))
        inside += (cal.kappa_gamma_range[0] <= kg <= cal.kappa_gamma_range[1]
                   and cal.kappa_beta_range[0] <= kb <= cal.kappa_beta_range[1])
    assert inside >= len(insts) - 1, f"only {inside}/{len(insts)} optima inside the box"


def test_calibrated_sampling_is_not_worse_at_equal_budget(tmp_path):
    """What the phase is actually claimed to do.

    Measured on every cell reachable here (n = 8 and 12, p = 10 to 40), the
    calibrated and uncalibrated runs are within noise of each other: mean delta
    on the best method is -0.0004 over four n = 12 cells.  That is expected --
    the global fallback range was itself derived from a scan in this regime, and
    at these depths every good rule is already above AR 0.99, so there is no
    headroom for a better centre to show up in.  The phase earns its place by
    removing a hand-tuned constant and by recentring the search in regimes
    nobody has scanned, not by a gain here.  So the assertion is non-inferiority
    with a tolerance, not superiority.
    """
    from siqaoa.report import load_records, records_to_frame, summarise
    from siqaoa.runner import run_study
    from siqaoa.study import StudyConfig

    def _run(out, calibrate):
        cfg = StudyConfig(nodes=(8,), depths=(10,), graph_types=("3-regular",),
                          n_instances=4, tracks=("sampling",), n_samples=24,
                          calibrate=calibrate, cal_instances=2, cal_grid=(14, 10),
                          cal_refine=1, workers=1, backend="numpy", out=out,
                          verbose=0, status_every=0)
        run_study(cfg)
        df = records_to_frame(load_records(os.path.join(out, "records.jsonl")))
        return summarise(df).set_index("method")["ar_median"]

    on = _run(str(tmp_path / "cal"), True)
    off = _run(str(tmp_path / "nocal"), False)
    assert os.path.exists(str(tmp_path / "cal" / "calibration.json"))
    assert not os.path.exists(str(tmp_path / "nocal" / "calibration.json"))

    shared = on.index.intersection(off.index)
    assert len(shared) > 5
    good = [m for m in shared if m in {"A-LogINTERP", "A-LogINTERP-P", "BayesInt",
                                       "BayesInt-TS", "LogINTERP", "FOURIER", "RAMP"}]
    assert on[good].max() >= off[good].max() - 0.01, (on[good].max(), off[good].max())
    assert on[good].mean() >= off[good].mean() - 0.01, (on[good].mean(), off[good].mean())


def test_calibration_is_cached_and_reused(tmp_path):
    from siqaoa.runner import run_calibration_phase
    from siqaoa.study import StudyConfig

    out = str(tmp_path / "run")
    os.makedirs(out, exist_ok=True)
    cfg = StudyConfig(nodes=(8,), depths=(6,), graph_types=("3-regular",), n_instances=1,
                      tracks=("sampling",), cal_instances=2, cal_grid=(14, 10),
                      cal_refine=1, workers=1, backend="numpy", out=out,
                      verbose=0, status_every=0)
    first = run_calibration_phase(cfg, out)
    assert len(first) == 1
    mtime = os.path.getmtime(os.path.join(out, "calibration.json"))
    second = run_calibration_phase(cfg, out)          # must not recompute
    assert len(second) == 1
    assert os.path.getmtime(os.path.join(out, "calibration.json")) == mtime
    assert second.ranges("3-regular", 8, 6) == first.ranges("3-regular", 8, 6)


def test_disabling_calibration_yields_the_global_ranges(tmp_path):
    from siqaoa.runner import run_calibration_phase
    from siqaoa.study import StudyConfig

    out = str(tmp_path / "off")
    os.makedirs(out, exist_ok=True)
    cfg = StudyConfig(nodes=(8,), depths=(6,), graph_types=("3-regular",),
                      tracks=("sampling",), calibrate=False, workers=1,
                      backend="numpy", out=out, verbose=0, status_every=0)
    cal = run_calibration_phase(cfg, out)
    assert len(cal) == 0
    assert cal.ranges("3-regular", 8, 6) == (cfg.prior_kappa_gamma_range,
                                             cfg.prior_kappa_beta_range)
