"""
calibration.py -- the siQAOA calibration phase, leave-one-out within a QOBLIB class.

What run_study.py does, and why it cannot be copied
---------------------------------------------------
The MaxCut study measures each cell's endpoint scales (kappa_gamma, kappa_beta)
on three *held-out* graphs drawn from a stream disjoint from the benchmark, and
hands the measured range to the sampler.  QOBLIB has no generator to draw
held-out instances from: a class is a fixed, small set of files (twelve market
split instances at 20 qubits, two independent-set graphs, one LABS instance
per length).

Leave-one-out
-------------
The held-out instances of a target are therefore the *other* instances of its
class whose qubit count is within ``window`` of its own (``window = 0``: the
same size, the default).  Each source instance's endpoint scan
(``siqaoa.calibrate.scan_endpoints``, unchanged) is run once per depth and
reused by every target it serves, and the target's range is
``siqaoa.calibrate._aggregate`` of its sources -- the same geometric centre, the
same prediction-corrected width, the same floor f_min = 1.8 and cap 2.6.  No
instance's own scan ever enters its own range.

A target with no source (every LABS length at window 0, or a class of one) is
run on the global kappa ranges, exactly as ``--no-calibrate`` would, and its
rows say so (``calibration`` is null).  ``--cal-window 2`` lets LABS N borrow
from N +- 1, 2.

Cost
----
One scan is ``grid[0] * grid[1] + 121 * refine`` circuits (674 by default).  A
target is charged the circuits of the scans it used divided by their number,
i.e. one scan per depth, amortised exactly as run_study amortises its phase
over the instances of a cell.
"""
from __future__ import annotations

import json
import os
import time
import traceback

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa.calibrate import (Calibration, CellCalibration, _aggregate,   # noqa: E402
                              scan_endpoints)

__all__ = ["plan_sources", "scan_task", "load_scans", "target_calibration",
           "scan_key", "class_cells"]


def scan_key(instance_key: str, p: int) -> str:
    return f"calib|{instance_key}|p{int(p)}"


def _on_edge(kappa: float, span, points: int) -> bool:
    """True when the scan's optimum sits within one coarse grid step of its span.

    Then the optimum may lie outside the range searched and the value is a
    bound, not a measurement -- the ``edge_gamma`` flag of calibrate_grid.
    """
    lo, hi = float(span[0]), float(span[1])
    step = (hi / lo) ** (1.0 / max(1, int(points) - 1))
    return bool(kappa <= lo * step or kappa >= hi / step)


def class_cells(scans: dict, spec) -> list:
    """One cell per (class, n, p) over *every* scanned instance -- for reading, not for runs.

    This is where kappa sits for a QOBLIB formulation, the quantity
    calibrate_grid tabulates across problem families.  The ranges a target was
    actually given are its leave-one-out ones (``target_calibration``).
    """
    groups: dict = {}
    for s in scans.values():
        groups.setdefault((s["class_key"], int(s["n"]), int(s["p"])), []).append(s)
    cells = []
    for (cls, n, p), rows in sorted(groups.items()):
        kg_c, kg_r = _aggregate([r["kappa_gamma"] for r in rows], spec)
        kb_c, kb_r = _aggregate([r["kappa_beta"] for r in rows], spec)
        cells.append(dict(
            graph_type=cls, n=n, p=p, kappa_gamma=kg_c, kappa_beta=kb_c,
            kappa_gamma_range=list(kg_r), kappa_beta_range=list(kb_r),
            ar_mean=float(sum(r["ar"] for r in rows) / len(rows)), n_instances=len(rows),
            n_evals=int(sum(r["n_evals"] for r in rows)),
            seconds=float(sum(r["seconds"] for r in rows)),
            edge_gamma=any(r.get("edge_gamma") for r in rows),
            edge_beta=any(r.get("edge_beta") for r in rows),
            per_instance=[dict(instance=r["name"], key=r["instance"],
                               kappa_gamma=r["kappa_gamma"], kappa_beta=r["kappa_beta"],
                               ar=r["ar"]) for r in rows]))
    return cells


def plan_sources(records: list, window: int = 0) -> dict:
    """``{target key: [source keys]}``: same class, |n - n_t| <= window, not itself."""
    out = {}
    for t in records:
        out[t["key"]] = sorted(
            s["key"] for s in records
            if s["key"] != t["key"] and s["class_key"] == t["class_key"]
            and abs(int(s["n"]) - int(t["n"])) <= int(window))
    return out


def scan_task(payload: dict) -> dict:
    """One endpoint scan of one instance at one depth.  Runs in a worker; never raises."""
    from siqaoa.anchors import anchors_for
    from siqaoa.progress import Progress, set_channel
    from siqaoa import runner as _runner

    from .paths import ensure_pylotus5
    from .mapping import InstanceSpec
    from .problem import QoblibEngine, build_problem
    from .study import QoblibConfig

    key = payload["key"]
    t0 = time.perf_counter()
    try:
        if _runner._WORKER_QUEUE is not None:
            set_channel(_runner._WORKER_QUEUE, key)
        prog = Progress(key)
        cfg = QoblibConfig.from_dict(payload["config"])
        ensure_pylotus5(cfg.pylotus5_path or None)
        rec = payload["instance"]
        prob = build_problem(InstanceSpec.from_dict(rec["spec"]), max_qubits=cfg.max_qubits,
                             expect_sha1=rec["meta"]["energy_sha1"], spin_terms=False)
        eng = QoblibEngine(prob, backend=cfg.backend, max_batch=cfg.max_batch)
        ref = anchors_for(prob, cfg.anchor)
        p = int(payload["p"])
        spec = cfg.calibration_spec()
        prog.stage(f"p={p}: endpoint scan of {prob.name}")
        kg, kb, ar = scan_endpoints(eng, p, ref.gamma_end, ref.beta_end, spec)
        res = dict(instance=rec["key"], name=prob.name, class_key=prob.graph_type, n=prob.n,
                   p=p, kappa_gamma=float(kg), kappa_beta=float(kb), ar=float(ar),
                   gamma_end=float(kg) * ref.gamma_end, beta_end=float(kb) * ref.beta_end,
                   edge_gamma=_on_edge(kg, spec.gamma_span, spec.grid[0]),
                   edge_beta=_on_edge(kb, spec.beta_span, spec.grid[1]),
                   n_evals=int(eng.n_evaluations), seconds=time.perf_counter() - t0)
        return dict(key=key, ok=True, scan=res, seconds=res["seconds"],
                    summary=f"kg {kg:.3f}, kb {kb:.3f}, ramp AR {ar:.4f}, {eng.n_evaluations} circuits")
    except Exception as exc:                                    # noqa: BLE001
        return dict(key=key, ok=False, scan=None, seconds=time.perf_counter() - t0,
                    summary=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())


def load_scans(path: str) -> dict:
    """``{scan key: scan}`` from ``calibration_scans.jsonl``."""
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[scan_key(s["instance"], s["p"])] = s
    return out


def target_calibration(target: dict, sources: list, scans: dict, depths, spec,
                       fallback_gamma, fallback_beta):
    """The siqaoa ``Calibration`` a target's sampling task receives, or ``None``.

    Cells are keyed exactly as ``run_sampling`` looks them up:
    ``(target class, target n, p)``.
    """
    cells = []
    for p in depths:
        rows = [scans[scan_key(s, p)] for s in sources if scan_key(s, p) in scans]
        if not rows:
            continue
        kg_c, kg_r = _aggregate([r["kappa_gamma"] for r in rows], spec)
        kb_c, kb_r = _aggregate([r["kappa_beta"] for r in rows], spec)
        cells.append(CellCalibration(
            graph_type=target["class_key"], n=int(target["n"]), p=int(p),
            kappa_gamma=kg_c, kappa_beta=kb_c, kappa_gamma_range=kg_r,
            kappa_beta_range=kb_r,
            ar_mean=float(sum(r["ar"] for r in rows) / len(rows)),
            n_instances=len(rows), n_evals=int(sum(r["n_evals"] for r in rows)),
            seconds=float(sum(r["seconds"] for r in rows)),
            per_instance=[dict(instance=r["name"], key=r["instance"], n=r["n"],
                               kappa_gamma=r["kappa_gamma"], kappa_beta=r["kappa_beta"],
                               ar=r["ar"], n_evals=r["n_evals"]) for r in rows]))
    if not cells:
        return None
    return Calibration(cells, fallback_gamma, fallback_beta)
