"""
calibration.py -- measuring each cell's endpoint scales before the study runs.

The one-shot rules and the prior they are drawn from are written in terms of two
endpoint scales, ``kappa_gamma`` and ``kappa_beta``, relative to the reference
anchors ``gamma_end = pi / sigma_E`` and ``beta_end = pi / 2``.  Those scales are
not universal: they depend on the cost's spectrum and on the mixer.  The MaxCut
study measured them on MaxCut, and the QOBLIB benchmark found LABS sitting
outside the resulting box -- its measured ``kappa_beta`` was 0.10 to 0.14 against
a prior range of [0.20, 1.10], so the prior could not draw a good schedule at
all.  The same failure is waiting for every family here, and for the constrained
mixers it is guaranteed, because their beta generator is not ``sum_q X_q``.

So the scales are measured per cell, on instances the study itself never scores,
by the same two-stage scan the MaxCut study uses (``siqaoa.calibrate``).  The
calibration instances are drawn from index ``-1 - i``, which no study task ever
uses, so nothing is calibrated on the data it is then evaluated on.

``on_edge`` flags a cell whose measured centre landed against the wall of the
scan box.  That is the signal the scan was too narrow to contain the answer, and
the run prints it rather than quietly reporting a number it does not believe.
"""
from __future__ import annotations

import time

import numpy as np

from .paths import ensure_siqaoa
from .problem import build_instance

ensure_siqaoa()

from siqaoa.anchors import anchors_for                              # noqa: E402
from siqaoa.calibrate import (Calibration, CellCalibration,         # noqa: E402
                              _aggregate, scan_endpoints)

__all__ = ["calibrate_cell", "on_edge", "Calibration", "CellCalibration",
           "calibration_indices"]


def calibration_indices(count: int) -> list:
    """Indices no study task uses, so the calibration set is genuinely held out."""
    return [-1 - i for i in range(int(count))]


def on_edge(kappa: float, span, points: int, rel: float = 0.12) -> bool:
    """Did the scan's answer land against the wall of the box it searched?"""
    lo, hi = float(span[0]), float(span[1])
    if not (np.isfinite(kappa) and kappa > 0 and hi > lo > 0):
        return False
    t = (np.log(kappa) - np.log(lo)) / (np.log(hi) - np.log(lo))
    return bool(t < rel or t > 1.0 - rel)


def calibrate_cell(family: str, ensemble: str, mixer: str, n: int, p: int, spec,
                   seed: int, options: dict, penalty_factor: float = 1.0,
                   backend: str = "numba", anchor: str = "auto",
                   max_batch: int = 2048, progress=None) -> CellCalibration:
    """Measure one ``(family, ensemble, mixer, n, p)`` cell on held-out instances."""
    from .engine import ProblemEngine

    t0 = time.perf_counter()
    rows, n_evals, graph_type = [], 0, None
    for i, idx in enumerate(calibration_indices(spec.n_instances)):
        if progress is not None:
            progress.stage(f"p={p}: calibration instance {i + 1}/{spec.n_instances}")
        inst = build_instance(family, ensemble, n, idx, seed, mixer=mixer,
                              penalty_factor=penalty_factor, options=options,
                              spin_terms=False)
        graph_type = inst.graph_type
        eng = ProblemEngine(inst, backend=backend, max_batch=max_batch)
        ref = anchors_for(inst, anchor)
        kg, kb, ar = scan_endpoints(eng, p, ref.gamma_end, ref.beta_end, spec)
        n_evals += int(eng.n_evaluations)
        rows.append(dict(instance=inst.name, sigma_E=inst.sigma_E,
                         kappa_gamma=kg, kappa_beta=kb, ar=ar,
                         gamma_end=kg * ref.gamma_end, beta_end=kb * ref.beta_end,
                         reference=ref.resolved))

    kg_c, kg_r = _aggregate([r["kappa_gamma"] for r in rows], spec)
    kb_c, kb_r = _aggregate([r["kappa_beta"] for r in rows], spec)
    cal = CellCalibration(
        graph_type=graph_type, n=int(n), p=int(p),
        kappa_gamma=kg_c, kappa_beta=kb_c,
        kappa_gamma_range=kg_r, kappa_beta_range=kb_r,
        ar_mean=float(np.mean([r["ar"] for r in rows])) if rows else float("nan"),
        n_instances=len(rows), n_evals=n_evals,
        seconds=time.perf_counter() - t0, per_instance=rows)
    cal.per_instance.append(dict(
        edge_gamma=on_edge(kg_c, spec.gamma_span, spec.grid[0]),
        edge_beta=on_edge(kb_c, spec.beta_span, spec.grid[1]),
        note="edge_* true means the scan box was too narrow to contain the answer"))
    if progress is not None:
        progress.result(f"p={p}: kappa_gamma {kg_c:.3f} in [{kg_r[0]:.3f}, {kg_r[1]:.3f}], "
                        f"kappa_beta {kb_c:.3f} in [{kb_r[0]:.3f}, {kb_r[1]:.3f}], "
                        f"ramp AR {cal.ar_mean:.4f}, {n_evals} circuits")
    return cal
