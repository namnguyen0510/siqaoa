"""
report.py -- the QOBLIB tables.

``siqaoa.report.write_reports`` runs unchanged on a QOBLIB ``records.jsonl``
(a cell there is (graph_type, n, p) and graph_type is the QOBLIB class), so the
Cell / Method / Protocol / Score tables of run_study come out as they always do.
This module adds what only a MIP has:

    records_qoblib.csv          one row per (instance, method, depth), every metric
    summary_qoblib.csv          per (class, n, p, method, protocol): medians of AR,
                                ar_minmax, p_opt, p_feas, p_opt_mip, the objective
                                gap of feasible samples, the three TTS, the cost
    summary_qoblib_best.csv     per (class, n, p, protocol): the winning method on
                                AR and, separately, on p_opt_mip
    summary_sampling_vs_optimised.csv
                                per (instance, p): the best Sampling row against the
                                Optimised row -- AR, p_opt_mip and circuits

Medians over the instances of a cell, as in siqaoa, because one hard instance
should not decide a method; every per-instance number stays in the flat file.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa.report import load_records, write_reports   # noqa: E402

__all__ = ["write_qoblib_reports", "qoblib_frame"]

_COLS = ("task_key", "track", "protocol", "method", "family", "graph_type", "qoblib_family",
         "qoblib_model", "qoblib_subset", "encoding", "n", "p", "instance", "instance_name",
         "instance_key", "status", "ar", "ar_minmax", "p_opt", "p_feas", "p_opt_mip",
         "obj_mean_feasible", "obj_gap_feasible", "mip_opt", "obj_sense", "energy_phys",
         "e_min", "energy_max", "energy_mu", "energy_sigma", "T_p", "tts99", "tts_calls",
         "tts_layers", "shots99_mip", "p_hit_shots", "mode_feasible", "mode_optimal",
         "n_evals", "cum_evals", "sample_evals", "calibration_evals_amortised", "seconds",
         "penalty_exact", "bkv", "feasible_fraction", "n_samples", "best_sample")


def qoblib_frame(rows: list):
    import pandas as pd

    keep = [{k: r.get(k) for k in _COLS} for r in rows if r.get("status") == "ok"]
    df = pd.DataFrame(keep)
    if df.empty:
        return df
    df["cell_label"] = [f"({int(n)},{int(p)})" for n, p in zip(df["n"], df["p"])]
    # the protocol's total circuits: cumulative for the optimiser, n_evals otherwise
    df["circuits"] = np.where(df["protocol"] == "Optimised",
                              df["cum_evals"].astype(float), df["n_evals"].astype(float))
    return df


def _median_finite(x) -> float:
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if f.size == 0 or f.size * 2 <= x.size:
        return math.inf
    return float(np.median(f))


def _summary(df):
    g = df.groupby(["graph_type", "n", "p", "cell_label", "method", "protocol", "family"],
                   dropna=False)
    out = g.agg(
        n_instances=("ar", "size"),
        ar_median=("ar", "median"), ar_mean=("ar", "mean"), ar_min=("ar", "min"),
        ar_minmax_median=("ar_minmax", "median"),
        p_opt_median=("p_opt", "median"),
        p_feas_median=("p_feas", "median"),
        p_opt_mip_median=("p_opt_mip", "median"),
        obj_gap_feasible_median=("obj_gap_feasible", "median"),
        tts99_median=("tts99", _median_finite),
        tts_calls_median=("tts_calls", _median_finite),
        shots99_mip_median=("shots99_mip", _median_finite),
        circuits_median=("circuits", "median"),
        seconds_median=("seconds", "median"),
    ).reset_index()
    return out.sort_values(["graph_type", "n", "p", "protocol", "ar_median"],
                           ascending=[True, True, True, True, False])


def _best(summary):
    import pandas as pd

    rows = []
    for (gt, n, p, cell, proto), grp in summary.groupby(
            ["graph_type", "n", "p", "cell_label", "protocol"], sort=False):
        a = grp.sort_values("ar_median", ascending=False)
        b = grp.sort_values("p_opt_mip_median", ascending=False)
        rows.append(dict(graph_type=gt, n=int(n), p=int(p), cell_label=cell, protocol=proto,
                         best_by_ar=a.iloc[0].method, ar_median=a.iloc[0].ar_median,
                         margin_ar=(float(a.iloc[0].ar_median - a.iloc[1].ar_median)
                                    if len(a) > 1 else None),
                         best_by_p_opt_mip=b.iloc[0].method,
                         p_opt_mip_median=b.iloc[0].p_opt_mip_median,
                         p_feas_of_best_ar=a.iloc[0].p_feas_median,
                         circuits_of_best_ar=a.iloc[0].circuits_median,
                         n_methods=len(grp)))
    return pd.DataFrame(rows).sort_values(["graph_type", "n", "p", "protocol"])


def _versus(df):
    import pandas as pd

    rows = []
    for (key, p), grp in df.groupby(["instance_key", "p"], sort=False):
        s = grp[grp.protocol == "Sampling"]
        o = grp[grp.protocol == "Optimised"]
        if s.empty or o.empty:
            continue
        sb = s.sort_values("ar", ascending=False).iloc[0]
        ob = o.iloc[0]
        rows.append(dict(instance_key=key, graph_type=sb.graph_type, n=int(sb.n), p=int(p),
                         sampling_best=sb.method, sampling_ar=sb.ar,
                         sampling_p_opt_mip=sb.p_opt_mip, sampling_circuits=sb.circuits,
                         optimised_ar=ob.ar, optimised_p_opt_mip=ob.p_opt_mip,
                         optimised_circuits=ob.circuits,
                         delta_ar=float(sb.ar - ob.ar),
                         circuit_ratio=float(ob.circuits / sb.circuits) if sb.circuits else None))
    return pd.DataFrame(rows)


def _text(summary, best, max_rows: int = 60) -> str:
    if summary.empty:
        return "(no records)"
    lines = [f"{'Cell':>10}  {'Protocol':<10} {'best (AR)':<18} {'AR':>7} {'p_feas':>7} "
             f"{'p_opt_mip':>10} {'circuits':>9}"]
    lines.append("-" * len(lines[0]))
    shown = 0
    for gt, grp in best.groupby("graph_type", sort=False):
        lines.append(f"[{gt}]")
        for _, r in grp.iterrows():
            if shown >= max_rows:
                lines.append("  ... more in summary_qoblib_best.csv")
                return "\n".join(lines)
            lines.append(f"{r.cell_label:>10}  {r.protocol:<10} {r.best_by_ar:<18} "
                         f"{r.ar_median:>7.4f} {r.p_feas_of_best_ar:>7.3f} "
                         f"{r.p_opt_mip_median:>10.3g} {r.circuits_of_best_ar:>9.0f}")
            shown += 1
    return "\n".join(lines)


def write_qoblib_reports(out: str, verbose: bool = True) -> dict:
    """siqaoa's tables, then the QOBLIB ones, all under ``out``."""
    rows = load_records(os.path.join(out, "records.jsonl"))
    if not rows:
        print(f"no records in {out}")
        return {}
    write_reports(out, verbose=False)
    df = qoblib_frame(rows)
    if df.empty:
        print("no successful rows")
        return {}
    df.to_csv(os.path.join(out, "records_qoblib.csv"), index=False)
    summary = _summary(df)
    summary.to_csv(os.path.join(out, "summary_qoblib.csv"), index=False)
    best = _best(summary)
    best.to_csv(os.path.join(out, "summary_qoblib_best.csv"), index=False)
    vs = _versus(df)
    if not vs.empty:
        vs.to_csv(os.path.join(out, "summary_sampling_vs_optimised.csv"), index=False)
    if verbose:
        print()
        print(_text(summary, best))
        if not vs.empty:
            print(f"\nSampling best vs Optimised, over {len(vs)} (instance, p): "
                  f"median dAR {vs.delta_ar.median():+.4f}, median circuit ratio "
                  f"{vs.circuit_ratio.median():.1f}x")
        print(f"\nwritten in {out}: records_qoblib.csv, summary_qoblib.csv, "
              "summary_qoblib_best.csv, summary_sampling_vs_optimised.csv, and siqaoa's "
              "summary_table.csv / summary_by_cell.csv / summary_best.csv / "
              "summary_vs_loginterp.csv")
    return dict(rows=len(df), cells=int(summary[["graph_type", "n", "p"]].drop_duplicates().shape[0]),
                methods=int(summary["method"].nunique()))
