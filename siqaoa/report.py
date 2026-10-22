"""
report.py -- the results table.

The layout asked for is one row per (cell, method, protocol) carrying two
scores, where a cell is (n, p):

    Cell        (n, p)                      e.g. (8, 12)
    Method      LogINTERP, BayesInt, COBYLA, ...
    Protocol    Optimised | Sampling
    Score       approximation ratio | time to solution

``summary_table.csv`` is exactly that, one line per row, aggregated over the
instances of the cell.  ``summary_by_cell.csv`` is the same numbers pivoted with
the cells across the top, which is the form to read.

Aggregation.  The median over the instances of a cell is the headline, because
the approximation-ratio distribution over instances is skewed and one hard
instance should not decide a method.  The mean, the standard error and the range
are carried alongside, and nothing is hidden: every per-instance number stays in
``records.jsonl``.

Three time-to-solution columns are reported and they answer different questions.

    tts99       Zhou et al. Eq. (12): the total rotation angle of the returned
                schedule times the repetitions needed for 99% success.  It
                prices the circuit, not the search, so it is the right column
                for comparing two schedules.
    tts_calls   the circuits the protocol spent to produce that schedule times
                the same repetition factor.  It prices the search as well, so it
                is the right column for comparing a sampler with an optimiser.
    tts_layers  Apte et al. Eq. (2): p / p_opt.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

__all__ = ["load_records", "records_to_frame", "summarise", "write_reports",
           "headline_text", "best_by_cell", "best_text"]

_INF = {"inf": math.inf, "-inf": -math.inf, "Infinity": math.inf, "-Infinity": -math.inf}


def _unpack(v):
    if isinstance(v, str) and v in _INF:
        return _INF[v]
    return v


def load_records(path: str) -> list[dict]:
    """Read ``records.jsonl``, restoring the infinities the writer stringified."""
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows.append({k: _unpack(v) for k, v in d.items()})
    return rows


#: columns kept in the tidy frame; the bulky ones (angles, traces, per-sample
#: arrays) stay in records.jsonl
_KEEP = ("task_key", "track", "protocol", "method", "family", "graph_type", "n", "p",
         "instance", "instance_name", "status", "ar", "energy", "cost", "p_opt",
         "T_p", "tts99", "tts_layers", "tts_calls", "repetitions_99",
         "n_evals", "cum_evals", "setup_evals", "seconds", "c_max", "e_min",
         "ar_mean", "ar_std", "ar_median", "ar_min", "n_samples", "best_sample")


def records_to_frame(rows: list[dict]):
    import pandas as pd

    keep = [{k: r.get(k) for k in _KEEP} for r in rows if r.get("status") == "ok"]
    df = pd.DataFrame(keep)
    if df.empty:
        return df
    df["cell"] = list(zip(df["n"].astype(int), df["p"].astype(int)))
    df["cell_label"] = [f"({n},{p})" for n, p in df["cell"]]
    df["gap"] = 1.0 - df["ar"]
    return df


def _sem(x) -> float:
    x = np.asarray(x, float)
    return float(x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else 0.0


def _median_finite(x) -> float:
    x = np.asarray(x, float)
    f = x[np.isfinite(x)]
    if f.size == 0:
        return math.inf
    m = float(np.median(f))
    return m if f.size * 2 > x.size else math.inf      # more than half infinite: unreachable


def summarise(df):
    """Aggregate over the instances of each (graph type, cell, method, protocol)."""
    import pandas as pd

    if df.empty:
        return pd.DataFrame()
    g = df.groupby(["graph_type", "n", "p", "cell_label", "method", "protocol", "family"],
                   dropna=False)
    out = g.agg(
        n_instances=("ar", "size"),
        ar_median=("ar", "median"),
        ar_mean=("ar", "mean"),
        ar_sem=("ar", _sem),
        ar_min=("ar", "min"),
        ar_max=("ar", "max"),
        p_opt_median=("p_opt", "median"),
        tts99_median=("tts99", _median_finite),
        tts_calls_median=("tts_calls", _median_finite),
        tts_layers_median=("tts_layers", _median_finite),
        evals_median=("n_evals", "median"),
        seconds_median=("seconds", "median"),
    ).reset_index()
    out = out.sort_values(["graph_type", "n", "p", "protocol", "ar_median"],
                          ascending=[True, True, True, True, False])
    return out


def pivot_by_cell(summary, value: str = "ar_median"):
    import pandas as pd

    if summary.empty:
        return pd.DataFrame()
    return summary.pivot_table(index=["graph_type", "method", "protocol"],
                               columns="cell_label", values=value, sort=False)


def anchored_gap(summary):
    """Per cell: how much of LogINTERP's gap to 1 each anchored rule closes.

    ``closed = (AR(method) - AR(LogINTERP)) / (1 - AR(LogINTERP))``.  Positive
    means better than LogINTERP.  This is the number the study exists to
    produce, so it gets its own file.
    """
    import pandas as pd

    if summary.empty:
        return pd.DataFrame()
    s = summary[summary.protocol == "Sampling"]
    base = s[s.method == "LogINTERP"].set_index(["graph_type", "n", "p"])["ar_median"]
    if base.empty:
        return pd.DataFrame()
    rows = []
    for _, r in s.iterrows():
        key = (r.graph_type, r.n, r.p)
        if key not in base.index:
            continue
        b = float(base.loc[key])
        denom = 1.0 - b
        rows.append(dict(graph_type=r.graph_type, n=int(r.n), p=int(r.p),
                         cell_label=r.cell_label, method=r.method,
                         ar_median=r.ar_median, loginterp_ar=b,
                         delta_ar=r.ar_median - b,
                         fraction_closed=(r.ar_median - b) / denom if denom > 1e-12 else float("nan")))
    return pd.DataFrame(rows)


def best_by_cell(summary):
    """The winning method of each (cell, protocol), and by how much.

    The study's deliverable is the best sampling-based schedule, so the winner
    is named rather than left to be read out of a 16-row block.  ``margin`` is
    the gap to the runner-up within the same protocol, which says whether the
    win is decisive or a tie.
    """
    import pandas as pd

    if summary.empty:
        return pd.DataFrame()
    rows = []
    for (gt, n, p, cell, proto), grp in summary.groupby(
            ["graph_type", "n", "p", "cell_label", "protocol"], sort=False):
        g = grp.sort_values("ar_median", ascending=False)
        top = g.iloc[0]
        runner = g.iloc[1] if len(g) > 1 else None
        rows.append(dict(
            graph_type=gt, n=int(n), p=int(p), cell_label=cell, protocol=proto,
            best_method=top.method, ar_median=top.ar_median,
            tts99_median=top.tts99_median, tts_calls_median=top.tts_calls_median,
            evals_median=top.evals_median,
            runner_up=None if runner is None else runner.method,
            margin=None if runner is None else float(top.ar_median - runner.ar_median),
            n_methods=len(g)))
    out = pd.DataFrame(rows)
    return out.sort_values(["graph_type", "n", "p", "protocol"])


def best_text(best) -> str:
    """The winner of every cell, as text."""
    if best.empty:
        return "(no records)"
    lines = [f"{'Cell':>10}  {'Protocol':<10} {'Best method':<18} {'AR':>8} {'margin':>8} "
             f"{'TTS_calls':>12}"]
    lines.append("-" * len(lines[0]))
    for gt, grp in best.groupby("graph_type", sort=False):
        lines.append(f"[{gt}]")
        for _, r in grp.iterrows():
            margin = "--" if r.margin is None or not np.isfinite(r.margin) else f"{r.margin:+.4f}"
            ttc = ("inf" if not np.isfinite(r.tts_calls_median)
                   else f"{r.tts_calls_median:.3g}")
            lines.append(f"{r.cell_label:>10}  {r.protocol:<10} {r.best_method:<18} "
                         f"{r.ar_median:>8.4f} {margin:>8} {ttc:>12}")
    return "\n".join(lines)


def headline_text(summary, max_rows: int = 40) -> str:
    """The Cell / Method / Protocol / Score table, as text."""
    if summary.empty:
        return "(no records)"
    lines = [f"{'Cell':>10}  {'Method':<18} {'Protocol':<10} {'AR':>8} {'TTS99':>11} {'TTS_calls':>12}"]
    lines.append("-" * len(lines[0]))
    shown = 0
    for (gt,), grp in summary.groupby(["graph_type"], sort=False):
        lines.append(f"[{gt}]")
        for _, r in grp.iterrows():
            if shown >= max_rows:
                lines.append(f"  ... {len(grp) - shown} more rows in summary_table.csv")
                break
            tts = "inf" if not np.isfinite(r.tts99_median) else f"{r.tts99_median:.2f}"
            ttc = "inf" if not np.isfinite(r.tts_calls_median) else f"{r.tts_calls_median:.3g}"
            lines.append(f"{r.cell_label:>10}  {r.method:<18} {r.protocol:<10} "
                         f"{r.ar_median:>8.4f} {tts:>11} {ttc:>12}")
            shown += 1
        shown = 0
    return "\n".join(lines)


def write_reports(out: str, verbose: bool = True) -> dict:
    """Read ``out/records.jsonl`` and write every summary file."""
    rows = load_records(os.path.join(out, "records.jsonl"))
    if not rows:
        print(f"no records in {out}")
        return {}
    df = records_to_frame(rows)
    summary = summarise(df)

    summary.to_csv(os.path.join(out, "summary_table.csv"), index=False)
    pivot_by_cell(summary, "ar_median").to_csv(os.path.join(out, "summary_by_cell.csv"))
    pivot_by_cell(summary, "tts99_median").to_csv(os.path.join(out, "summary_tts_by_cell.csv"))
    best = best_by_cell(summary)
    if not best.empty:
        best.to_csv(os.path.join(out, "summary_best.csv"), index=False)
    gap = anchored_gap(summary)
    if not gap.empty:
        gap.to_csv(os.path.join(out, "summary_vs_loginterp.csv"), index=False)
    df.to_csv(os.path.join(out, "records_flat.csv"), index=False)

    if verbose:
        print()
        print(best_text(best))
        print()
        print(headline_text(summary))
        print(f"\nwritten: summary_best.csv, summary_table.csv, summary_by_cell.csv, "
              f"summary_tts_by_cell.csv, summary_vs_loginterp.csv, records_flat.csv  (in {out})")
    return dict(rows=len(rows),
                cells=int(summary[["graph_type", "n", "p"]].drop_duplicates().shape[0]),
                methods=int(summary["method"].nunique()),
                best=None if best.empty else best.to_dict("records"))
