"""
report.py -- the summary tables, in the same shape the MaxCut study writes.

``siqaoa.report`` already knows how to turn ``records.jsonl`` into a tidy frame,
a per-method summary, per-cell pivots and the anchored-rule gap table.  All of
that applies unchanged here, because a cell is identified by ``graph_type`` and
this benchmark writes its cell there (``"mis/unit-disk[independence]"``).  Reusing
it means a run of this study drops straight into the analysis package written
for the MaxCut study, with no changes on either side.

What this module adds is the part that is specific to having several problems
and two ansaetze in one run:

    records_flat.csv        the tidy frame, with the family, ensemble, mixer and
                            the feasibility columns kept alongside siqaoa's own
    summary_by_family.csv   one row per (family, ensemble, mixer, method)
    summary_mixer.csv       the penalty track against the constrained track,
                            paired on the same instance, depth and method
"""
from __future__ import annotations

import os

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa import report as _report                                  # noqa: E402

__all__ = ["write_problem_reports", "problem_frame", "KEEP"]

#: siqaoa's columns, plus what a constrained problem needs to be read honestly
KEEP = tuple(_report._KEEP) + (
    "problem", "ensemble", "mixer", "class_key", "reported_opt",
    "penalty_lambda", "penalty_verified",
    "p_feas", "ar_feasible", "ar_minmax", "obj_gap_feasible", "obj_mean_feasible",
    "energy_phys", "mode_feasible", "mode_optimal", "mode_objective", "mode_prob",
    "shots99", "p_hit_shots", "citation",
)


def problem_frame(rows: list):
    import pandas as pd

    keep = [{k: r.get(k) for k in KEEP} for r in rows if r.get("status") == "ok"]
    df = pd.DataFrame(keep)
    if df.empty:
        return df
    df["cell"] = list(zip(df["n"].astype(int), df["p"].astype(int)))
    df["cell_label"] = [f"({n},{p})" for n, p in df["cell"]]
    df["gap"] = 1.0 - df["ar"]
    return df


def _by_family(df):
    g = df.groupby(["problem", "ensemble", "mixer", "method"], observed=True)
    out = g.agg(
        rows=("ar", "size"),
        ar_mean=("ar", "mean"), ar_median=("ar", "median"), ar_min=("ar", "min"),
        p_opt_mean=("p_opt", "mean"),
        p_feas_mean=("p_feas", "mean"),
        ar_feasible_mean=("ar_feasible", "mean"),
        obj_gap_mean=("obj_gap_feasible", "mean"),
        tts99_median=("tts99", _report._median_finite),
        tts_calls_median=("tts_calls", _report._median_finite),
        seconds_mean=("seconds", "mean"),
    ).reset_index()
    out["solved_fraction"] = g["mode_optimal"].mean().to_numpy()
    return out.sort_values(["problem", "ensemble", "mixer", "ar_mean"],
                           ascending=[True, True, True, False])


def _mixer_comparison(df):
    """The two ansaetze on the same instance, depth and method."""
    import pandas as pd

    if df["mixer"].nunique() < 2:
        return pd.DataFrame()
    idx = ["problem", "ensemble", "n", "p", "instance", "method"]
    rows = []
    for metric in ("ar", "p_opt", "p_feas", "ar_feasible", "tts99", "tts_calls", "seconds"):
        piv = df.pivot_table(index=idx, columns="mixer", values=metric, aggfunc="first")
        cols = [c for c in piv.columns if c != "X"]
        for c in cols:
            sub = piv[["X", c]].dropna()
            if sub.empty:
                continue
            rows.append(dict(metric=metric, mixer=c, n_pairs=int(len(sub)),
                             mean_X=float(sub["X"].mean()),
                             mean_constrained=float(sub[c].mean()),
                             median_X=float(sub["X"].median()),
                             median_constrained=float(sub[c].median()),
                             constrained_wins=float((sub[c] > sub["X"]).mean())))
    return pd.DataFrame(rows)


def write_problem_reports(out: str, verbose: bool = True) -> dict:
    """Read ``out/records.jsonl`` and write every summary file."""
    rows = _report.load_records(os.path.join(out, "records.jsonl"))
    if not rows:
        print(f"no records in {out}")
        return {}
    df = problem_frame(rows)
    summary = _report.summarise(df)

    summary.to_csv(os.path.join(out, "summary_table.csv"), index=False)
    _report.pivot_by_cell(summary, "ar_median").to_csv(
        os.path.join(out, "summary_by_cell.csv"))
    _report.pivot_by_cell(summary, "tts99_median").to_csv(
        os.path.join(out, "summary_tts_by_cell.csv"))
    best = _report.best_by_cell(summary)
    if not best.empty:
        best.to_csv(os.path.join(out, "summary_best.csv"), index=False)
    gap = _report.anchored_gap(summary)
    if not gap.empty:
        gap.to_csv(os.path.join(out, "summary_vs_loginterp.csv"), index=False)
    fam = _by_family(df)
    fam.to_csv(os.path.join(out, "summary_by_family.csv"), index=False)
    mix = _mixer_comparison(df)
    if not mix.empty:
        mix.to_csv(os.path.join(out, "summary_mixer.csv"), index=False)
    df.to_csv(os.path.join(out, "records_flat.csv"), index=False)

    if verbose:
        print()
        print(_report.best_text(best))
        print()
        cols = ["problem", "ensemble", "mixer", "method", "ar_mean", "p_opt_mean",
                "p_feas_mean", "tts99_median", "tts_calls_median"]
        head = fam.groupby(["problem", "ensemble", "mixer"], observed=True).head(3)
        print("best three methods per (family, ensemble, mixer)")
        print(head[cols].to_string(index=False,
                                   float_format=lambda v: f"{v:.4g}"))
        if not mix.empty:
            print("\npenalty track (X) against the constrained mixer, paired")
            print(mix.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        print(f"\nwritten: summary_by_family.csv, summary_mixer.csv, summary_best.csv, "
              f"summary_table.csv, summary_by_cell.csv, summary_tts_by_cell.csv, "
              f"records_flat.csv  (in {out})")
    return dict(rows=len(rows), families=int(df["problem"].nunique()),
                cells=int(summary[["graph_type", "n", "p"]].drop_duplicates().shape[0]),
                methods=int(summary["method"].nunique()))
