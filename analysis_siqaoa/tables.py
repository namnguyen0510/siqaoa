"""
tables.py -- every number the document quotes, computed once and written out.

The document never contains a hand-typed figure.  This module produces

    stats.json          the whole computation, machine readable
    table_headline.tex  one row per method: quality, probability, the three
                        cost metrics, and the win rate against siQAOA
    table_paired.tex    siQAOA against each baseline, paired per instance,
                        with confidence intervals and two nonparametric tests
    table_cost.tex      the runtime and circuit-evaluation ratios
    table_equalbudget.tex   the control that gives every sampler 32 draws

and the same content as CSV for anyone who wants to replot it.

Two conventions make the comparisons defensible.  First, everything is paired:
the ratio or difference is formed on each instance and only then summarised, so
a method is never credited for being lucky in which instances it was handed.
Second, medians are used for the cost metrics, because the repetition factor
R_99 = log(0.01)/log(1 - P_opt) is unbounded -- one instance a rule never
solves would otherwise dominate a mean.  Where a metric is infinite the
fraction of such tasks is reported rather than silently dropped.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import stats as st
from .common import (BASELINES, COBYLA, METHODS, RULES, SIQAOA, Run, label_of)

__all__ = ["compute", "write_tables", "write_stats_json", "TEX_TABLES"]

TEX_TABLES = ("table_headline", "table_paired", "table_cost", "table_equalbudget",
              "table_bycell")

_FINITE = [np.inf, -np.inf]


def _clean(s: pd.Series) -> pd.Series:
    return s.replace(_FINITE, np.nan)


def _evals_spent(d: pd.DataFrame) -> np.ndarray:
    """Circuit evaluations spent producing the schedule."""
    return np.where(d["method"] == COBYLA, d["cum_evals"], d["n_evals"]).astype(float)


# ---------------------------------------------------------------- computation
def compute(run: Run, n_boot: int = 10000) -> dict:
    out: dict = {}
    cfg = run.study.get("config", {})
    out["design"] = dict(
        nodes=[int(v) for v in run.nodes], depths=[int(v) for v in run.depths],
        graph_types=list(run.graph_types), n_instances=run.n_instances,
        tasks_per_method=int(len(run.flat) // len(METHODS)),
        n_methods=len(METHODS), n_rows=int(len(run.flat)),
        created=run.study.get("created"),
        siqaoa_version=run.study.get("siqaoa_version"),
        n_samples=cfg.get("n_samples"), adaptive_budget=cfg.get("adaptive_budget"),
        adaptive_stages=cfg.get("adaptive_stages"), optimizer=cfg.get("optimizer"),
        ladder=cfg.get("ladder"), budget_scale=cfg.get("budget_scale"),
        budget_cap=cfg.get("budget_cap"), opt_restarts=cfg.get("opt_restarts"),
        backend=cfg.get("backend"), workers=cfg.get("workers"), seed=cfg.get("seed"),
        cal_instances=cfg.get("cal_instances"), prior=cfg.get("prior"),
        er_p=cfg.get("er_p"),
    )

    # ------------------------------------------------ per-method headline row
    head = {}
    for m in METHODS:
        d = run.sub(method=m)
        ev = _evals_spent(d)
        head[m] = dict(
            label=label_of(m),
            ar=st.describe(d["ar"]),
            deficit=st.describe(1.0 - d["ar"]),
            p_opt=st.describe(d["p_opt"]),
            tts99=st.describe(_clean(d["tts99"])),
            tts_layers=st.describe(_clean(d["tts_layers"])),
            tts_calls=st.describe(_clean(d["tts_calls"])),
            seconds=st.describe(d["seconds"]),
            evals_spent=st.describe(ev),
            infinite_frac=float((~np.isfinite(d["tts_calls"])).mean()),
            ar_worst=float(d["ar"].min()),
        )
    out["headline"] = head

    # ------------------------------------------------------- paired against siQAOA
    metrics = dict(ar=True, p_opt=True, tts99=False, tts_layers=False,
                   tts_calls=False, seconds=False)
    out["paired"] = {}
    for metric, higher in metrics.items():
        tab = run.pivot(metric).replace(_FINITE, np.nan)
        res = {}
        for m in BASELINES:
            sel = tab[[SIQAOA, m]].dropna()
            res[m] = st.paired(sel[SIQAOA].to_numpy(), sel[m].to_numpy(),
                               baseline=m, metric=metric, higher_is_better=higher,
                               n_boot=n_boot).as_dict()
        out["paired"][metric] = res

    # the deliberately hard comparison: the best rule chosen per instance
    t_ar = run.pivot("ar")
    best_rule = t_ar[list(RULES)].max(axis=1)
    out["vs_best_rule"] = st.paired(t_ar[SIQAOA].to_numpy(), best_rule.to_numpy(),
                                    baseline="best rule per instance", metric="ar",
                                    higher_is_better=True, n_boot=n_boot).as_dict()

    # -------------------------------------------------------- evaluation budget
    ex = run.extra
    budget = {}
    for m in METHODS:
        d = run.sub(method=m)
        e = ex[ex["method"] == m] if ex is not None else None
        budget[m] = dict(
            draws=float(np.nanmean(e["sample_evals"])) if e is not None and m != COBYLA else 0.0,
            calibration=float(np.nanmean(e["calibration_evals_amortised"]))
            if e is not None and m != COBYLA else 0.0,
            ladder=float(np.nanmean(d["cum_evals"] - d["n_evals"])) if m == COBYLA else 0.0,
            optimiser=float(np.nanmean(d["n_evals"])) if m == COBYLA else 0.0,
            total_median=float(np.median(_evals_spent(d))),
            total_mean=float(np.mean(_evals_spent(d))),
            wall_seconds_mean=float(d["seconds"].mean()),
        )
        if e is not None and "cum_seconds" in e.columns and m == COBYLA:
            v = float(np.nanmean(e["cum_seconds"]))
            if np.isfinite(v):
                budget[m]["wall_seconds_mean"] = v
    out["budget"] = budget

    # -------------------------------------------- equal-budget control (32 draws)
    out["equal_budget"] = _equal_budget(run, n_boot=n_boot)

    # ------------------------------------------- what it costs COBYLA to catch up
    out["catchup"] = _catchup(run)

    # ------------------------------------------------------ marginal value of a draw
    out["bestofk"] = _bestofk(run)

    # --------------------------------------------------------------- per cell
    cells = []
    for (n, p), g in run.flat.groupby(["n", "p"], observed=True):
        row = dict(n=int(n), p=int(p))
        for m in METHODS:
            gm = g[g["method"] == m]
            row[f"ar_{m}"] = float(gm["ar"].mean())
            row[f"popt_{m}"] = float(gm["p_opt"].mean())
            row[f"tts99_{m}"] = float(np.nanmedian(_clean(gm["tts99"])))
            row[f"calls_{m}"] = float(np.nanmedian(_clean(gm["tts_calls"])))
        cells.append(row)
    out["cells"] = cells
    return out


def _equal_budget(run: Run, n_boot: int = 10000) -> dict:
    """Give siQAOA only its first 32 draws -- the budget the one-shot rules get."""
    if run.siq is None or run.samples is None:
        return {}
    idx = ["graph_type", "n", "p", "instance_name"]
    siq = run.siq.pivot_table(index=idx, columns="k", values="ar")
    acc = np.maximum.accumulate(siq.to_numpy(float), axis=1)
    order = siq.index
    rules = (run.samples.pivot_table(index=idx + ["method"], columns="k", values="ar")
             .max(axis=1).unstack("method").reindex(order))
    k32 = pd.Series(acc[:, 31], index=order)
    kfull = pd.Series(acc[:, -1], index=order)
    res = dict(k_equal=32, k_full=int(acc.shape[1]),
               siqaoa_k32=st.describe(k32), siqaoa_full=st.describe(kfull),
               per_rule={})
    for m in RULES:
        if m not in rules.columns:
            continue
        sel = pd.concat([k32, rules[m]], axis=1).dropna()
        res["per_rule"][m] = st.paired(sel.iloc[:, 0].to_numpy(), sel.iloc[:, 1].to_numpy(),
                                       baseline=m, metric="ar_best_of_32",
                                       higher_is_better=True, n_boot=n_boot).as_dict()
    best = rules[[m for m in RULES if m in rules.columns]].max(axis=1)
    res["vs_best_rule_k32"] = st.paired(k32.to_numpy(), best.to_numpy(),
                                        baseline="best rule per instance",
                                        metric="ar_best_of_32", higher_is_better=True,
                                        n_boot=n_boot).as_dict()
    res["vs_best_rule_full"] = st.paired(kfull.to_numpy(), best.to_numpy(),
                                         baseline="best rule per instance",
                                         metric="ar_best_of_256", higher_is_better=True,
                                         n_boot=n_boot).as_dict()
    # how many draws before siQAOA passes the per-instance best rule
    tgt = best.to_numpy()
    need = np.full(acc.shape[0], np.nan)
    for i in range(acc.shape[0]):
        w = np.flatnonzero(acc[i] > tgt[i])
        if w.size:
            need[i] = w[0] + 1
    res["draws_to_pass_best_rule"] = st.describe(need)
    res["never_passes_frac"] = float(np.isnan(need).mean())
    return res


def _bestofk(run: Run) -> dict:
    """Mean best-of-k curve and the marginal value of the 32nd draw."""
    if run.siq is None or run.samples is None:
        return {}
    idx = ["graph_type", "n", "p", "instance_name"]
    out = {}
    siq = run.siq.pivot_table(index=idx, columns="k", values="ar")
    acc = np.maximum.accumulate(siq.to_numpy(float), axis=1)
    curve = acc.mean(axis=0)
    out[SIQAOA] = dict(curve=[float(v) for v in curve],
                       gain_16_to_32=float(curve[31] - curve[15]),
                       gain_32_to_64=float(curve[63] - curve[31]),
                       gain_128_to_256=float(curve[255] - curve[127]))
    for m in RULES:
        s = run.samples[run.samples["method"] == m]
        if s.empty:
            continue
        piv = s.pivot_table(index=idx, columns="k", values="ar")
        a = np.maximum.accumulate(piv.to_numpy(float), axis=1)
        c = a.mean(axis=0)
        out[m] = dict(curve=[float(v) for v in c],
                      gain_16_to_32=float(c[31] - c[15]),
                      gain_8_to_16=float(c[15] - c[7]))
    return out


def _catchup(run: Run) -> dict:
    """The circuits COBYLA must spend to reach the quality siQAOA returned."""
    if run.trace is None:
        return {}
    siq = run.sub(method=SIQAOA).set_index(["instance_name", "p"])
    cob = run.sub(method=COBYLA).set_index(["instance_name", "p"])
    need, ratio, censored = [], [], 0
    for (name, p), g in run.trace.groupby(["instance_name", "p"], observed=True):
        key = (name, p)
        if key not in siq.index or key not in cob.index:
            continue
        target = float(siq.loc[key, "ar"])
        siq_ev = float(siq.loc[key, "n_evals"])
        row = cob.loc[key]
        off = float(row["cum_evals"]) - float(row["n_evals"])
        g = g.sort_values("n_eval")
        hit = g[g["ar"] >= target]
        if hit.empty:
            censored += 1
            continue
        v = float(hit["n_eval"].iloc[0]) + off
        need.append(v)
        ratio.append(v / siq_ev)
    need = np.asarray(need, float)
    ratio = np.asarray(ratio, float)
    total = len(need) + censored
    return dict(n_tasks=int(total), n_reached=int(need.size),
                never_frac=float(censored / total) if total else float("nan"),
                evals=st.describe(need), ratio=st.describe(ratio),
                ratio_ci=list(st.bootstrap_ci(ratio, np.median)),
                siqaoa_evals_median=float(run.sub(method=SIQAOA)["n_evals"].median()),
                cobyla_budget_median=float(run.sub(method=COBYLA)["cum_evals"].median()))


# -------------------------------------------------------------------- writing
def _fmt(v, nd=3, pct=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return r"$\infty$"
    if pct:
        return f"{100 * v:.1f}\\%"
    return f"{v:.{nd}f}" if abs(v) < 1e4 else f"{v:.3g}"


def _g(v, nd=3):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return r"$\infty$"
    return f"{v:.{nd}g}"


def _row_style(m: str, cells: list) -> str:
    """Red for siQAOA, bold-black for COBYLA, so the tables read like the plots."""
    body = " & ".join(cells)
    if m == SIQAOA:
        return r"\rowcolor{siqaoabg}" + "\n" + body + r" \\"
    return body + r" \\"


def write_stats_json(res: dict, path: str) -> str:
    """The whole computation, so the document's numbers can be checked or reused."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    return path


def write_tables(res: dict, outdir: str) -> dict:
    os.makedirs(outdir, exist_ok=True)
    files = {}

    # ---------------------------------------------------------- headline table
    lines = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Method & $\bar\alpha$ & $1-\bar\alpha$ & $P_{\mathrm{opt}}$ & "
             r"$\mathrm{TTS}_{99}$ & $p/P_{\mathrm{opt}}$ & "
             r"$\mathrm{calls}_{99}$ & evals \\",
             r" & mean & mean & median & median & median & median & median \\",
             r"\midrule"]
    for m in METHODS:
        h = res["headline"][m]
        name = label_of(m)
        if m == SIQAOA:
            name = r"\textbf{\textcolor{siqaoa}{" + name + "}}"
        elif m == COBYLA:
            name = r"\textbf{" + name + "}"
        lines.append(_row_style(m, [
            name, _fmt(h["ar"]["mean"], 4), _g(h["deficit"]["mean"], 2),
            _fmt(h["p_opt"]["median"], 3), _g(h["tts99"]["median"], 4),
            _g(h["tts_layers"]["median"], 4), _g(h["tts_calls"]["median"], 4),
            _g(h["evals_spent"]["median"], 4)]))
    lines += [r"\bottomrule", r"\end{tabular}"]
    files["table_headline"] = "\n".join(lines)

    # ------------------------------------------------------------ paired table
    lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
             r"Baseline & $\Delta\bar\alpha$ & 95\% CI & win rate & sign test & "
             r"Cliff's $\delta$ \\", r"\midrule"]
    for m in BASELINES:
        q = res["paired"]["ar"][m]
        lines.append(" & ".join([
            label_of(m), f"${q['mean_diff']:+.4f}$",
            f"$[{q['diff_lo']:+.4f},\\,{q['diff_hi']:+.4f}]$",
            _fmt(q["win_rate"], pct=True), st.fmt_p(q["sign_p"], q.get("sign_log10p")),
            f"{q['delta']:+.3f}"]) + r" \\")
    q = res["vs_best_rule"]
    lines += [r"\midrule", " & ".join([
        r"\emph{best rule per instance}", f"${q['mean_diff']:+.4f}$",
        f"$[{q['diff_lo']:+.4f},\\,{q['diff_hi']:+.4f}]$",
        _fmt(q["win_rate"], pct=True), st.fmt_p(q["sign_p"], q.get("sign_log10p")),
        f"{q['delta']:+.3f}"]) + r" \\", r"\bottomrule", r"\end{tabular}"]
    files["table_paired"] = "\n".join(lines)

    # -------------------------------------------------------------- cost table
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
             r"Baseline & $\mathrm{TTS}_{99}$ & $p/P_{\mathrm{opt}}$ & "
             r"$\mathrm{calls}_{99}$ & wall clock \\",
             r" & \multicolumn{4}{c}{median per-instance ratio to siQAOA "
             r"(95\% CI of the median)} \\", r"\midrule"]
    for m in BASELINES:
        cells = [label_of(m)]
        for metric in ("tts99", "tts_layers", "tts_calls", "seconds"):
            q = res["paired"][metric][m]
            cells.append(f"${q['ratio_median']:.2f}$"
                         f"\\,\\tiny$[{q['ratio_lo']:.2f},{q['ratio_hi']:.2f}]$")
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    files["table_cost"] = "\n".join(lines)

    # ----------------------------------------------------- equal-budget control
    eb = res.get("equal_budget") or {}
    if eb:
        lines = [r"\begin{tabular}{lrrrr}", r"\toprule",
                 r"Rule (32 draws) & $\bar\alpha$ rule & "
                 r"$\Delta\bar\alpha$ vs siQAOA@32 & win rate & sign test \\",
                 r"\midrule"]
        for m in RULES:
            q = eb["per_rule"].get(m)
            if not q:
                continue
            lines.append(" & ".join([
                label_of(m), _fmt(q["mean_b"], 4), f"${q['mean_diff']:+.4f}$",
                _fmt(q["win_rate"], pct=True),
                st.fmt_p(q["sign_p"], q.get("sign_log10p"))]) + r" \\")
        for key, cap in (("vs_best_rule_k32", r"\emph{best rule per instance} vs siQAOA@32"),
                         ("vs_best_rule_full", r"\emph{best rule per instance} vs siQAOA@256")):
            q = eb[key]
            lines += [r"\midrule", " & ".join([
                cap, _fmt(q["mean_b"], 4), f"${q['mean_diff']:+.4f}$",
                _fmt(q["win_rate"], pct=True),
                st.fmt_p(q["sign_p"], q.get("sign_log10p"))]) + r" \\"]
        lines += [r"\bottomrule", r"\end{tabular}"]
        files["table_equalbudget"] = "\n".join(lines)

    # ------------------------------------------------------------- cell table
    lines = [r"\begin{tabular}{rr" + "r" * 4 + r"}", r"\toprule",
             r"$n$ & $p$ & $\bar\alpha$ siQAOA & $\bar\alpha$ best rule & "
             r"$\bar\alpha$ COBYLA & median $\mathrm{calls}_{99}$ ratio COBYLA/siQAOA \\",
             r"\midrule"]
    for c in res["cells"]:
        best = max(c[f"ar_{m}"] for m in RULES)
        ratio = c[f"calls_{COBYLA}"] / c[f"calls_{SIQAOA}"]
        lines.append(" & ".join([
            str(c["n"]), str(c["p"]),
            r"\textcolor{siqaoa}{" + _fmt(c[f"ar_{SIQAOA}"], 4) + "}",
            _fmt(best, 4), _fmt(c[f"ar_{COBYLA}"], 4), f"{ratio:.1f}"]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    files["table_bycell"] = "\n".join(lines)

    for name, body in files.items():
        with open(os.path.join(outdir, f"{name}.tex"), "w") as fh:
            fh.write(body + "\n")

    # a flat CSV of the headline numbers, for replotting elsewhere
    rows = []
    for m in METHODS:
        h = res["headline"][m]
        rows.append(dict(method=m, label=h["label"], ar_mean=h["ar"]["mean"],
                         ar_median=h["ar"]["median"], ar_min=h["ar_worst"],
                         p_opt_mean=h["p_opt"]["mean"], p_opt_median=h["p_opt"]["median"],
                         tts99_median=h["tts99"]["median"],
                         tts_layers_median=h["tts_layers"]["median"],
                         tts_calls_median=h["tts_calls"]["median"],
                         evals_median=h["evals_spent"]["median"],
                         seconds_mean=h["seconds"]["mean"]))
    pd.DataFrame(rows).to_csv(os.path.join(outdir, "headline.csv"), index=False)
    pd.DataFrame(res["cells"]).to_csv(os.path.join(outdir, "by_cell.csv"), index=False)
    return files
