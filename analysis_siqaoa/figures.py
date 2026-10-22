"""
figures.py -- every figure in the analysis, one function each.

Conventions that hold in all of them

    * siQAOA is red (#d62728) with a star marker and the heaviest line, drawn
      on top of everything else;
    * COBYLA, the optimised reference, is black and dashed;
    * each one-shot schedule rule keeps one colour and one marker throughout,
      so a reader who learns the legend once can read every panel;
    * error bands and error bars are 95 % confidence intervals of the mean
      over instances, never standard deviations, and the caption says so;
    * "circuit evaluations" always means the total the protocol spent,
      including the warm-start ladder for COBYLA and the amortised calibration
      for the sampling track -- the accounting the run itself records in
      ``cum_evals`` and ``n_evals``.

Each function returns ``(name, caption)``; ``ALL`` lists them in document
order and ``make_all`` draws the lot.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                              # noqa: E402
from matplotlib.lines import Line2D                          # noqa: E402

from .common import (BASELINES, COBYLA, GRAPH_LABEL, METHODS, RULES,  # noqa: E402
                     SIQAOA, Run, label_of, plot_kwargs, save_figure, style_of,
                     use_style)

__all__ = ["ALL", "SOURCES", "make_all", "Fig"]

#: which file of the run each figure is drawn from.  The document prints these
#: in red next to every figure, so a reader can go back to the source of any
#: number without having to guess.
_FLAT = "records_flat.csv"
_TRACE = "analysis/cache/cobyla_trace.csv.gz"
_SAMP = "analysis/cache/ar_samples.csv.gz"
_SIQ = "analysis/cache/siqaoa_samples.csv.gz"
_XTRA = "analysis/cache/row_extra.csv"
SOURCES = {
    "fig01_ar_vs_depth": [_FLAT],
    "fig02_ar_vs_size": [_FLAT],
    "fig03_ar_by_graph": [_FLAT],
    "fig04_gap_box": [_FLAT],
    "fig05_ar_ecdf": [_FLAT],
    "fig06_infidelity": [_FLAT],
    "fig07_popt_vs_depth": [_FLAT],
    "fig08_winrate_heatmap": [_FLAT],
    "fig09_scatter_pairs": [_FLAT],
    "fig10_worstcase": [_FLAT],
    "fig11_consistency": [_FLAT],
    "fig12_runtime_vs_depth": [_FLAT],
    "fig13_tts99_vs_depth": [_FLAT],
    "fig14_ttslayers_vs_depth": [_FLAT],
    "fig15_speedup_bars": [_FLAT],
    "fig16_pareto_time": [_FLAT],
    "fig17_ttscalls_vs_depth": [_FLAT],
    "fig18_evals_breakdown": [_FLAT, _XTRA],
    "fig19_cobyla_convergence": [_FLAT, _TRACE],
    "fig20_cost_to_match": [_FLAT, _TRACE],
    "fig21_bestofk": [_FLAT, _SAMP, _SIQ],
    "fig22_sample_violin": [_FLAT, _SAMP, _SIQ],
    "fig23_evalreduction_bars": [_FLAT],
    "fig24_calls_ecdf": [_FLAT],
    "fig25_efficiency_frontier": [_FLAT],
    "fig26_popt_samples": [_FLAT, _SIQ],
    "fig27_delta_by_cell": [_FLAT],
    "fig28_summary_panel": [_FLAT],
}

_CI = 1.959963984540054          # 95 % normal quantile


# ----------------------------------------------------------------- helpers
def _ci(g: pd.Series) -> float:
    """Half-width of the 95 % confidence interval of the mean."""
    x = g.to_numpy(float)
    x = x[np.isfinite(x)]
    return _CI * x.std(ddof=1) / np.sqrt(x.size) if x.size > 1 else 0.0


def _agg(df: pd.DataFrame, by, col: str) -> pd.DataFrame:
    """mean, 95 % CI half-width, median and count of ``col`` grouped by ``by``."""
    g = df.groupby(by, observed=True)[col]
    out = g.agg(mean="mean", median="median", count="count").reset_index()
    out["ci"] = g.apply(_ci).to_numpy()
    return out


def _evals(df: pd.DataFrame) -> pd.Series:
    """Circuit evaluations the protocol spent: the ladder for COBYLA, draws else."""
    return np.where(df["method"] == COBYLA, df["cum_evals"], df["n_evals"])


def _legend(fig, ncol: int = 5, y: float = -0.02, methods=METHODS):
    handles = [Line2D([], [], **{k: v for k, v in plot_kwargs(m).items()
                                 if k != "zorder"}) for m in methods]
    fig.legend(handles, [label_of(m) for m in methods], loc="lower center",
               ncol=ncol, bbox_to_anchor=(0.5, y), columnspacing=1.3,
               handletextpad=0.5)


def _panel_grid(nrow, ncol, w=3.35, h=2.75, **kw):
    fig, axs = plt.subplots(nrow, ncol, figsize=(w * ncol, h * nrow), **kw)
    return fig, np.atleast_1d(axs).reshape(nrow, ncol)


def _tag(ax, text):
    ax.set_title(text, pad=4)


def _labels(fig, xlabel: str, ylabel: str, xy: float = 0.082, yx: float = 0.005,
            y: float = 0.56):
    """One x and one y label for the whole grid, placed above the legend.

    Per-axes labels collide on a two-row grid whenever the text is longer than
    a panel is tall, which is most of the cost metrics here; a single figure
    label reads better and never overlaps.  ``xy`` is the height of the x label
    in figure coordinates -- it has to clear the legend, which sits below it.
    """
    fig.supxlabel(xlabel, x=0.54, y=xy, fontsize=10)
    fig.supylabel(ylabel, x=yx, y=y, fontsize=10)


@dataclass
class Fig:
    name: str
    func: object
    short: str          # the one-line title used in the document
    caption: str


# ======================================================================
#  A.  Solution quality
# ======================================================================
def fig01_ar_vs_depth(run: Run, outdir: str):
    """Approximation ratio against circuit depth, one panel per problem size."""
    ns = run.nodes
    fig, axs = _panel_grid(2, 2, w=3.6, sharex=True, sharey=False)
    for ax, n in zip(axs.ravel(), ns):
        # the top five methods live inside a band of width 0.01, which the full
        # axis cannot resolve, so each panel carries a zoom of that band
        ins = ax.inset_axes([0.30, 0.13, 0.66, 0.46])
        for m in METHODS:
            d = _agg(run.sub(method=m, n=n), "p", "ar")
            for a in (ax, ins):
                a.plot(d["p"], d["mean"], **plot_kwargs(m))
                a.fill_between(d["p"], d["mean"] - d["ci"], d["mean"] + d["ci"],
                               color=style_of(m).colour, alpha=0.13, lw=0,
                               zorder=style_of(m).zorder - 1)
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
        top = run.sub(method=SIQAOA, n=n)["ar"].mean()
        ins.set_ylim(top - 0.0135, top + 0.0015)
        ins.set_xticks(run.depths)
        ins.tick_params(labelsize=6.5, pad=1.5)
        ins.set_title("zoom", fontsize=6.5, pad=1.5)
        for s in ins.spines.values():
            s.set_linewidth(0.6)
    _legend(fig, ncol=5, y=-0.03)
    fig.suptitle("Solution quality against depth, averaged over 90 instances per point", y=1.0)
    _labels(fig, "QAOA depth $p$ (layers)", r"approximation ratio $\alpha$")
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig01_ar_vs_depth")
    plt.close(fig)
    return ("Approximation ratio versus depth, by problem size",
            "Mean approximation ratio $\\alpha$ against QAOA depth $p$, one panel per "
            "problem size $n$. Each point averages the 90 instances of that "
            "$(n,p)$ cell (3 graph ensembles $\\times$ 30 instances); the band is a 95\\% "
            "confidence interval of the mean. siQAOA (red) sits above every one-shot "
            "schedule rule at every depth and above the COBYLA reference (black, dashed) "
            "at every $n$.")


def fig02_ar_vs_size(run: Run, outdir: str):
    """Approximation ratio against problem size, one panel per depth."""
    ps = run.depths
    fig, axs = _panel_grid(1, len(ps), w=3.0, h=3.9, sharey=True)
    for ax, p in zip(axs.ravel(), ps):
        for m in METHODS:
            d = _agg(run.sub(method=m, p=p), "n", "ar")
            ax.plot(d["n"], d["mean"], **plot_kwargs(m))
            ax.fill_between(d["n"], d["mean"] - d["ci"], d["mean"] + d["ci"],
                            color=style_of(m).colour, alpha=0.13, lw=0)
        _tag(ax, f"$p={p}$")
        ax.set_xlabel("problem size $n$ (qubits)")
        ax.set_xticks(run.nodes)
    axs[0, 0].set_ylabel(r"approximation ratio $\alpha$")
    _legend(fig)
    fig.suptitle("Quality against problem size at fixed depth", y=1.0)
    fig.tight_layout(rect=(0, 0.22, 1, 0.97))
    save_figure(fig, outdir, "fig02_ar_vs_size")
    plt.close(fig)
    return ("Approximation ratio versus problem size",
            "Mean approximation ratio against the number of qubits $n$, one panel per "
            "depth $p$; 90 instances per point, 95\\% confidence band. The one-shot rules "
            "lose quality as $n$ grows because a fixed schedule shape transfers worse "
            "between sizes; siQAOA's curve is the flattest of the sampling track.")


def fig03_ar_by_graph(run: Run, outdir: str):
    """Approximation ratio against depth, separated by graph ensemble."""
    gts = run.graph_types
    fig, axs = _panel_grid(1, len(gts), w=3.3, h=3.9, sharey=False)
    for ax, gt in zip(axs.ravel(), gts):
        for m in METHODS:
            d = _agg(run.sub(method=m, graph_type=gt), "p", "ar")
            ax.plot(d["p"], d["mean"], **plot_kwargs(m))
            ax.fill_between(d["p"], d["mean"] - d["ci"], d["mean"] + d["ci"],
                            color=style_of(m).colour, alpha=0.13, lw=0)
        _tag(ax, GRAPH_LABEL.get(gt, gt))
        ax.set_xlabel("QAOA depth $p$ (layers)")
        ax.set_xticks(run.depths)
    axs[0, 0].set_ylabel(r"approximation ratio $\alpha$")
    _legend(fig)
    fig.suptitle("Quality by graph ensemble (120 instances per point)", y=1.0)
    fig.tight_layout(rect=(0, 0.22, 1, 0.97))
    save_figure(fig, outdir, "fig03_ar_by_graph")
    plt.close(fig)
    return ("Approximation ratio by graph ensemble",
            "Mean approximation ratio against depth for each of the three ensembles: "
            "unweighted 3-regular, weighted 3-regular and Erd\\H{o}s--R\\'enyi with "
            "$q=0.5$. Every point averages 120 instances (4 sizes $\\times$ 30 instances); "
            "the band is a 95\\% confidence interval. The ordering of the methods is the "
            "same in all three panels, so the advantage is not an artefact of one ensemble.")


def fig04_gap_box(run: Run, outdir: str):
    """Per-instance quality gap between siQAOA and each baseline."""
    t = run.pivot("ar")
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    data = [(t[SIQAOA] - t[m]).to_numpy() for m in BASELINES]
    bp = ax.boxplot(data, vert=True, widths=0.6, showfliers=False,
                    patch_artist=True, medianprops=dict(color="k", lw=1.4),
                    whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9))
    for patch, m in zip(bp["boxes"], BASELINES):
        patch.set_facecolor(style_of(m).colour)
        patch.set_alpha(0.45)
        patch.set_edgecolor(style_of(m).colour)
    for i, m in enumerate(BASELINES, start=1):
        d = t[SIQAOA] - t[m]
        ax.scatter([i], [d.mean()], marker="D", s=26, color="#d62728",
                   zorder=6, edgecolor="k", linewidth=0.5)
    ax.axhline(0.0, color="#d62728", lw=1.6, ls="-", zorder=2)
    ax.set_xticks(range(1, len(BASELINES) + 1))
    ax.set_xticklabels([label_of(m) for m in BASELINES], rotation=22, ha="right")
    ax.set_xlabel("baseline method")
    ax.set_ylabel(r"$\alpha_{\mathrm{siQAOA}} - \alpha_{\mathrm{baseline}}$")
    ax.set_title(f"Paired quality gap on all {len(t)} benchmark tasks "
                 "(box: quartiles, whiskers: 1.5 IQR, diamond: mean)")
    ax.legend(handles=[Line2D([], [], color="#d62728", lw=1.6, label="no difference"),
                       Line2D([], [], marker="D", color="#d62728", ls="none",
                              markeredgecolor="k", label="mean gap")],
              loc="upper right")
    fig.tight_layout()
    save_figure(fig, outdir, "fig04_gap_box")
    plt.close(fig)
    return ("Paired per-instance quality gap",
            "Distribution of the paired difference $\\alpha_{\\mathrm{siQAOA}}-"
            "\\alpha_{\\mathrm{baseline}}$ over every benchmark task: the same graph at the "
            "same depth solved by both methods, so the instance-to-instance spread cancels. "
            "Boxes show quartiles, whiskers $1.5\\times$IQR, the red diamond the mean and "
            "the red line the no-difference level. A box lying entirely above the red line "
            "means siQAOA wins on essentially every instance.")


def fig05_ar_ecdf(run: Run, outdir: str):
    """Empirical distribution of the approximation ratio over all tasks."""
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 4.1))
    for m in METHODS:
        x = np.sort(run.sub(method=m)["ar"].to_numpy(float))
        y = np.arange(1, x.size + 1) / x.size
        kw = plot_kwargs(m, marker="", ms=0)
        axs[0].plot(x, y, **kw)
        axs[1].plot(1.0 - x[::-1], 1.0 - y[::-1], **kw)
    axs[0].set_xlabel(r"approximation ratio $\alpha$")
    axs[0].set_ylabel("fraction of tasks at or below")
    axs[0].set_title("Empirical CDF of solution quality")
    axs[0].set_xlim(0.55, 1.002)
    axs[1].set_xscale("log")
    axs[1].set_xlabel(r"quality deficit $1-\alpha$")
    axs[1].set_ylabel("fraction of tasks above")
    axs[1].set_title("Upper tail of the deficit (log scale)")
    _legend(fig)
    fig.tight_layout(rect=(0, 0.20, 1, 1))
    save_figure(fig, outdir, "fig05_ar_ecdf")
    plt.close(fig)
    return ("Distribution of solution quality over all tasks",
            "Left: empirical CDF of the approximation ratio over all 1440 benchmark tasks "
            "per method. A curve further to the right is uniformly better. Right: the same "
            "data as a survival function of the deficit $1-\\alpha$ on a logarithmic axis, "
            "which resolves the near-optimal end where the methods actually differ. "
            "siQAOA's curve is to the right of every rule throughout and to the right of "
            "COBYLA over most of the range.")


def fig06_infidelity(run: Run, outdir: str):
    """Quality deficit on a log scale: the resolution the raw ratio hides."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = _agg(run.sub(method=m, n=n), "p", "ar")
            ax.semilogy(d["p"], 1.0 - d["mean"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"quality deficit $1-\bar\alpha$")
    fig.suptitle("Distance from optimality on a logarithmic scale", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig06_infidelity")
    plt.close(fig)
    return ("Quality deficit on a logarithmic scale",
            "The same means as Fig.~1 plotted as $1-\\bar\\alpha$ on a logarithmic axis. "
            "Near optimality a difference of $0.01$ in $\\alpha$ is an order of magnitude "
            "in the deficit, and the gap between siQAOA and the one-shot rules is one to "
            "two orders of magnitude at every $(n,p)$ cell.")


def fig07_popt_vs_depth(run: Run, outdir: str):
    """Probability of sampling an optimal bit string."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = _agg(run.sub(method=m, n=n), "p", "p_opt")
            ax.plot(d["p"], d["mean"], **plot_kwargs(m))
            ax.fill_between(d["p"], d["mean"] - d["ci"], d["mean"] + d["ci"],
                            color=style_of(m).colour, alpha=0.13, lw=0)
        _tag(ax, f"$n={n}$")
        ax.set_ylim(0, 1.02)
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"optimal-state probability $P_{\mathrm{opt}}$")
    fig.suptitle(r"Probability that one measurement returns an optimal cut", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig07_popt_vs_depth")
    plt.close(fig)
    return ("Optimal-state probability versus depth",
            "Mean probability $P_{\\mathrm{opt}}$ that a single measurement of the prepared "
            "state returns an optimal cut, against depth, one panel per size; 90 instances "
            "per point with a 95\\% confidence band. $P_{\\mathrm{opt}}$ is what sets the "
            "number of repetitions a real device needs, so this panel -- not the "
            "approximation ratio -- drives the time-to-solution figures that follow.")


def fig08_winrate_heatmap(run: Run, outdir: str):
    """Fraction of instances on which siQAOA beats each baseline, cell by cell."""
    t = run.pivot("ar")
    cells = sorted({(n, p) for _, n, p, _ in t.index})
    mat = np.zeros((len(BASELINES), len(cells)))
    for j, (n, p) in enumerate(cells):
        sel = t[(t.index.get_level_values("n") == n) & (t.index.get_level_values("p") == p)]
        for i, m in enumerate(BASELINES):
            mat[i, j] = (sel[SIQAOA] > sel[m]).mean()
    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{n},{p}" for n, p in cells], rotation=90, fontsize=7)
    ax.set_yticks(range(len(BASELINES)))
    ax.set_yticklabels([label_of(m) for m in BASELINES], fontsize=8)
    ax.set_xlabel(r"benchmark cell $(n,\,p)$")
    ax.set_ylabel("baseline method")
    ax.set_title("Fraction of the 90 instances per cell on which siQAOA gives the higher "
                 r"$\alpha$")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}".lstrip("0"), ha="center", va="center",
                    fontsize=5.4, color="black")
    fig.colorbar(im, ax=ax, label="win rate", pad=0.01)
    fig.tight_layout()
    save_figure(fig, outdir, "fig08_winrate_heatmap")
    plt.close(fig)
    return ("Cell-by-cell win rate",
            "Fraction of the 90 instances in each $(n,p)$ cell on which siQAOA reaches a "
            "strictly higher approximation ratio than the baseline named on the row. Green "
            "is a siQAOA win rate near 1, red near 0. The map shows where the advantage is "
            "uniform and where -- against COBYLA at the smallest sizes -- it is not.")


def fig09_scatter_pairs(run: Run, outdir: str):
    """Instance-by-instance scatter of siQAOA against each baseline."""
    t = run.pivot("ar")
    ncol = 3
    nrow = int(np.ceil(len(BASELINES) / ncol))
    fig, axs = _panel_grid(nrow, ncol, w=2.65, h=2.5)
    colours = {10: "#4c72b0", 12: "#dd8452", 14: "#55a868", 16: "#c44e52"}
    for ax, m in zip(axs.ravel(), BASELINES):
        nvals = t.index.get_level_values("n")
        for n in run.nodes:
            sel = nvals == n
            ax.scatter(t[m][sel], t[SIQAOA][sel], s=3.0, alpha=0.35,
                       color=colours.get(n, "0.4"), linewidths=0, label=f"$n={n}$")
        lo = min(t[m].min(), t[SIQAOA].min())
        ax.plot([lo, 1], [lo, 1], color="#d62728", lw=1.2, zorder=5)
        frac = (t[SIQAOA] > t[m]).mean()
        ax.set_title(f"{label_of(m)}  ({frac:.1%} above)", fontsize=8.6)
        ax.set_xlabel(r"$\alpha$ baseline")
        ax.set_ylabel(r"$\alpha$ siQAOA")
        ax.set_xlim(lo, 1.005)
        ax.set_ylim(lo, 1.005)
    for ax in axs.ravel()[len(BASELINES):]:
        ax.axis("off")
    handles = [Line2D([], [], marker="o", ls="none", color=colours[n], label=f"$n={n}$")
               for n in run.nodes]
    handles.append(Line2D([], [], color="#d62728", label="equal quality"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Instance-by-instance comparison: every point is one graph at one depth",
                 y=1.0)
    fig.tight_layout(rect=(0, 0.055, 1, 0.97))
    save_figure(fig, outdir, "fig09_scatter_pairs")
    plt.close(fig)
    return ("Instance-by-instance quality scatter",
            "Every point is one graph solved at one depth: the baseline's approximation "
            "ratio on the abscissa, siQAOA's on the ordinate, coloured by problem size. "
            "The red line is equal quality; a point above it is a siQAOA win. The "
            "percentage in each panel title is the win rate over all 1440 tasks.")


def fig10_worstcase(run: Run, outdir: str):
    """Worst instance in each cell -- the number a user actually has to live with."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = run.sub(method=m, n=n).groupby("p", observed=True)["ar"].min().reset_index()
            ax.plot(d["p"], d["ar"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"worst-case $\alpha$ over 90 instances")
    fig.suptitle("Worst instance in each benchmark cell", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig10_worstcase")
    plt.close(fig)
    return ("Worst-case quality per cell",
            "The minimum approximation ratio over the 90 instances of each $(n,p)$ cell. "
            "Means can hide a rule that fails badly on a few graphs; this panel is the "
            "guarantee a user would actually get. siQAOA's worst case is above the one-shot "
            "rules' worst case in every cell.")


def fig11_consistency(run: Run, outdir: str):
    """Spread of quality across instances: how predictable each method is."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = run.sub(method=m, n=n).groupby("p", observed=True)["ar"].std().reset_index()
            ax.semilogy(d["p"], d["ar"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"s.d. of $\alpha$ across instances")
    fig.suptitle("Instance-to-instance variability (lower is more reliable)", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig11_consistency")
    plt.close(fig)
    return ("Instance-to-instance variability",
            "Standard deviation of the approximation ratio across the 90 instances of each "
            "cell, on a logarithmic axis. A method with a low mean and a high spread is "
            "unusable in practice because the user cannot tell a good run from a bad one. "
            "siQAOA is both the highest in mean and among the tightest in spread.")


# ======================================================================
#  B.  Runtime
# ======================================================================
def fig12_runtime_vs_depth(run: Run, outdir: str):
    """Classical wall-clock cost of producing the schedule."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = _agg(run.sub(method=m, n=n), "p", "seconds")
            ax.semilogy(d["p"], d["mean"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", "wall-clock seconds per task")
    fig.suptitle("Cost of producing the schedule (simulator wall clock, log scale)", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig12_runtime_vs_depth")
    plt.close(fig)
    return ("Wall-clock cost of producing a schedule",
            "Mean wall-clock seconds spent by each method on one task, on a logarithmic "
            "axis. The one-shot rules share a single 32-draw evaluation pass and therefore "
            "share a runtime; siQAOA pays for its larger adaptive budget; COBYLA pays for "
            "the whole interpolation ladder. All timings come from the same 32-worker run "
            "on one machine, so they are comparable within this figure only.")


def fig13_tts99_vs_depth(run: Run, outdir: str):
    """Quantum time to solution: schedule duration times repetitions for 99 % success."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = run.sub(method=m, n=n)
            d = d[np.isfinite(d["tts99"])]
            g = d.groupby("p", observed=True)["tts99"].median().reset_index()
            ax.semilogy(g["p"], g["tts99"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"median $\mathrm{TTS}_{99}$ (schedule time units)")
    fig.suptitle("Quantum time to 99% success, $T_p \\times R_{99}$", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig13_tts99_vs_depth")
    plt.close(fig)
    return ("Quantum time to solution",
            "Median $\\mathrm{TTS}_{99}=T_p\\,R_{99}$, the total schedule duration a device "
            "must run to see an optimal cut with 99\\% confidence, where $T_p$ is the "
            "accumulated evolution time of one circuit and "
            "$R_{99}=\\lceil\\log(0.01)/\\log(1-P_{\\mathrm{opt}})\\rceil$. Medians are used "
            "because $R_{99}$ diverges on instances a rule never solves. Logarithmic axis; "
            "lower is better.")


def fig14_ttslayers_vs_depth(run: Run, outdir: str):
    """Circuit depth to solution, p / P_opt."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = run.sub(method=m, n=n)
            d = d[np.isfinite(d["tts_layers"])]
            g = d.groupby("p", observed=True)["tts_layers"].median().reset_index()
            ax.semilogy(g["p"], g["tts_layers"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"median $p/P_{\mathrm{opt}}$ (layers to solution)")
    fig.suptitle("Layers to solution, $p/P_{\\mathrm{opt}}$ (Apte et al., Eq. 2)", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig14_ttslayers_vs_depth")
    plt.close(fig)
    return ("Layers to solution",
            "Median of $p/P_{\\mathrm{opt}}$, the depth-normalised cost of solution used by "
            "Apte \\emph{et al.}, against depth. It counts how many QAOA layers must be "
            "executed in total before an optimal cut appears, and so is the hardware metric "
            "that does not depend on gate timings. Logarithmic axis; lower is better.")


def fig15_speedup_bars(run: Run, outdir: str):
    """How many times longer each baseline takes, per instance."""
    t99 = run.pivot("tts99")
    tlay = run.pivot("tts_layers")
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, tab, name in ((axs[0], t99, r"$\mathrm{TTS}_{99}$"),
                          (axs[1], tlay, r"$p/P_{\mathrm{opt}}$")):
        meds, los, his, cols = [], [], [], []
        for m in BASELINES:
            r = (tab[m] / tab[SIQAOA]).replace([np.inf, -np.inf], np.nan).dropna()
            boot = np.median(r.to_numpy()[np.random.default_rng(7).integers(
                0, r.size, size=(4000, r.size))], axis=1)
            meds.append(np.median(r))
            los.append(np.percentile(boot, 2.5))
            his.append(np.percentile(boot, 97.5))
            cols.append(style_of(m).colour)
        x = np.arange(len(BASELINES))
        ax.bar(x, meds, color=cols, alpha=0.75, edgecolor="k", linewidth=0.5)
        ax.errorbar(x, meds, yerr=[np.array(meds) - los, np.array(his) - np.array(meds)],
                    fmt="none", ecolor="k", capsize=3, lw=0.9)
        ax.axhline(1.0, color="#d62728", lw=1.6)
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels([label_of(m) for m in BASELINES], rotation=30, ha="right",
                           fontsize=8)
        ax.set_ylabel(f"median {name} baseline / siQAOA")
        ax.set_xlabel("baseline method")
        ax.set_title(f"Speed-up factor in {name}")
        for xi, v in zip(x, meds):
            ax.text(xi, v * 1.12, f"{v:.1f}$\\times$", ha="center", fontsize=7.4)
    fig.suptitle("Times longer the baseline needs to reach the same 99% success level", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, outdir, "fig15_speedup_bars")
    plt.close(fig)
    return ("Time-to-solution speed-up factors",
            "Median over all tasks of the ratio baseline/siQAOA for the two time-to-solution "
            "metrics; error bars are bootstrap 95\\% confidence intervals of the median "
            "(4000 resamples). The red line at $1$ is parity, the axis is logarithmic, and "
            "the number above each bar is the median factor. Ratios are formed per instance "
            "before being summarised, so the factor is not an artefact of averaging.")


def fig16_pareto_time(run: Run, outdir: str):
    """Quality against the wall clock spent buying it."""
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for m in METHODS:
        d = run.sub(method=m)
        g = d.groupby(["n", "p"], observed=True).agg(
            ar=("ar", "mean"), sec=("seconds", "mean")).reset_index()
        kw = plot_kwargs(m, linestyle="none")
        ax.plot(g["sec"], g["ar"], **kw)
    ax.set_xscale("log")
    ax.set_xlabel("mean wall-clock seconds per task")
    ax.set_ylabel(r"mean approximation ratio $\alpha$")
    ax.set_title("Quality against classical cost; each marker is one $(n,p)$ cell")
    ax.legend(ncol=2, fontsize=7.6, loc="lower right")
    fig.tight_layout()
    save_figure(fig, outdir, "fig16_pareto_time")
    plt.close(fig)
    return ("Quality against classical cost",
            "Each marker is one of the 16 $(n,p)$ cells: mean wall-clock seconds on the "
            "abscissa (logarithmic), mean approximation ratio on the ordinate. Up and to the "
            "left is better. The red siQAOA markers sit above the black COBYLA markers and "
            "to their left, i.e. higher quality for less classical time.")


# ======================================================================
#  C.  Circuit evaluations
# ======================================================================
def fig17_ttscalls_vs_depth(run: Run, outdir: str):
    """Total circuit evaluations to solution."""
    fig, axs = _panel_grid(2, 2, sharex=True)
    for ax, n in zip(axs.ravel(), run.nodes):
        for m in METHODS:
            d = run.sub(method=m, n=n)
            d = d[np.isfinite(d["tts_calls"])]
            g = d.groupby("p", observed=True)["tts_calls"].median().reset_index()
            ax.semilogy(g["p"], g["tts_calls"], **plot_kwargs(m))
        _tag(ax, f"$n={n}$")
        ax.set_xticks(run.depths)
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "QAOA depth $p$ (layers)", r"median circuit evaluations to solution")
    fig.suptitle("Total circuits executed before an optimal cut is seen, "
                 "with 99% confidence", y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig17_ttscalls_vs_depth")
    plt.close(fig)
    return ("Circuit evaluations to solution",
            "Median $\\mathrm{calls}_{99}$, the number of circuit evaluations the whole "
            "protocol spends before an optimal cut appears with 99\\% confidence. It charges "
            "each method for what it actually used: the one-shot rules for their 32 draws "
            "plus their share of calibration, siQAOA for its 256 adaptive draws plus the "
            "same calibration share, and COBYLA for the entire warm-start ladder as well as "
            "the final optimisation. Logarithmic axis; lower is better.")


def fig18_evals_breakdown(run: Run, outdir: str):
    """Where the evaluation budget goes, before any repetition accounting."""
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
    ax = axs[0]
    extra = run.extra
    # two comparable components per method: what is paid before the schedules
    # are drawn (shared calibration, or the warm-start ladder) and what is paid
    # to produce the schedule itself (the draws, or the optimiser's own calls)
    labels, setup, work, cols = [], [], [], []
    for m in METHODS:
        d = run.sub(method=m)
        if m == COBYLA:
            a = float((d["cum_evals"] - d["n_evals"]).mean())
            b = float(d["n_evals"].mean())
        elif extra is not None and (extra["method"] == m).any():
            e = extra[extra["method"] == m]
            a = float(np.nanmean(e["calibration_evals_amortised"]))
            b = float(np.nanmean(e["sample_evals"]))
        else:
            a, b = 0.0, float(d["n_evals"].mean())
        labels.append(label_of(m))
        setup.append(a)
        work.append(b)
        cols.append(style_of(m).colour)
    x = np.arange(len(METHODS))
    ax.bar(x, setup, color="0.78", edgecolor="k", lw=0.4,
           label="shared calibration / warm-start ladder")
    ax.bar(x, work, bottom=setup, color=cols, edgecolor="k", lw=0.4,
           label="schedule draws / optimiser calls")
    for xi, (a, b) in enumerate(zip(setup, work)):
        ax.text(xi, (a + b) * 1.12, f"{a + b:.0f}", ha="center", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("circuit evaluations per task")
    ax.set_xlabel("method")
    ax.set_yscale("log")
    ax.set_ylim(10, max(np.array(setup) + np.array(work)) * 3.0)
    ax.set_title("Evaluation budget actually spent")
    ax.legend(fontsize=7.0, loc="upper left")

    ax = axs[1]
    for m in METHODS:
        d = run.sub(method=m)
        ev = np.asarray(_evals(d), float)
        ax.plot([np.median(ev)], [d["ar"].mean()], **plot_kwargs(m, linestyle="none"))
    ax.set_xscale("log")
    ax.set_xlabel("median circuit evaluations spent per task")
    ax.set_ylabel(r"mean approximation ratio $\alpha$")
    ax.set_title("Quality bought per evaluation")
    ax.legend(ncol=2, fontsize=7.2, loc="lower right")
    fig.tight_layout()
    save_figure(fig, outdir, "fig18_evals_breakdown")
    plt.close(fig)
    return ("Evaluation budget and what it buys",
            "Left: the circuit evaluations each method spends on one task, split into what "
            "is paid before any schedule is produced -- the shared calibration pass, "
            "amortised over the 30 instances of a cell, or COBYLA's warm-start "
            "interpolation ladder -- and what is paid to produce the schedule itself, the "
            "draws or the optimiser's own calls; logarithmic axis, totals printed above the "
            "bars. Right: the same budgets against the mean approximation ratio they buy. "
            "siQAOA sits an order of magnitude to the left of COBYLA and above it, and a "
            "factor 3.3 to the right of the one-shot rules.")


def _trace_grid(run: Run, n=None, p=None, grid=None):
    """COBYLA's best-so-far curve, averaged over instances on a common budget axis.

    Each instance's step function is evaluated on ``grid`` and the curves are
    averaged.  The abscissa is total circuits spent, so the ladder cost that
    precedes the final-depth optimisation is added as an offset: a curve that
    starts at 1300 evaluations started there because the ladder had already
    cost that much.
    """
    tr = run.trace
    if tr is None:
        return None, None
    sel = tr
    if n is not None:
        sel = sel[sel["n"] == n]
    if p is not None:
        sel = sel[sel["p"] == p]
    if sel.empty:
        return None, None
    flat = run.sub(method=COBYLA, n=n, p=p)
    offset = (flat.set_index("instance_name")["cum_evals"]
              - flat.set_index("instance_name")["n_evals"]).to_dict()
    if grid is None:
        hi = float(flat["cum_evals"].max())
        grid = np.unique(np.round(np.logspace(0, np.log10(max(hi, 10)), 240)))
    curves = []
    for name, g in sel.groupby("instance_name", observed=True):
        g = g.sort_values("n_eval")
        x = g["n_eval"].to_numpy(float) + float(offset.get(name, 0.0))
        y = g["ar"].to_numpy(float)
        idx = np.searchsorted(x, grid, side="right") - 1
        c = np.where(idx >= 0, y[np.clip(idx, 0, y.size - 1)], np.nan)
        curves.append(c)
    curves = np.vstack(curves)
    # grid points before the first traced evaluation are empty for every
    # instance; trim them rather than averaging an all-NaN column
    keep = np.isfinite(curves).any(axis=0)
    return grid[keep], curves[:, keep]


def fig19_cobyla_convergence(run: Run, outdir: str):
    """What COBYLA buys with each extra circuit, against siQAOA's single point."""
    n = max(run.nodes)
    fig, axs = _panel_grid(2, 2, w=3.6)
    for ax, p in zip(axs.ravel(), run.depths):
        grid, curves = _trace_grid(run, n=n, p=p)
        flat = run.sub(method=COBYLA, n=n, p=p)
        off = float((flat["cum_evals"] - flat["n_evals"]).median())
        if grid is not None:
            mean = np.nanmean(curves, axis=0)
            lo = np.nanpercentile(curves, 25, axis=0)
            hi = np.nanpercentile(curves, 75, axis=0)
            start = float(mean[np.isfinite(mean)][0])
            # the ladder is real cost with no recorded trace: show it as the
            # flat stretch it is, so the axis is the protocol's whole spend
            ax.plot([1, off], [start, start], color="k", ls=":", lw=1.3, zorder=8)
            ax.annotate("warm-start ladder, %d circuits" % round(off),
                        (0.42 * off, start), fontsize=6.8, ha="center",
                        va="top", color="0.25",
                        xytext=(0, -3), textcoords="offset points")
            ax.plot(grid, mean, color="k", ls="--", lw=2.0, zorder=9)
            ax.fill_between(grid, lo, hi, color="k", alpha=0.12, lw=0)
        for m in METHODS:
            if m == COBYLA:
                continue
            d = run.sub(method=m, n=n, p=p)
            ax.plot([d["n_evals"].median()], [d["ar"].mean()],
                    **plot_kwargs(m, linestyle="none"))
        d = run.sub(method=SIQAOA, n=n, p=p)
        ax.axhline(d["ar"].mean(), color="#d62728", lw=1.0, ls=":", zorder=4)
        ax.set_xscale("log")
        ax.set_xlim(20, float(flat["cum_evals"].max()) * 1.6)
        _tag(ax, f"$n={n}$, $p={p}$")
    _legend(fig, ncol=5, y=-0.03)
    _labels(fig, "circuit evaluations spent, cumulative (log scale)",
            r"mean approximation ratio $\alpha$")
    fig.suptitle(f"Optimiser convergence against one-shot and adaptive sampling, $n={n}$",
                 y=1.0)
    fig.tight_layout(rect=(0.03, 0.135, 1, 0.985))
    save_figure(fig, outdir, "fig19_cobyla_convergence")
    plt.close(fig)
    return ("Optimiser convergence against sampling",
            "The black dashed curve is COBYLA's mean best-so-far approximation ratio as a "
            "function of the cumulative circuits it has spent, at the largest problem size "
            "and each of the four depths; the grey band is the interquartile range over the "
            "90 instances of the cell. The dotted black stretch to its left is the "
            "interpolation ladder that warm starts the optimiser: real circuits, spent "
            "before the first traced evaluation, and growing by 100 per extra layer. The "
            "markers place each sampling method at the evaluations it spent and the quality "
            "it reached, and the dotted red line is siQAOA's level. The black curve ends "
            "below the red line in every panel: inside the budget this study gave it, the "
            "optimiser does not reach siQAOA's mean quality at any depth.")


def fig20_cost_to_match(run: Run, outdir: str):
    """How many circuits COBYLA needs to catch siQAOA, instance by instance."""
    tr = run.trace
    fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.8))
    if tr is None:
        for ax in axs:
            ax.text(0.5, 0.5, "trace cache missing", ha="center")
        fig.tight_layout()
        save_figure(fig, outdir, "fig20_cost_to_match")
        plt.close(fig)
        return ("Cost for the optimiser to match siQAOA", "trace cache missing")

    siq = run.sub(method=SIQAOA).set_index(["instance_name", "p"])["ar"]
    cob = run.sub(method=COBYLA).set_index(["instance_name", "p"])
    need, censored, sizes, ratios = [], 0, [], []
    for (name, p), g in tr.groupby(["instance_name", "p"], observed=True):
        if (name, p) not in siq.index or (name, p) not in cob.index:
            continue
        target = float(siq.loc[(name, p)])
        row = cob.loc[(name, p)]
        off = float(row["cum_evals"]) - float(row["n_evals"])
        g = g.sort_values("n_eval")
        hit = g[g["ar"] >= target]
        total_budget = float(row["cum_evals"])
        siq_ev = float(run.sub(method=SIQAOA).set_index(["instance_name", "p"])
                       .loc[(name, p), "n_evals"])
        if hit.empty:
            censored += 1
            need.append(np.nan)
            ratios.append(np.nan)
        else:
            v = float(hit["n_eval"].iloc[0]) + off
            need.append(v)
            ratios.append(v / siq_ev)
        sizes.append((int(row["n"]), int(p), total_budget))
    need = np.asarray(need, float)
    ratios = np.asarray(ratios, float)
    ok = np.isfinite(need)

    ax = axs[0]
    x = np.sort(need[ok])
    y = np.arange(1, x.size + 1) / need.size
    med_siq = float(run.sub(method=SIQAOA)["n_evals"].median())
    ax.step(x, y, where="post", color="k", lw=1.8, ls="--", label="COBYLA catch-up cost")
    ax.axvline(med_siq, color="#d62728", lw=1.8, label="siQAOA's own spend")
    ax.axhline(ok.mean(), color="0.5", lw=0.8, ls=":")
    ax.text(x.max() * 0.95, ok.mean() + 0.015, f"caught up on {ok.mean():.1%} of tasks",
            fontsize=7.4, ha="right", color="0.3")
    ax.set_xscale("log")
    ax.set_xlim(med_siq / 2.2, x.max() * 1.6)
    ax.set_ylim(0, max(0.25, ok.mean() * 1.45))
    ax.set_xlabel("circuit evaluations COBYLA needs\nto reach siQAOA's quality")
    ax.set_ylabel("fraction of all 1440 tasks")
    ax.set_title("Catch-up cost; on %.1f%% of tasks\nCOBYLA never caught up"
                 % (100 * (1 - ok.mean())), fontsize=9)
    ax.legend(loc="upper left", fontsize=7.4)

    ax = axs[1]
    r = ratios[np.isfinite(ratios)]
    ax.hist(r, bins=np.logspace(np.log10(max(r.min(), 1e-2)), np.log10(r.max()), 40),
            color="0.35", edgecolor="k", lw=0.4)
    ax.axvline(1.0, color="#d62728", lw=1.8, label="parity with siQAOA")
    ax.axvline(float(np.median(r)), color="#1f77b4", lw=1.6, ls="--",
               label=f"median {np.median(r):.1f}x")
    ax.set_xscale("log")
    ax.set_xlabel("COBYLA catch-up evaluations / siQAOA evaluations")
    ax.set_ylabel("number of tasks")
    ax.set_title("Cost ratio on the tasks where it did\ncatch up (%d of 1440)" % r.size,
                 fontsize=9)
    ax.legend(loc="upper left", fontsize=7.4)
    fig.suptitle("What it costs the optimiser to buy siQAOA's quality", y=1.01)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save_figure(fig, outdir, "fig20_cost_to_match")
    plt.close(fig)
    return ("Cost for the optimiser to match siQAOA",
            "Left: empirical CDF of the cumulative circuit evaluations COBYLA must spend "
            "before its best-so-far schedule is at least as good as the one siQAOA returned "
            "for the same instance and depth, read off the optimiser's own trace. The curve "
            "saturates well below 1 because on the remaining tasks COBYLA never catches up "
            "inside its budget -- the same statement as the siQAOA win rate against COBYLA "
            "in Table~\\ref{tab:paired}, since the maximum of the trace is COBYLA's final "
            "answer. The red line marks siQAOA's own spend. Right: on the tasks where the "
            "optimiser does catch up, what it had to spend relative to siQAOA, on a "
            "logarithmic axis.")


def fig21_bestofk(run: Run, outdir: str):
    """Quality as a function of how many schedules you are allowed to draw."""
    samples, siq = run.samples, run.siq
    fig, axs = _panel_grid(1, 2, w=4.3, h=4.1)
    for ax, (n, p) in zip(axs.ravel(), [(max(run.nodes), min(run.depths)),
                                        (max(run.nodes), max(run.depths))]):
        if samples is not None:
            s = samples[(samples["n"] == n) & (samples["p"] == p)]
            for m in RULES:
                sm = s[s["method"] == m]
                if sm.empty:
                    continue
                piv = sm.pivot_table(index="instance_name", columns="k", values="ar")
                run_max = np.maximum.accumulate(piv.to_numpy(float), axis=1)
                ks = np.arange(1, run_max.shape[1] + 1)
                ax.plot(ks, run_max.mean(axis=0),
                        **plot_kwargs(m, marker="", ms=0, lw=1.3))
        if siq is not None:
            s = siq[(siq["n"] == n) & (siq["p"] == p)]
            piv = s.pivot_table(index="instance_name", columns="k", values="ar")
            run_max = np.maximum.accumulate(piv.to_numpy(float), axis=1)
            ks = np.arange(1, run_max.shape[1] + 1)
            ax.plot(ks, run_max.mean(axis=0), **plot_kwargs(SIQAOA, marker="", ms=0))
            ax.axvline(32, color="0.4", lw=0.8, ls=":")
            ax.text(33, run_max.mean(axis=0)[0], "equal-budget\ncut (32 draws)",
                    fontsize=7.2, color="0.3")
        cob = run.sub(method=COBYLA, n=n, p=p)["ar"].mean()
        ax.axhline(cob, color="k", ls="--", lw=1.6)
        ax.text(1.1, cob + 0.002, "COBYLA", fontsize=7.4)
        ax.set_xscale("log")
        ax.set_xlabel("schedules drawn, $k$")
        _tag(ax, f"$n={n}$, $p={p}$")
    axs[0, 0].set_ylabel(r"mean best-of-$k$ approximation ratio")
    _legend(fig)
    fig.suptitle("Value of each additional schedule draw", y=1.0)
    fig.tight_layout(rect=(0, 0.20, 1, 0.97))
    save_figure(fig, outdir, "fig21_bestofk")
    plt.close(fig)
    return ("Value of each additional draw",
            "Mean approximation ratio of the best of the first $k$ schedules a method draws, "
            "against $k$ on a logarithmic axis, at the largest size and the shallowest and "
            "deepest settings. The one-shot rules draw 32 schedules from a fixed prior and "
            "flatten out; siQAOA re-centres its prior after the first stage, so its curve "
            "keeps rising. The dotted vertical line at $k=32$ is the equal-budget comparison: "
            "even truncated to the rules' own budget siQAOA is ahead.")


def fig22_sample_violin(run: Run, outdir: str):
    """The raw draw distribution, not just the best draw."""
    samples, siq = run.samples, run.siq
    n, p = max(run.nodes), max(run.depths)
    fig, ax = plt.subplots(figsize=(7.8, 4.0))
    data, cols, labels = [], [], []
    for m in RULES:
        if samples is None:
            continue
        s = samples[(samples["method"] == m) & (samples["n"] == n) & (samples["p"] == p)]
        if s.empty:
            continue
        data.append(s["ar"].to_numpy(float))
        cols.append(style_of(m).colour)
        labels.append(label_of(m))
    if siq is not None:
        s = siq[(siq["n"] == n) & (siq["p"] == p)]
        data.append(s["ar"].to_numpy(float))
        cols.append(style_of(SIQAOA).colour)
        labels.append(label_of(SIQAOA))
    parts = ax.violinplot(data, showextrema=False, widths=0.85)
    for body, c in zip(parts["bodies"], cols):
        body.set_facecolor(c)
        body.set_alpha(0.55)
        body.set_edgecolor(c)
    for i, d in enumerate(data, start=1):
        ax.plot([i], [np.median(d)], marker="_", color="k", ms=14, lw=2)
    cob = run.sub(method=COBYLA, n=n, p=p)["ar"].mean()
    ax.axhline(cob, color="k", ls="--", lw=1.6, label="COBYLA mean")
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.set_xlabel("sampling method")
    ax.set_ylabel(r"approximation ratio of an individual draw")
    ax.set_title(f"Distribution of every schedule drawn, $n={n}$, $p={p}$ "
                 "(all 30 instances $\\times$ all ensembles pooled)")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    save_figure(fig, outdir, "fig22_sample_violin")
    plt.close(fig)
    return ("Distribution of individual draws",
            "Every schedule drawn at the largest size and deepest setting, pooled over all "
            "instances and ensembles, as a violin per method; the black tick is the median "
            "and the dashed line COBYLA's mean. This is the raw prior quality before the "
            "best draw is selected, and it shows why siQAOA's advantage is not just luck in "
            "the maximum: its whole distribution is shifted upward.")


def fig23_evalreduction_bars(run: Run, outdir: str):
    """Evaluation-count reduction, the companion of the time speed-up."""
    tab = run.pivot("tts_calls")
    fig, ax = plt.subplots(figsize=(7.0, 4.0))
    meds, los, his, cols = [], [], [], []
    rng = np.random.default_rng(11)
    for m in BASELINES:
        r = (tab[m] / tab[SIQAOA]).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        boot = np.median(r[rng.integers(0, r.size, size=(4000, r.size))], axis=1)
        meds.append(float(np.median(r)))
        los.append(float(np.percentile(boot, 2.5)))
        his.append(float(np.percentile(boot, 97.5)))
        cols.append(style_of(m).colour)
    x = np.arange(len(BASELINES))
    ax.bar(x, meds, color=cols, alpha=0.78, edgecolor="k", lw=0.5)
    ax.errorbar(x, meds, yerr=[np.array(meds) - los, np.array(his) - np.array(meds)],
                fmt="none", ecolor="k", capsize=3, lw=0.9)
    ax.axhline(1.0, color="#d62728", lw=1.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([label_of(m) for m in BASELINES], rotation=28, ha="right", fontsize=8.4)
    ax.set_xlabel("baseline method")
    ax.set_ylabel(r"median $\mathrm{calls}_{99}$ baseline / siQAOA")
    ax.set_title("Circuit evaluations saved by siQAOA at equal 99% success")
    for xi, v in zip(x, meds):
        ax.text(xi, v * 1.1, f"{v:.1f}$\\times$", ha="center", fontsize=7.6)
    fig.tight_layout()
    save_figure(fig, outdir, "fig23_evalreduction_bars")
    plt.close(fig)
    return ("Circuit evaluations saved",
            "Median over all tasks of the ratio $\\mathrm{calls}_{99}^{\\mathrm{baseline}}/"
            "\\mathrm{calls}_{99}^{\\mathrm{siQAOA}}$, with bootstrap 95\\% confidence "
            "intervals of the median. Ratios are formed per instance, so a bar of $k$ means "
            "the typical instance costs the baseline $k$ times as many circuit executions as "
            "siQAOA to reach the same 99\\% confidence of having seen an optimal cut.")


def fig24_calls_ecdf(run: Run, outdir: str):
    """The whole distribution of evaluation cost, not just its median."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    for m in METHODS:
        v = run.sub(method=m)["tts_calls"].to_numpy(float)
        finite = np.isfinite(v)
        x = np.sort(v[finite])
        y = np.arange(1, x.size + 1) / v.size
        ax.step(x, y, where="post", **plot_kwargs(m, marker="", ms=0))
    ax.set_xscale("log")
    ax.set_xlabel(r"circuit evaluations to solution, $\mathrm{calls}_{99}$")
    ax.set_ylabel("fraction of the 1440 tasks solved within the abscissa")
    ax.set_title("Cost distribution; a curve ending below 1 means unsolved tasks")
    ax.legend(ncol=2, fontsize=7.6, loc="lower right")
    ax.set_ylim(0, 1.0)
    fig.tight_layout()
    save_figure(fig, outdir, "fig24_calls_ecdf")
    plt.close(fig)
    return ("Distribution of the evaluation cost",
            "Empirical CDF of $\\mathrm{calls}_{99}$ per method over all 1440 tasks, on a "
            "logarithmic cost axis. A curve that is further left solves more tasks for fewer "
            "circuits; a curve that stops below $1.0$ leaves that fraction of tasks with an "
            "infinite cost, i.e. an optimal cut was never reached with the schedule the "
            "method produced.")


def fig25_efficiency_frontier(run: Run, outdir: str):
    """Quality per circuit: the two axes the paper actually argues about."""
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for m in METHODS:
        d = run.sub(method=m)
        g = d.groupby(["n", "p"], observed=True).apply(
            lambda x: pd.Series(dict(
                ar=x["ar"].mean(),
                calls=np.nanmedian(np.where(x["method"] == COBYLA,
                                            x["cum_evals"], x["n_evals"])))),
            include_groups=False).reset_index()
        # the marker grows with n, so the four sizes are distinguishable inside
        # each method's cluster without sixteen unreadable labels
        for _, r in g.iterrows():
            ax.plot([r["calls"]], [r["ar"]],
                    **plot_kwargs(m, linestyle="none",
                                  markersize=style_of(m).ms * (0.65 + 0.06 * r["n"])))
    ax.set_xscale("log")
    ax.set_xlabel("circuit evaluations spent per task (median, log scale)")
    ax.set_ylabel(r"mean approximation ratio $\alpha$")
    ax.set_title("Quality bought per circuit evaluation; marker size grows with $n$")
    handles = [Line2D([], [], **{k: v for k, v in plot_kwargs(m, linestyle="none").items()
                                 if k != "zorder"}) for m in METHODS]
    ax.legend(handles, [label_of(m) for m in METHODS], ncol=2, fontsize=7.4,
              loc="lower left")
    fig.tight_layout()
    save_figure(fig, outdir, "fig25_efficiency_frontier")
    plt.close(fig)
    return ("Quality per circuit evaluation",
            "One marker per $(n,p)$ cell, its size growing with $n$: the median circuit "
            "evaluations the method spends producing a schedule against the mean quality of "
            "that schedule. Unlike "
            "Fig.~\\ref{fig:ttscalls} this axis carries no repetition factor, so it isolates "
            "the cost of \\emph{finding} the angles. siQAOA occupies the upper-left region: "
            "an order of magnitude fewer circuits than COBYLA for a higher approximation "
            "ratio.")


def fig26_popt_samples(run: Run, outdir: str):
    """siQAOA's adaptive search, seen through the draws themselves."""
    siq = run.siq
    fig, axs = _panel_grid(1, 2, w=4.3, h=3.4)
    ax = axs[0, 0]
    if siq is not None:
        n, p = max(run.nodes), max(run.depths)
        s = siq[(siq["n"] == n) & (siq["p"] == p)]
        piv = s.pivot_table(index="instance_name", columns="k", values="ar")
        arr = piv.to_numpy(float)
        ks = np.arange(1, arr.shape[1] + 1)
        ax.plot(ks, np.nanmean(arr, axis=0), color="#d62728", lw=1.4)
        ax.fill_between(ks, np.nanpercentile(arr, 25, axis=0),
                        np.nanpercentile(arr, 75, axis=0), color="#d62728", alpha=0.18, lw=0)
        half = arr.shape[1] // 2
        ax.axvline(half, color="0.3", ls=":", lw=1.0)
        # axes coordinates: a data-coordinate label outside the visible range
        # would be pulled into the saved bounding box and blow up the figure
        ax.text(0.52, 0.06, "stage 2 begins", fontsize=7.4, color="0.3",
                transform=ax.transAxes)
        ax.set_xlabel("draw index $k$ (in the order drawn)")
        ax.set_ylabel(r"approximation ratio of draw $k$")
        _tag(ax, f"siQAOA draw quality, $n={n}$, $p={p}$")
    ax = axs[0, 1]
    for m in METHODS:
        v = run.sub(method=m)["p_opt"].to_numpy(float)
        x = np.sort(v)
        y = np.arange(1, x.size + 1) / x.size
        ax.step(x, y, where="post", **plot_kwargs(m, marker="", ms=0))
    ax.set_xlabel(r"optimal-state probability $P_{\mathrm{opt}}$")
    ax.set_ylabel("fraction of tasks at or below")
    _tag(ax, "Distribution of $P_{\\mathrm{opt}}$ over all tasks")
    _legend(fig)
    fig.suptitle("Where siQAOA's advantage comes from: the second stage", y=1.0)
    fig.tight_layout(rect=(0, 0.21, 1, 0.94))
    save_figure(fig, outdir, "fig26_popt_samples")
    plt.close(fig)
    return ("The adaptive second stage",
            "Left: the approximation ratio of siQAOA's draws in the order they were drawn, "
            "averaged over the instances of the largest and deepest cell, with the "
            "interquartile band; the dotted line marks where the sampler re-centres its "
            "prior on the elite fraction of stage one. The level shift there is the "
            "mechanism behind every other figure. Right: distribution of "
            "$P_{\\mathrm{opt}}$ over all tasks, the quantity that converts schedule quality "
            "into device repetitions.")


def fig27_delta_by_cell(run: Run, outdir: str):
    """Where in the (n, p) grid the advantage is largest."""
    t = run.pivot("ar")
    best_rule = t[list(RULES)].max(axis=1)
    cells = sorted({(n, p) for _, n, p, _ in t.index})
    d_rule, d_cob = [], []
    for n, p in cells:
        sel = (t.index.get_level_values("n") == n) & (t.index.get_level_values("p") == p)
        d_rule.append(float(np.median(t[SIQAOA][sel] - best_rule[sel])))
        d_cob.append(float(np.median(t[SIQAOA][sel] - t[COBYLA][sel])))
    ns = sorted({n for n, _ in cells})
    ps = sorted({p for _, p in cells})
    fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.5))
    for ax, vals, name in ((axs[0], d_rule, "best one-shot rule"),
                           (axs[1], d_cob, "COBYLA")):
        M = np.full((len(ns), len(ps)), np.nan)
        for (n, p), v in zip(cells, vals):
            M[ns.index(n), ps.index(p)] = v
        lim = np.nanmax(np.abs(np.concatenate([d_rule, d_cob])))
        im = ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(ps)))
        ax.set_xticklabels(ps)
        ax.set_yticks(range(len(ns)))
        ax.set_yticklabels(ns)
        ax.set_xlabel("QAOA depth $p$ (layers)")
        ax.set_ylabel("problem size $n$ (qubits)")
        ax.set_title(f"siQAOA $-$ {name}")
        for i in range(len(ns)):
            for j in range(len(ps)):
                ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7.4)
        fig.colorbar(im, ax=ax, label=r"median $\Delta\alpha$", pad=0.02)
    fig.suptitle("Median paired quality advantage, cell by cell", y=1.02)
    fig.tight_layout()
    save_figure(fig, outdir, "fig27_delta_by_cell")
    plt.close(fig)
    return ("Median advantage across the grid",
            "Median paired quality advantage of siQAOA over, left, the best one-shot rule on "
            "each individual instance (a deliberately hard comparison: the best rule is "
            "chosen per instance with hindsight) and, right, the COBYLA reference. Red is a "
            "siQAOA advantage, blue a deficit; the numbers are the medians themselves. The "
            "advantage over COBYLA is largest at shallow depth and small size, where the "
            "optimiser's ladder has had the fewest layers to refine.")


def fig28_summary_panel(run: Run, outdir: str):
    """The three claims in one figure."""
    fig, axs = plt.subplots(1, 3, figsize=(10.2, 3.4))
    t_t = run.pivot("tts99")
    t_c = run.pivot("tts_calls")
    ax = axs[0]
    for m in METHODS:
        ax.barh(label_of(m), run.sub(method=m)["ar"].mean(),
                color=style_of(m).colour, alpha=0.8, edgecolor="k", lw=0.4)
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel(r"mean approximation ratio $\alpha$")
    ax.set_title("Quality")
    ax.tick_params(axis="y", labelsize=7.4)
    axs[0].invert_yaxis()
    for ax, tab, lab, name in ((axs[1], t_t, r"median $\mathrm{TTS}_{99}$ ratio",
                                "Runtime, baseline / siQAOA"),
                               (axs[2], t_c, r"median $\mathrm{calls}_{99}$ ratio",
                                "Circuit evaluations, baseline / siQAOA")):
        vals = [float(np.nanmedian((tab[m] / tab[SIQAOA])
                                   .replace([np.inf, -np.inf], np.nan))) for m in BASELINES]
        ax.barh([label_of(m) for m in BASELINES], vals,
                color=[style_of(m).colour for m in BASELINES], alpha=0.8,
                edgecolor="k", lw=0.4)
        ax.axvline(1.0, color="#d62728", lw=1.6)
        ax.set_xscale("log")
        ax.set_xlabel(lab)
        ax.set_title(name, fontsize=9.4)
        ax.tick_params(axis="y", labelsize=7.4)
        ax.invert_yaxis()
    fig.suptitle("The three claims, side by side; red line is parity with siQAOA", y=1.02)
    fig.tight_layout()
    save_figure(fig, outdir, "fig28_summary_panel")
    plt.close(fig)
    return ("Summary of the three claims",
            "Left: mean approximation ratio per method over all 1440 tasks. Centre and "
            "right: median per-instance ratio of the baseline's time to solution and circuit "
            "evaluations to siQAOA's, on logarithmic axes with parity marked in red. The "
            "figure is a compression of Figs.~1, 13 and 17 and carries no information they "
            "do not.")


# ======================================================================
ALL = [
    fig01_ar_vs_depth, fig02_ar_vs_size, fig03_ar_by_graph, fig04_gap_box,
    fig05_ar_ecdf, fig06_infidelity, fig07_popt_vs_depth, fig08_winrate_heatmap,
    fig09_scatter_pairs, fig10_worstcase, fig11_consistency,
    fig12_runtime_vs_depth, fig13_tts99_vs_depth, fig14_ttslayers_vs_depth,
    fig15_speedup_bars, fig16_pareto_time,
    fig17_ttscalls_vs_depth, fig18_evals_breakdown, fig19_cobyla_convergence,
    fig20_cost_to_match, fig21_bestofk, fig22_sample_violin,
    fig23_evalreduction_bars, fig24_calls_ecdf, fig25_efficiency_frontier,
    fig26_popt_samples, fig27_delta_by_cell, fig28_summary_panel,
]


def make_all(run: Run, outdir: str, only=None, verbose: bool = True) -> list:
    """Draw every figure; returns ``[(name, short, caption)]`` in document order."""
    use_style()
    os.makedirs(outdir, exist_ok=True)
    out = []
    for fn in ALL:
        name = fn.__name__
        if only and not any(k in name for k in only):
            continue
        short, caption = fn(run, outdir)
        out.append((name, short, caption))
        if verbose:
            print(f"[figures] {name}: {short}", flush=True)
    return out
