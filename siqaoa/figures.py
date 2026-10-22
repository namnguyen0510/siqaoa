"""
figures.py -- every figure that is built from the saved records.

Each figure is a function registered with :func:`figure`, taking the loaded
:class:`~siqaoa.figdata.Results`, an output directory and an options dict, and
returning the paths it wrote.  ``make_plots.py --list`` prints the registry.

Groups
------
    schedule    what the angles look like: profiles, trends, the time axis
    compare     method against method: rankings, heat maps, win rates, ECDFs
    protocol    Sampling against Optimised: cost, convergence, the Pareto front
    sampler     the draws themselves: endpoint search, budget, spread
    instance    the problem and its calibration

The figures ported from the prototype notebooks and ``_dcode_`` keep their
original question, and are marked ``[old]`` in their description so the two sets
can be told apart.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

from .figdata import bootstrap_ci
from .figstyle import (AXIS, CMAP_AR, CMAP_CONTEXT, CMAP_DIVERGING, GRID, HALO,
                       INK, INK2, MUTED, SERIES, SURFACE, clean_legend,
                       depth_ramp, family_colour, method_style, nice_grid,
                       savefig)

__all__ = ["FIGURES", "figure", "Figure", "render"]


@dataclass
class Figure:
    name: str
    group: str
    description: str
    fn: object
    needs_engine: bool = False


FIGURES: dict[str, Figure] = {}


def figure(name: str, group: str, description: str, needs_engine: bool = False):
    def deco(fn):
        FIGURES[name] = Figure(name, group, description, fn, needs_engine)
        return fn
    return deco


def render(name: str, res, out: str, opts: dict) -> list:
    import matplotlib.pyplot as plt

    spec = FIGURES[name]
    paths = spec.fn(res, out, opts) or []
    plt.close("all")
    return [p for p in paths if p]


# ---------------------------------------------------------------- helpers
def _path(out: str, stem: str, opts: dict) -> str:
    return os.path.join(out, f"{stem}.{opts.get('format', 'pdf')}")


def _deepest(res) -> int:
    return max(res.depths)


def _fig(nrows=1, ncols=1, w=5.2, h=3.8, **kw):
    import matplotlib.pyplot as plt
    return plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False, **kw)


def _finish(fig, title: str, header: float = None) -> None:
    """Lay out, then reserve a header strip in inches for the title.

    ``tight_layout`` does not reserve room for a left-aligned suptitle, so on a
    multi-panel figure the title lands on the first panel -- and on the column
    titles above it.  The strip has to clear both, so it is measured in inches
    and only then converted to a fraction, which keeps the gap the same whatever
    the figure height.
    """
    fig.tight_layout()
    h = max(fig.get_figheight(), 1e-6)
    if header is None:
        header = float(np.clip(0.42 + 0.035 * h, 0.48, 0.90))
    fig.subplots_adjust(top=1.0 - header / h)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11,
                 y=1.0 - 0.10 / h, va="top")


def _deepest(res) -> int:
    return max(res.depths)


def _short(m: str, width: int = 18) -> str:
    return m if len(m) <= width else m[:width - 1] + "…"


def _box(ax, data, positions, colour, width=0.62, alpha=0.55):
    """A box plot in the house style: thin marks, filled, fliers recessive."""
    bp = ax.boxplot(data, positions=positions, widths=width, patch_artist=True,
                    showfliers=True, manage_ticks=False,
                    medianprops=dict(color=INK, lw=1.4),
                    whiskerprops=dict(color=AXIS, lw=0.9),
                    capprops=dict(color=AXIS, lw=0.9),
                    flierprops=dict(marker=".", ms=3, mfc=MUTED, mec="none", alpha=0.6))
    for patch in bp["boxes"]:
        patch.set_facecolor(colour)
        patch.set_alpha(alpha)
        patch.set_edgecolor(AXIS)
        patch.set_linewidth(0.8)
    return bp


def _trend_band(ax, x, series, colour, label=None, seed=0):
    """Mean trend with a 95% bootstrap CI band."""
    pts, los, his = [], [], []
    for col in series:
        m, lo, hi = bootstrap_ci(col, seed=seed)
        pts.append(m); los.append(lo); his.append(hi)
    ax.fill_between(x, los, his, color=colour, alpha=0.18, lw=0, zorder=2)
    ax.plot(x, pts, color=colour, lw=2.0, zorder=3, label=label, path_effects=HALO)
    return np.asarray(pts)


def _angle_matrix(res, method, graph_type, n, p, canonical: bool = True):
    """``(G, B)`` of shape (instances, p) for one cell and method.

    ``canonical`` folds each schedule into the symmetry-canonical domain first.
    Without it, a per-layer box plot over instances is close to meaningless on
    unweighted graphs: gamma has period pi there, so two instances whose
    schedules are physically identical can be recorded pi apart and the box
    spans the gap between two symmetric copies rather than any real spread.
    The fold is exact for the output distribution and for p_opt.
    """
    rows = res.angles(method, graph_type, n, p)
    if not rows:
        return None, None
    if canonical:
        from .engine import canonical_angles

        folded = []
        for g, b, rec in rows:
            inst = res.instance_obj(graph_type, n, int(rec.get("instance", 0)))
            folded.append(canonical_angles(inst, g, b) if inst is not None else (g, b))
        return (np.array([g for g, _ in folded]), np.array([b for _, b in folded]))
    return (np.array([g for g, _, _ in rows]), np.array([b for _, b, _ in rows]))


@figure("gamma_beta_trend", "schedule",
        "[old] gamma and beta against layer index: box per layer, mean trend, 95% CI")
def fig_gamma_beta_trend(res, out, opts):
    """The Task-1 question of the old brief, one figure per angle.

    x is the layer, y is the angle; one box per layer over the instances of the
    cell, with the mean trend and its 95% bootstrap CI over the top.  Columns
    are depths, so "what happens as the number of layers grows" is read left to
    right.
    """
    import matplotlib.pyplot as plt

    method = opts.get("trend_method", "COBYLA")
    if method not in set(res.df.method):
        method = res.sampling_methods[0]
    depths, types = res.depths, res.graph_types
    n = opts.get("trend_n") or max(res.sizes)
    written = []

    for sym, idx in (("gamma", 0), ("beta", 1)):
        fig, axs = _fig(len(types), len(depths), w=3.6, h=2.9, sharey="row")
        any_data = False
        for i, gt in enumerate(types):
            for j, p in enumerate(depths):
                ax = axs[i][j]
                G, B = _angle_matrix(res, method, gt, n, p, opts.get("canonical", True))
                M = None if G is None else (G if idx == 0 else B)
                if M is None or M.size == 0:
                    ax.text(0.5, 0.5, "no data", ha="center", va="center",
                            transform=ax.transAxes, color=MUTED, fontsize=8)
                    ax.set_xticks([]); ax.set_yticks([])
                    continue
                any_data = True
                layers = np.arange(1, p + 1)
                _box(ax, [M[:, k] for k in range(p)], layers,
                     SERIES[0] if idx == 0 else SERIES[1])
                _trend_band(ax, layers, [M[:, k] for k in range(p)], INK)
                ax.set_xlim(0.4, p + 0.6)
                ax.set_xticks(layers if p <= 12 else layers[::max(1, p // 8)])
                nice_grid(ax, "y")
                if i == 0:
                    ax.set_title(f"p = {p}", fontsize=10)
                if j == 0:
                    ax.set_ylabel(f"$\\{sym}_l$   [{gt}]", fontsize=8.5)
                if i == len(types) - 1:
                    ax.set_xlabel("layer $l$")
        if not any_data:
            plt.close(fig)
            continue
        fold = "" if opts.get("canonical", True) else " (raw angles, unfolded)"
        _finish(fig, f"$\\{sym}_l$ against layer, {method} at n = {n}{fold}"
                     f"  (box: {res.config.get('n_instances', '?')} instances; "
                     f"line: mean with 95% bootstrap CI)")
        written.append(savefig(fig, _path(out, f"schedule_{sym}_trend", opts)))
    return written


@figure("gamma_beta_collapse", "schedule",
        "gamma and beta against normalised time, every depth overlaid: does the profile collapse?")
def fig_collapse(res, out, opts):
    """The same angles on t = l/p.

    If the schedule is a ramp in normalised time, the depths lie on top of each
    other here and separate in ``gamma_beta_trend``.  That is the whole anchored
    hypothesis in one picture, and it is the figure to look at first.
    """
    method = opts.get("trend_method", "COBYLA")
    if method not in set(res.df.method):
        method = res.sampling_methods[0]
    types = res.graph_types
    n = opts.get("trend_n") or max(res.sizes)
    cols = depth_ramp(len(res.depths))

    fig, axs = _fig(len(types), 2, w=4.4, h=2.9)
    for i, gt in enumerate(types):
        for j, (sym, idx) in enumerate((("gamma", 0), ("beta", 1))):
            ax = axs[i][j]
            for k, p in enumerate(res.depths):
                G, B = _angle_matrix(res, method, gt, n, p, opts.get("canonical", True))
                if G is None:
                    continue
                M = G if idx == 0 else B
                t = (np.arange(1, p + 1) - 0.5) / p
                med = np.median(M, axis=0)
                lo = np.percentile(M, 25, axis=0)
                hi = np.percentile(M, 75, axis=0)
                ax.fill_between(t, lo, hi, color=cols[k], alpha=0.16, lw=0)
                ax.plot(t, med, color=cols[k], lw=1.8, marker="o", ms=4,
                        mec=SURFACE, mew=0.8, label=f"p = {p}")
            ax.set_xlim(0, 1)
            nice_grid(ax)
            ax.set_xlabel("normalised time $t = (l-1/2)/p$")
            ax.set_ylabel(f"$\\{sym}$")
            if i == 0:
                ax.set_title(f"$\\{sym}$", fontsize=10)
            if j == 1:
                ax.text(1.0, 1.02, gt, transform=ax.transAxes, ha="right",
                        fontsize=8.5, color=INK2)
    clean_legend(axs[0][0], loc="best", ncol=2)
    _finish(fig, f"{method} at n = {n}: median schedule on normalised time "
                 f"(band: inter-quartile range over instances)")
    return [savefig(fig, _path(out, "schedule_collapse", opts))]


@figure("schedules", "schedule",
        "[old] the schedule each method produces, one panel per method")
def fig_schedules(res, out, opts):
    """Small multiples: with 17 methods this is the readable form, not 17 lines."""
    gt = opts.get("graph_type") or res.graph_types[0]
    n = opts.get("trend_n") or max(res.sizes)
    p = _deepest(res)
    methods = [m for m in res.methods if _angle_matrix(res, m, gt, n, p, opts.get("canonical", True))[0] is not None]
    if not methods:
        return []
    ncol = min(4, len(methods))
    nrow = math.ceil(len(methods) / ncol)
    fig, axs = _fig(nrow, ncol, w=3.1, h=2.5, sharex=True, sharey=True)
    ar = res.summary
    for k, m in enumerate(methods):
        ax = axs[k // ncol][k % ncol]
        G, B = _angle_matrix(res, m, gt, n, p, opts.get("canonical", True))
        layers = np.arange(1, p + 1)
        for M, col, lab in ((G, SERIES[0], r"$\gamma$"), (B, SERIES[1], r"$\beta$")):
            med = np.median(M, axis=0)
            ax.fill_between(layers, np.percentile(M, 25, axis=0),
                            np.percentile(M, 75, axis=0), color=col, alpha=0.18, lw=0)
            ax.plot(layers, med, color=col, lw=1.8, marker="o", ms=4,
                    mec=SURFACE, mew=0.8, label=lab)
        sel = ar[(ar.method == m) & (ar.graph_type == gt) & (ar.n == n) & (ar.p == p)]
        tag = "" if sel.empty else f"\nAR {float(sel.ar_median.iloc[0]):.4f}"
        ax.set_title(f"{_short(m)}{tag}", fontsize=8.5)
        nice_grid(ax)
        if k % ncol == 0:
            ax.set_ylabel("angle")
        if k // ncol == nrow - 1:
            ax.set_xlabel("layer $l$")
    for k in range(len(methods), nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    clean_legend(axs[0][0], loc="best")
    _finish(fig, f"Schedules at {gt}, n = {n}, p = {p} "
                 f"(median over instances; band: inter-quartile range)")
    return [savefig(fig, _path(out, "schedule_by_method", opts))]


@figure("staggered_time", "schedule",
        "[old] the LogINTERP staggered axis with the four anchors marked")
def fig_staggered(res, out, opts):
    """gamma_m at t = m/p and beta_m at t = (m-1)/p, the grid LogINTERP assumes.

    The open circles are the boundary values LogINTERP fixes, gamma(0) = 0 and
    beta(1) = 0; the filled squares are the two the anchored rules add.
    """
    gt = opts.get("graph_type") or res.graph_types[0]
    n = opts.get("trend_n") or max(res.sizes)
    method = opts.get("trend_method", "COBYLA")
    if method not in set(res.df.method):
        method = res.sampling_methods[0]
    cols = depth_ramp(len(res.depths))

    fig, axs = _fig(1, 2, w=5.0, h=3.6)
    for k, p in enumerate(res.depths):
        G, B = _angle_matrix(res, method, gt, n, p, opts.get("canonical", True))
        if G is None:
            continue
        g, b = np.median(G, axis=0), np.median(B, axis=0)
        tg = np.arange(1, p + 1) / p
        tb = np.arange(p) / p
        axs[0][0].plot(np.r_[0.0, tg], np.r_[0.0, g], color=cols[k], lw=1.6,
                       marker="o", ms=5, mec=SURFACE, mew=0.8, label=f"p = {p}")
        axs[0][1].plot(np.r_[tb, 1.0], np.r_[b, 0.0], color=cols[k], lw=1.6,
                       marker="o", ms=5, mec=SURFACE, mew=0.8)
    cal = res.anchors_of(gt, n, _deepest(res))
    axs[0][0].plot(0, 0, marker="o", ms=9, mfc=SURFACE, mec=INK, mew=1.4, ls="",
                   zorder=5, label=r"LogINTERP anchor $\gamma(0)=0$")
    axs[0][1].plot(1, 0, marker="o", ms=9, mfc=SURFACE, mec=INK, mew=1.4, ls="",
                   zorder=5, label=r"LogINTERP anchor $\beta(1)=0$")
    if cal:
        ge = cal["kappa_gamma"] * math.pi / float(res.df[(res.df.graph_type == gt)
                                                         & (res.df.n == n)].sigma_E.iloc[0])
        be = cal["kappa_beta"] * math.pi / 2
        axs[0][0].plot(1, ge, marker="s", ms=8, mfc=SERIES[0], mec=SURFACE, mew=1.2,
                       ls="", zorder=5, label=r"measured $\gamma(1)=\gamma_{end}$")
        axs[0][1].plot(0, be, marker="s", ms=8, mfc=SERIES[1], mec=SURFACE, mew=1.2,
                       ls="", zorder=5, label=r"measured $\beta(0)=\beta_{end}$")
    axs[0][0].set_title(r"$\gamma_m$ at $t = m/p$", fontsize=10)
    axs[0][1].set_title(r"$\beta_m$ at $t = (m-1)/p$", fontsize=10)
    for ax, sym in ((axs[0][0], "gamma"), (axs[0][1], "beta")):
        ax.set_xlabel("normalised time $t$")
        ax.set_ylabel(f"$\\{sym}$")
        ax.set_xlim(-0.03, 1.03)
        nice_grid(ax)
        clean_legend(ax, loc="best", fontsize=7.5)
    _finish(fig, f"{method}, {gt}, n = {n}: the staggered time axis "
                 f"(light to dark: increasing p)")
    return [savefig(fig, _path(out, "schedule_staggered_time", opts))]


# ============================================================================
#  compare
# ============================================================================
@figure("ranking", "compare",
        "ranked median AR per method, one panel per cell -- the primary comparison")
def fig_ranking(res, out, opts):
    """Ranked horizontal bars.

    With 17 methods, position beats colour: the reader compares bar ends, not
    hues, and no categorical palette has to stretch that far.  The whisker is
    the min-max over instances, so a short bar with a long whisker is visibly a
    different claim from a short bar with a short one.
    """
    s = res.summary
    cells = res.cells
    ncol = min(3, len(cells))
    nrow = math.ceil(len(cells) / ncol)
    fig, axs = _fig(nrow, ncol, w=4.3, h=0.28 * len(res.methods) + 1.4)
    for k, (gt, n, p) in enumerate(cells):
        ax = axs[k // ncol][k % ncol]
        sel = s[(s.graph_type == gt) & (s.n == n) & (s.p == p)].sort_values("ar_median")
        if sel.empty:
            ax.axis("off")
            continue
        y = np.arange(len(sel))
        colours = [family_colour(f) for f in sel.family]
        ax.barh(y, sel.ar_median, color=colours, height=0.68, zorder=3)
        ax.hlines(y, sel.ar_min, sel.ar_max, color=AXIS, lw=1.0, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels([_short(m) for m in sel.method], fontsize=7.5)
        lo = max(0.0, float(sel.ar_min.min()) - 0.01)
        ax.set_xlim(lo, 1.0)
        ax.set_title(f"{gt}  (n={n}, p={p})", fontsize=9)
        ax.set_xlabel("approximation ratio (median over instances)")
        nice_grid(ax, "x")
        for yi, v in zip(y, sel.ar_median):
            ax.text(v, yi, f" {v:.4f}", va="center", ha="left", fontsize=6.5, color=INK2)
    for k in range(len(cells), nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    from matplotlib.patches import Patch
    axs[0][0].legend(handles=[Patch(facecolor=family_colour(f), label=f)
                              for f in ("anchored", "baseline", "optimiser")],
                     loc="lower right", fontsize=7.5)
    _finish(fig, "Method ranking per cell (bar: median AR; whisker: min-max over instances)")
    return [savefig(fig, _path(out, "compare_ranking", opts))]


@figure("heatmap", "compare", "method x cell heat map of median AR, and of rank")
def fig_heatmap(res, out, opts):
    import matplotlib.pyplot as plt

    s = res.summary
    cells = res.cells
    methods = res.methods
    labels = [f"{gt.split('-')[0][:4]}\n({n},{p})" for gt, n, p in cells]

    M = np.full((len(methods), len(cells)), np.nan)
    for j, (gt, n, p) in enumerate(cells):
        sel = s[(s.graph_type == gt) & (s.n == n) & (s.p == p)]
        look = dict(zip(sel.method, sel.ar_median))
        for i, m in enumerate(methods):
            M[i, j] = look.get(m, np.nan)
    R = np.full_like(M, np.nan)
    for j in range(M.shape[1]):
        col = M[:, j]
        ok = ~np.isnan(col)
        order = np.argsort(np.argsort(-col[ok]))
        R[ok, j] = order + 1

    fig, axs = _fig(1, 2, w=0.52 * len(cells) + 3.4, h=0.3 * len(methods) + 1.6)
    for ax, D, cmap, title, fmt in (
            (axs[0][0], M, CMAP_AR, "median approximation ratio", "{:.3f}"),
            (axs[0][1], R, CMAP_CONTEXT, "rank within the cell (1 = best)", "{:.0f}")):
        im = ax.imshow(D, aspect="auto", cmap=cmap,
                       vmin=np.nanmin(D), vmax=np.nanmax(D))
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_yticks(range(len(methods)))
        ax.set_yticklabels([_short(m) for m in methods], fontsize=7.5)
        ax.set_title(title, fontsize=9.5)
        ax.grid(False)
        for i in range(D.shape[0]):
            for j in range(D.shape[1]):
                if np.isnan(D[i, j]):
                    continue
                rel = (D[i, j] - np.nanmin(D)) / (np.nanmax(D) - np.nanmin(D) + 1e-12)
                ax.text(j, i, fmt.format(D[i, j]), ha="center", va="center",
                        fontsize=5.6, color=SURFACE if rel > 0.62 else INK2)
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    _finish(fig, "Every method in every cell")
    return [savefig(fig, _path(out, "compare_heatmap", opts))]


@figure("depth_sweep", "compare",
        "[old] AR against depth, anchored family in colour and baselines recessive")
def fig_depth_sweep(res, out, opts):
    if len(res.depths) < 2:
        return []
    s = res.summary
    types = res.graph_types
    sizes = res.sizes
    fig, axs = _fig(len(sizes), len(types), w=4.0, h=3.2, sharex=True)
    for i, n in enumerate(sizes):
        for j, gt in enumerate(types):
            ax = axs[i][j]
            sel = s[(s.graph_type == gt) & (s.n == n)]
            for m in res.methods:
                d = sel[sel.method == m].sort_values("p")
                if d.empty:
                    continue
                st = method_style(m)
                ax.plot(d.p, d.ar_median, label=m if st["color"] != MUTED else None, **st)
            nice_grid(ax)
            ax.set_xticks(res.depths)
            if i == 0:
                ax.set_title(gt, fontsize=9.5)
            if j == 0:
                ax.set_ylabel(f"median AR   [n = {n}]")
            if i == len(sizes) - 1:
                ax.set_xlabel("depth $p$")
    clean_legend(axs[0][0], loc="best", fontsize=7, ncol=2)
    _finish(fig, "Approximation ratio against depth "
                 "(grey: the published baselines this study did not change)")
    return [savefig(fig, _path(out, "compare_depth_sweep", opts))]


@figure("ar_and_popt", "compare",
        "[old] approximation ratio and ground-state probability side by side")
def fig_ar_popt(res, out, opts):
    s = res.summary
    p = _deepest(res)
    sel_all = s[s.p == p]
    if sel_all.empty:
        return []
    methods = list(sel_all.groupby("method").ar_median.median().sort_values().index)
    y = np.arange(len(methods))
    fig, axs = _fig(1, 2, w=4.6, h=0.28 * len(methods) + 1.4)
    for ax, col, lab, logx in ((axs[0][0], "ar_median", "approximation ratio", False),
                               (axs[0][1], "p_opt_median", "ground-state probability", True)):
        for k, gt in enumerate(res.graph_types):
            d = sel_all[sel_all.graph_type == gt].groupby("method")[col].median()
            vals = [d.get(m, np.nan) for m in methods]
            ax.plot(vals, y, ls="", marker="osd"[k % 3], ms=6, mec=SURFACE, mew=0.8,
                    color=SERIES[k], label=gt, zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([_short(m) for m in methods], fontsize=7.5)
        ax.set_xlabel(lab)
        if logx:
            ax.set_xscale("log")
        nice_grid(ax, "x")
    clean_legend(axs[0][0], loc="lower left", fontsize=7.5)
    _finish(fig, f"At p = {p}: quality and ground-state probability")
    return [savefig(fig, _path(out, "compare_ar_and_popt", opts))]


@figure("vs_loginterp", "compare",
        "[old] AR minus LogINTERP per method, with 95% bootstrap CI")
def fig_vs_loginterp(res, out, opts):
    """The study's own question: does anything actually beat the incumbent?

    Paired within instance and cell, so the CI reflects the paired difference
    rather than two independent spreads.
    """
    d = res.df[res.df.protocol == "Sampling"]
    if "LogINTERP" not in set(d.method):
        return []
    key = ["graph_type", "n", "p", "instance"]
    base = d[d.method == "LogINTERP"].set_index(key).ar
    types = res.graph_types
    methods = [m for m in res.sampling_methods if m != "LogINTERP"]

    fig, axs = _fig(1, len(types), w=4.0, h=0.27 * len(methods) + 1.6, sharex=True)
    for j, gt in enumerate(types):
        ax = axs[0][j]
        pts = []
        for m in methods:
            sub = d[(d.method == m) & (d.graph_type == gt)].set_index(key).ar
            common = sub.index.intersection(base.index)
            delta = (sub.loc[common] - base.loc[common]).to_numpy()
            pts.append(bootstrap_ci(delta, seed=7))
        order = np.argsort([p0 for p0, _, _ in pts])
        yy = np.arange(len(methods))
        for y, k in zip(yy, order):
            m0, lo, hi = pts[k]
            col = SERIES[0] if m0 > 0 else SERIES[7]
            ax.plot([lo, hi], [y, y], color=col, lw=2.0, alpha=0.5, zorder=2,
                    solid_capstyle="round")
            ax.plot(m0, y, marker="o", ms=6, color=col, mec=SURFACE, mew=0.9, zorder=3)
        ax.axvline(0, color=INK, lw=1.1, ls=(0, (3, 2)), zorder=1)
        ax.set_yticks(yy)
        ax.set_yticklabels([_short(methods[k]) for k in order], fontsize=7.5)
        ax.set_title(gt, fontsize=9.5)
        ax.set_xlabel("AR(method) - AR(LogINTERP)")
        nice_grid(ax, "x")
    _finish(fig, "Paired difference against LogINTERP "
                 "(dot: mean; bar: 95% bootstrap CI; dashed: no difference)")
    return [savefig(fig, _path(out, "compare_vs_loginterp", opts))]


@figure("winrate", "compare", "[old] pairwise win rate between methods")
def fig_winrate(res, out, opts):
    import matplotlib.pyplot as plt

    d = res.df[res.df.protocol == "Sampling"]
    methods = res.sampling_methods
    key = ["graph_type", "n", "p", "instance"]
    series = {m: d[d.method == m].set_index(key).ar for m in methods}
    W = np.full((len(methods), len(methods)), np.nan)
    for i, a in enumerate(methods):
        for j, b in enumerate(methods):
            if i == j:
                continue
            sa, sb = series[a], series[b]
            common = sa.index.intersection(sb.index)
            if len(common) == 0:
                continue
            W[i, j] = float((sa.loc[common] > sb.loc[common]).mean())

    fig, axs = _fig(1, 1, w=0.42 * len(methods) + 3.6, h=0.42 * len(methods) + 2.4)
    ax = axs[0][0]
    im = ax.imshow(W, cmap=CMAP_DIVERGING, vmin=0.0, vmax=1.0, aspect="equal")
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels([_short(m, 16) for m in methods], rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([_short(m, 16) for m in methods], fontsize=7)
    ax.grid(False)
    for i in range(len(methods)):
        for j in range(len(methods)):
            if np.isnan(W[i, j]):
                continue
            ax.text(j, i, f"{W[i, j]:.2f}", ha="center", va="center", fontsize=5.6,
                    color=SURFACE if abs(W[i, j] - 0.5) > 0.33 else INK2)
    plt.colorbar(im, ax=ax, fraction=0.035, pad=0.02,
                 label="fraction of instances where the row beats the column")
    ax.set_title("Pairwise win rate, paired within instance and cell", fontsize=10)
    fig.tight_layout()
    return [savefig(fig, _path(out, "compare_winrate", opts))]


@figure("ecdf", "compare", "[old] ECDF of the per-instance AR at the deepest cell")
def fig_ecdf(res, out, opts):
    p = _deepest(res)
    fig, axs = _fig(1, len(res.graph_types), w=4.0, h=3.4, sharey=True)
    for j, gt in enumerate(res.graph_types):
        ax = axs[0][j]
        sel = res.df[(res.df.graph_type == gt) & (res.df.p == p)]
        for m in res.methods:
            v = np.sort(sel[sel.method == m].ar.to_numpy())
            if v.size == 0:
                continue
            st = method_style(m)
            st.pop("marker", None); st.pop("ms", None)
            st.pop("mec", None); st.pop("mew", None)
            ax.step(v, np.arange(1, v.size + 1) / v.size, where="post",
                    label=m if st["color"] != MUTED else None, **st)
        ax.set_title(f"{gt}, p = {p}", fontsize=9.5)
        ax.set_xlabel("approximation ratio")
        if j == 0:
            ax.set_ylabel("empirical CDF over instances")
        nice_grid(ax)
    clean_legend(axs[0][0], loc="upper left", fontsize=7)
    _finish(fig, "Distribution over instances: further right is better")
    return [savefig(fig, _path(out, "compare_ecdf", opts))]


@figure("ar_distributions", "compare",
        "[old] per-instance AR distribution per method, boxes ordered by median")
def fig_ar_dist(res, out, opts):
    p = _deepest(res)
    sel = res.df[res.df.p == p]
    methods = list(sel.groupby("method").ar.median().sort_values().index)
    fig, axs = _fig(1, 1, w=0.46 * len(methods) + 3.0, h=4.4)
    ax = axs[0][0]
    data = [sel[sel.method == m].ar.to_numpy() for m in methods]
    fams = [sel[sel.method == m].family.iloc[0] for m in methods]
    x = np.arange(len(methods))
    for xi, arr, fam in zip(x, data, fams):
        _box(ax, [arr], [xi], family_colour(fam))
    for xi, arr in zip(x, data):
        jitter = (np.random.default_rng(int(xi)).random(arr.size) - 0.5) * 0.28
        ax.plot(xi + jitter, arr, ls="", marker=".", ms=3.4, color=INK2, alpha=0.45, zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([_short(m, 16) for m in methods], rotation=60, ha="right", fontsize=7.5)
    ax.set_ylabel("approximation ratio")
    ax.set_xlim(-0.7, len(methods) - 0.3)
    nice_grid(ax, "y")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=family_colour(f), label=f)
                       for f in sorted(set(fams))], loc="lower right", fontsize=7.5)
    ax.set_title(f"AR over all instances and graph types at p = {p} "
                 f"(dots: individual instances)", fontsize=10)
    fig.tight_layout()
    return [savefig(fig, _path(out, "compare_ar_distributions", opts))]


@figure("paired_scatter", "compare",
        "per-instance AR of each anchored method against LogINTERP")
def fig_paired(res, out, opts):
    d = res.df[res.df.protocol == "Sampling"]
    if "LogINTERP" not in set(d.method):
        return []
    key = ["graph_type", "n", "p", "instance"]
    base = d[d.method == "LogINTERP"].set_index(key).ar
    methods = [m for m in res.sampling_methods
               if m != "LogINTERP" and d[d.method == m].family.iloc[0] == "anchored"]
    if not methods:
        methods = [m for m in res.sampling_methods if m != "LogINTERP"][:6]
    ncol = min(4, len(methods))
    nrow = math.ceil(len(methods) / ncol)
    fig, axs = _fig(nrow, ncol, w=2.9, h=2.9, sharex=True, sharey=True)
    for k, m in enumerate(methods):
        ax = axs[k // ncol][k % ncol]
        sub = d[d.method == m].set_index(key).ar
        common = sub.index.intersection(base.index)
        xb, ym = base.loc[common].to_numpy(), sub.loc[common].to_numpy()
        wins = int((ym > xb).sum())
        ax.plot(xb, ym, ls="", marker="o", ms=4, color=SERIES[0], alpha=0.6,
                mec=SURFACE, mew=0.5)
        lim = [min(xb.min(), ym.min()) - 0.005, 1.0]
        ax.plot(lim, lim, color=INK, lw=1.0, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_title(f"{_short(m)}\n{wins}/{len(common)} instances better", fontsize=8)
        nice_grid(ax)
        if k // ncol == nrow - 1:
            ax.set_xlabel("AR, LogINTERP")
        if k % ncol == 0:
            ax.set_ylabel("AR, method")
    for k in range(len(methods), nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    _finish(fig, "Paired per-instance comparison against LogINTERP "
                 "(above the dashed line: better)")
    return [savefig(fig, _path(out, "compare_paired_scatter", opts))]


# ============================================================================
#  protocol
# ============================================================================
@figure("pareto", "protocol",
        "quality against circuits spent: the Sampling/Optimised trade-off")
def fig_pareto(res, out, opts):
    """The headline protocol figure.

    x is the circuits the protocol actually spent to return its answer, so a
    sampler and an optimiser are priced on the same axis.  A method up and to
    the left dominates.
    """
    s = res.summary
    cells = res.cells
    ncol = min(3, len(cells))
    nrow = math.ceil(len(cells) / ncol)
    fig, axs = _fig(nrow, ncol, w=4.0, h=3.4)
    for k, (gt, n, p) in enumerate(cells):
        ax = axs[k // ncol][k % ncol]
        sel = s[(s.graph_type == gt) & (s.n == n) & (s.p == p)]
        if sel.empty:
            ax.axis("off")
            continue
        for _, r in sel.iterrows():
            st = method_style(r.method)
            ax.plot(max(r.evals_median, 1), r.ar_median, ls="",
                    marker=st.get("marker") or "o", ms=8 if st["color"] != MUTED else 5,
                    color=st["color"], mec=SURFACE, mew=0.9,
                    alpha=1.0 if st["color"] != MUTED else 0.6, zorder=3)
            if st["color"] != MUTED:
                ax.annotate(_short(r.method, 14), (max(r.evals_median, 1), r.ar_median),
                            textcoords="offset points", xytext=(7, 0), fontsize=6.5,
                            color=INK2, va="center", path_effects=HALO)
        ax.set_xscale("log")
        ax.set_title(f"{gt}  (n={n}, p={p})", fontsize=9)
        ax.set_xlabel("circuits spent to return the answer")
        if k % ncol == 0:
            ax.set_ylabel("median approximation ratio")
        nice_grid(ax)
    for k in range(len(cells), nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    _finish(fig, "Quality against cost (grey: published baselines; "
                 "up and left is better)")
    return [savefig(fig, _path(out, "protocol_pareto", opts))]


@figure("cost", "protocol", "circuits and wall-clock spent per protocol and cell")
def fig_cost(res, out, opts):
    s = res.summary
    fig, axs = _fig(1, 2, w=5.2, h=3.6)
    labels = [f"{gt.split('-')[0][:4]}\n({n},{p})" for gt, n, p in res.cells]
    x = np.arange(len(res.cells))
    for ax, col, lab, logy in ((axs[0][0], "evals_median", "circuits per instance", True),
                               (axs[0][1], "tts_calls_median",
                                "time to solution, circuits x repetitions", True)):
        for k, proto in enumerate(["Optimised", "Sampling"]):
            vals = []
            for gt, n, p in res.cells:
                sel = s[(s.graph_type == gt) & (s.n == n) & (s.p == p)
                        & (s.protocol == proto)]
                v = np.nan if sel.empty else float(np.nanmedian(
                    sel[col].replace([np.inf, -np.inf], np.nan)))
                vals.append(v)
            ax.bar(x + (k - 0.5) * 0.38, vals, width=0.36, color=SERIES[k],
                   label=proto, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel(lab)
        if logy:
            ax.set_yscale("log")
        nice_grid(ax, "y")
        clean_legend(ax, loc="best")
    _finish(fig, "What each protocol pays (median over instances and methods)")
    return [savefig(fig, _path(out, "protocol_cost", opts))]


@figure("convergence", "protocol",
        "[old] the optimiser's trajectory: AR against circuits evaluated")
def fig_convergence(res, out, opts):
    types = res.graph_types
    depths = res.depths
    fig, axs = _fig(1, len(types), w=4.0, h=3.4, sharey=True)
    cols = depth_ramp(len(depths))
    drew = False
    for j, gt in enumerate(types):
        ax = axs[0][j]
        for k, p in enumerate(depths):
            rows = res.traces(gt, max(res.sizes), p)
            for r in rows:
                tr = r["trace"]
                xs = [t["n_eval"] for t in tr]
                ys = [t["energy"] / r["c_max"] for t in tr]
                ax.plot(xs, ys, color=cols[k], lw=1.1, alpha=0.5)
                drew = True
            if rows:
                ax.plot([], [], color=cols[k], lw=2.0, label=f"p = {p}")
        ax.set_title(gt, fontsize=9.5)
        ax.set_xlabel("circuits evaluated")
        if j == 0:
            ax.set_ylabel("best approximation ratio so far")
        ax.set_xscale("log")
        nice_grid(ax)
        clean_legend(ax, loc="lower right")
    if not drew:
        import matplotlib.pyplot as plt
        plt.close(fig)
        return []
    _finish(fig, f"COBYLA convergence at n = {max(res.sizes)} (one line per instance)")
    return [savefig(fig, _path(out, "protocol_convergence", opts))]


# ============================================================================
#  sampler
# ============================================================================
@figure("best_of_s", "sampler",
        "how the score grows with the number of draws: is S big enough?")
def fig_best_of_s(res, out, opts):
    """Expected best-of-k, from the per-draw scores already saved.

    Each record carries the AR of every draw, so the curve is computed by
    re-sampling those, not by re-running anything.  A curve that has flattened
    by S says the budget is sufficient; one still climbing says it is not.
    """
    p = _deepest(res)
    rng = np.random.default_rng(0)
    fig, axs = _fig(1, len(res.graph_types), w=4.0, h=3.4, sharey=True)
    drew = False
    for j, gt in enumerate(res.graph_types):
        ax = axs[0][j]
        for m in res.sampling_methods:
            rows = res.ar_samples(m, gt, max(res.sizes), p)
            if not rows:
                continue
            curves = []
            for r in rows:
                v = np.asarray(r["ar_samples"], float)
                S = v.size
                best = np.empty(S)
                for _ in range(24):
                    perm = v[rng.permutation(S)]
                    best += np.maximum.accumulate(perm)
                curves.append(best / 24)
            curve = np.median(np.array(curves), axis=0)
            st = method_style(m)
            st.pop("marker", None); st.pop("ms", None)
            st.pop("mec", None); st.pop("mew", None)
            ax.plot(np.arange(1, curve.size + 1), curve,
                    label=m if st["color"] != MUTED else None, **st)
            drew = True
        ax.set_xscale("log")
        ax.set_title(f"{gt}, p = {p}", fontsize=9.5)
        ax.set_xlabel("draws used, $k$")
        if j == 0:
            ax.set_ylabel("expected best-of-$k$ AR (median over instances)")
        nice_grid(ax)
    if not drew:
        import matplotlib.pyplot as plt
        plt.close(fig)
        return []
    clean_legend(axs[0][0], loc="lower right", fontsize=7)
    _finish(fig, "Return on the sampling budget")
    return [savefig(fig, _path(out, "sampler_best_of_s", opts))]


@figure("sample_spread", "sampler",
        "best-of-S against the mean draw: how much of the score is selection?")
def fig_sample_spread(res, out, opts):
    p = _deepest(res)
    d = res.df[(res.df.protocol == "Sampling") & (res.df.p == p)]
    if d.empty or "ar_mean" not in d:
        return []
    methods = list(d.groupby("method").ar.median().sort_values().index)
    y = np.arange(len(methods))
    fig, axs = _fig(1, 1, w=7.0, h=0.3 * len(methods) + 1.6)
    ax = axs[0][0]
    for yi, m in zip(y, methods):
        sub = d[d.method == m]
        best, mean = float(sub.ar.median()), float(sub.ar_mean.median())
        lo = float(sub.ar_min.median()) if "ar_min" in sub else mean
        ax.plot([lo, best], [yi, yi], color=GRID, lw=3.0, solid_capstyle="round", zorder=2)
        ax.plot(mean, yi, marker="o", ms=6, color=MUTED, mec=SURFACE, mew=0.8, zorder=3)
        ax.plot(best, yi, marker="D", ms=6.5, color=SERIES[0], mec=SURFACE, mew=0.8, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([_short(m) for m in methods], fontsize=7.5)
    ax.set_xlabel("approximation ratio")
    nice_grid(ax, "x")
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], ls="", marker="D", color=SERIES[0], label="best of S (the reported score)"),
        Line2D([], [], ls="", marker="o", color=MUTED, label="mean draw"),
        Line2D([], [], color=GRID, lw=3, label="worst draw to best draw")],
        loc="lower left", fontsize=7.5)
    ax.set_title(f"Selection value at p = {p}: the gap between one blind draw and "
                 f"the best of S = {res.config.get('n_samples', '?')}", fontsize=10)
    fig.tight_layout()
    return [savefig(fig, _path(out, "sampler_spread", opts))]


@figure("endpoint_search", "sampler",
        "the drawn endpoint scales coloured by the score they achieved")
def fig_endpoint_search(res, out, opts):
    """Does the endpoint search work?

    Every draw is a point in the (kappa_gamma, kappa_beta) plane, coloured by
    the AR it reached.  A clear bright region means the two scales really are
    what the sampler is searching over, and the calibrated box should sit on it.
    """
    import matplotlib.pyplot as plt

    if not res.base_sets:
        return []
    method = opts.get("search_method", "RAMP")
    if method not in set(res.df.method):
        method = res.sampling_methods[0]
    cells = [(gt, n, p) for gt, n, p in res.cells if n == max(res.sizes)]
    ncol = min(3, len(cells))
    nrow = math.ceil(len(cells) / ncol)
    fig, axs = _fig(nrow, ncol, w=3.8, h=3.3)
    drew = False
    for k, (gt, n, p) in enumerate(cells):
        ax = axs[k // ncol][k % ncol]
        draws = res.draws(gt, n, p)
        rows = res.ar_samples(method, gt, n, p)
        if not draws or not rows:
            ax.axis("off")
            continue
        by_inst = {int(r["instance"]): np.asarray(r["ar_samples"], float) for r in rows}
        xs, ys, cs = [], [], []
        for dd in draws:
            arr = by_inst.get(int(dd["instance"]))
            if arr is None or dd["draw"] is None or dd["draw"] >= arr.size:
                continue
            xs.append(dd["kappa_gamma"]); ys.append(dd["kappa_beta"])
            cs.append(arr[int(dd["draw"])])
        if not xs:
            ax.axis("off")
            continue
        drew = True
        sc = ax.scatter(xs, ys, c=cs, cmap=CMAP_AR, s=16, lw=0.3,
                        edgecolors=SURFACE, zorder=3)
        cal = res.anchors_of(gt, n, p)
        if cal:
            gr, br = cal["kappa_gamma_range"], cal["kappa_beta_range"]
            ax.add_patch(plt.Rectangle((gr[0], br[0]), gr[1] - gr[0], br[1] - br[0],
                                       fill=False, ec=SERIES[1], lw=1.4, ls=(0, (4, 2)),
                                       zorder=4, label="calibrated box"))
            ax.plot(cal["kappa_gamma"], cal["kappa_beta"], marker="+", ms=11,
                    mew=2.0, color=SERIES[1], zorder=5, label="measured centre")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(f"{gt}  (n={n}, p={p})", fontsize=9)
        ax.set_xlabel(r"$\kappa_\gamma = \gamma_{end}/(\pi/\sigma_E)$")
        if k % ncol == 0:
            ax.set_ylabel(r"$\kappa_\beta = \beta_{end}/(\pi/2)$")
        nice_grid(ax)
        plt.colorbar(sc, ax=ax, fraction=0.04, pad=0.02, label="AR of that draw")
    for k in range(len(cells), nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    if not drew:
        plt.close(fig)
        return []
    h, lab = axs[0][0].get_legend_handles_labels()
    if h:
        leg = fig.legend(h, lab, loc="lower center", ncol=2, fontsize=8,
                         bbox_to_anchor=(0.5, -0.01))
        for t in leg.get_texts():
            t.set_color(INK2)
    _finish(fig, f"The endpoint search, scored by {method}")
    return [savefig(fig, _path(out, "sampler_endpoint_search", opts))]


# ============================================================================
#  instance
# ============================================================================
@figure("calibration", "instance",
        "the measured endpoint scales per cell, with their search range")
def fig_calibration(res, out, opts):
    if not res.calibration:
        return []
    cal = sorted(res.calibration, key=lambda c: (c["graph_type"], c["n"], c["p"]))
    labels = [f"{c['graph_type'].split('-')[0][:4]}\n({c['n']},{c['p']})" for c in cal]
    x = np.arange(len(cal))
    fig, axs = _fig(2, 1, w=0.6 * len(cal) + 3.2, h=3.0, sharex=True)
    for ax, key, lab, col in ((axs[0][0], "kappa_gamma",
                               r"$\kappa_\gamma=\gamma_{end}/(\pi/\sigma_E)$", SERIES[0]),
                              (axs[1][0], "kappa_beta",
                               r"$\kappa_\beta=\beta_{end}/(\pi/2)$", SERIES[1])):
        lo = [c[f"{key}_range"][0] for c in cal]
        hi = [c[f"{key}_range"][1] for c in cal]
        ax.vlines(x, lo, hi, color=col, lw=6, alpha=0.25, zorder=2)
        ax.plot(x, [c[key] for c in cal], ls="", marker="o", ms=7, color=col,
                mec=SURFACE, mew=1.0, zorder=4, label="measured centre")
        for xi, c in zip(x, cal):
            vals = [pi[key] for pi in c.get("per_instance", [])]
            if vals:
                ax.plot([xi] * len(vals), vals, ls="", marker=".", ms=5,
                        color=INK2, alpha=0.75, zorder=3)
        ax.set_ylabel(lab, fontsize=9)
        ax.set_yscale("log")
        nice_grid(ax, "y")
    axs[0][0].plot([], [], ls="", marker=".", color=INK2,
                   label="individual calibration instances")
    axs[0][0].plot([], [], color=SERIES[0], lw=6, alpha=0.25, label="search range handed to the sampler")
    clean_legend(axs[0][0], loc="best", fontsize=7.5, ncol=3)
    axs[1][0].set_xticks(x)
    axs[1][0].set_xticklabels(labels, fontsize=7)
    _finish(fig, "Calibration: where the ramp's endpoints actually sit, per cell")
    return [savefig(fig, _path(out, "instance_calibration", opts))]


@figure("instance_graph", "instance",
        "[old] one MaxCut instance drawn with an optimal cut (needs networkx)")
def fig_instance(res, out, opts):
    try:
        import networkx as nx
    except ImportError:
        return []
    from matplotlib.lines import Line2D

    keys = sorted(res.instances)
    if not keys:
        return []
    keys = [k for k in keys if k[1] == max(res.sizes)] or keys
    fig, axs = _fig(1, len(keys), w=3.7, h=3.4)
    for j, k in enumerate(keys):
        ax = axs[0][j]
        d = res.instances[k][0]
        g = nx.Graph()
        g.add_weighted_edges_from([tuple(e) for e in d["edges"]])
        bits = [(d["optimal_states"][0] >> q) & 1 for q in range(d["n"])]
        pos = nx.spring_layout(g, seed=3)
        cut = [(i, jj) for i, jj, _ in d["edges"] if bits[i] != bits[jj]]
        kept = [(i, jj) for i, jj, _ in d["edges"] if bits[i] == bits[jj]]
        nx.draw_networkx_edges(g, pos, edgelist=kept, edge_color=AXIS, width=1.4, ax=ax)
        nx.draw_networkx_edges(g, pos, edgelist=cut, edge_color=INK2, width=2.2, ax=ax)
        nx.draw_networkx_nodes(g, pos, node_color=[SERIES[0] if b else SERIES[1] for b in bits],
                               edgecolors=SURFACE, linewidths=2, node_size=300, ax=ax)
        nx.draw_networkx_labels(g, pos, font_color=SURFACE, font_size=8, ax=ax)
        ax.set_title(f"{d['graph_type']}, n = {d['n']}\n$C_{{max}}$ = {d['c_max']:.3f}, "
                     f"{d['meta'].get('n_optimal', '?')} optimal cuts", fontsize=8.5)
        ax.axis("off")
    axs[0][0].legend(handles=[Line2D([], [], marker="o", ls="", color=SERIES[0], label="side 1"),
                              Line2D([], [], marker="o", ls="", color=SERIES[1], label="side 0"),
                              Line2D([], [], color=INK2, lw=2, label="cut edge")],
                     loc="lower center", ncol=3, fontsize=7.5)
    _finish(fig, "The instances, with one optimal cut (exact, by enumeration)")
    return [savefig(fig, _path(out, "instance_graphs", opts))]


@figure("overview", "instance", "a one-page summary of the run")
def fig_overview(res, out, opts):
    s = res.summary
    fig, axs = _fig(2, 2, w=5.0, h=3.6)

    # one row per cell, the two protocols side by side, each winner named inside
    # its own bar -- 12 one-line tick labels instead of 24 two-line ones
    ax = axs[0][0]
    best = s.sort_values("ar_median", ascending=False).groupby(
        ["graph_type", "n", "p", "protocol"]).head(1)
    cells = res.cells
    y = np.arange(len(cells))
    lo = 1.0
    for k, proto in enumerate(["Sampling", "Optimised"]):
        vals, names = [], []
        for gt, n, p in cells:
            sel = best[(best.graph_type == gt) & (best.n == n) & (best.p == p)
                       & (best.protocol == proto)]
            vals.append(float(sel.ar_median.iloc[0]) if not sel.empty else np.nan)
            names.append("" if sel.empty else _short(sel.method.iloc[0], 15))
        off = (0.5 - k) * 0.4
        ax.barh(y + off, vals, height=0.36, color=SERIES[k], label=proto, zorder=3)
        finite = [v for v in vals if np.isfinite(v)]
        lo = min(lo, min(finite)) if finite else lo
        for yi, v, nm in zip(y, vals, names):
            if np.isfinite(v):
                ax.text(v, yi + off, f" {nm}", va="center", ha="left",
                        fontsize=5.4, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{gt.split('-')[0][:4]} ({n},{p})" for gt, n, p in cells],
                       fontsize=6.5)
    ax.set_xlim(lo - 0.02, 1.035)
    ax.set_xlabel("median AR")
    ax.set_title("Best method per cell, by protocol", fontsize=9)
    nice_grid(ax, "x")
    clean_legend(ax, loc="lower right", fontsize=7)

    ax = axs[0][1]
    for k, fam in enumerate(["anchored", "baseline"]):
        d = s[s.family == fam].groupby("p").ar_median.median()
        if not d.empty:
            ax.plot(d.index, d.values, marker="osd"[k], ms=7, color=family_colour(fam),
                    mec=SURFACE, mew=0.8, label=fam)
    ax.set_xticks(res.depths)
    ax.set_xlabel("depth $p$"); ax.set_ylabel("median AR over the family")
    ax.set_title("Anchored family against the published baselines", fontsize=9)
    nice_grid(ax); clean_legend(ax, loc="best")

    ax = axs[1][0]
    for k, proto in enumerate(["Sampling", "Optimised"]):
        d = s[s.protocol == proto]
        if d.empty:
            continue
        ax.plot(d.evals_median.clip(lower=1), d.ar_median, ls="", marker="o" if k == 0 else "s",
                ms=6, color=SERIES[k], alpha=0.65, mec=SURFACE, mew=0.6, label=proto)
    ax.set_xscale("log")
    ax.set_xlabel("circuits spent"); ax.set_ylabel("median AR")
    ax.set_title("Quality against cost, every method and cell", fontsize=9)
    nice_grid(ax); clean_legend(ax, loc="lower right")

    ax = axs[1][1]
    ax.axis("off")
    cfg = res.config
    txt = (f"grid        {', '.join(res.graph_types)}\n"
           f"n           {res.sizes}\n"
           f"depths      {res.depths}\n"
           f"instances   {cfg.get('n_instances', '?')} per (type, n)\n"
           f"draws S     {cfg.get('n_samples', '?')}\n"
           f"prior       {cfg.get('prior', '?')}\n"
           f"calibrated  {cfg.get('calibrate', '?')}  "
           f"({len(res.calibration)} cells)\n"
           f"optimiser   {cfg.get('optimizer', '?')}, budget {cfg.get('budget_scale', '?')}xp\n"
           f"methods     {len(res.methods)}\n"
           f"records     {len(res.df)} rows")
    ax.text(0.0, 0.98, txt, va="top", ha="left", family="monospace", fontsize=7.5, color=INK2)
    ax.set_title("Run configuration", fontsize=9, loc="left")

    _finish(fig, "siQAOA run overview")
    return [savefig(fig, _path(out, "overview", opts))]


from . import figures_landscape        # noqa: E402,F401  (registers the engine figures)
