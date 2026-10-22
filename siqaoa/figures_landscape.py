"""
figures_landscape.py -- the figures from ``_dcode_`` that need a simulator.

These re-evaluate circuits rather than reading the records, so they are the only
figures that cost anything.  They use the exact numpy backend of ``engine.py``,
which ``tests/test_engine.py`` asserts agrees with Aer to 1e-10, so qiskit is not
required to draw them.  The instances come from ``instances/*.json`` in the run
directory, which means the landscape under a schedule is the landscape of the
same graph the schedule was scored on.

    landscape_p1          the p = 1 landscape: AR, regret, and the surface
    trajectories          each method's schedule drawn over that landscape
    scheduled_landscapes  the two-dimensional base plane of each rule, by depth
    landscape_overlap     level sets of that plane across depths, overlaid
    flatness              the area of the central basin against depth

``--no-landscapes`` skips the group; ``--landscape-res`` sets the grid.
"""
from __future__ import annotations

import math
import os

import numpy as np

from .figstyle import (AXIS, CMAP_AR, CMAP_CONTEXT, GRID, HALO, INK, INK2, MUTED,
                       SERIES, SURFACE, clean_legend, depth_ramp, method_style,
                       nice_grid, savefig)
from .figures import _fig, _finish, _path, _short, figure

__all__ = []


def _grid(engine, p, g_hi, b_hi, res, a=0.5):
    """AR over a (gamma_end, beta_end) plane of ramp schedules at depth p."""
    from .rules.anchored import ramp_schedule

    ges = np.linspace(g_hi / res, g_hi, res)
    bes = np.linspace(b_hi / res, b_hi, res)
    G, B = [], []
    for ge in ges:
        for be in bes:
            g, b = ramp_schedule(p, ge, be, a)
            G.append(g); B.append(b)
    ar = engine.ar(np.array(G), np.array(B)).reshape(res, res)
    return ges, bes, ar


def _p1_landscape(engine, res, g_hi=None, b_hi=None):
    """Exact p = 1 landscape over (gamma, beta)."""
    g_hi = g_hi or math.pi
    b_hi = b_hi or math.pi / 2
    gs = np.linspace(0.0, g_hi, res)
    bs = np.linspace(0.0, b_hi, res)
    G, B = np.meshgrid(gs, bs)
    ar = engine.ar(G.reshape(-1, 1), B.reshape(-1, 1)).reshape(res, res)
    return gs, bs, ar


def _pick(results, opts):
    gt = opts.get("graph_type") or results.graph_types[0]
    n = opts.get("trend_n") or min(results.sizes)       # cheapest size by default
    return gt, int(n)


# ============================================================================
@figure("landscape_p1", "landscape",
        "[old] the p = 1 landscape: approximation ratio, regret, and the surface",
        needs_engine=True)
def fig_landscape_p1(results, out, opts):
    import matplotlib.pyplot as plt

    gt, n = _pick(results, opts)
    try:
        engine, inst = results.engine(gt, n, 0)
    except KeyError:
        return []
    r = int(opts.get("landscape_res", 161))
    gs, bs, ar = _p1_landscape(engine, r)
    regret = inst.c_max * (1.0 - ar)
    j, i = np.unravel_index(int(np.argmax(ar)), ar.shape)

    fig = plt.figure(figsize=(13.5, 4.0))
    ax = fig.add_subplot(131)
    cf = ax.contourf(gs, bs, ar, 40, cmap=CMAP_AR)
    ax.contour(gs, bs, ar, 12, colors=SURFACE, linewidths=0.4, alpha=0.6)
    ax.plot(gs[i], bs[j], marker="*", ms=16, color=SERIES[1], mec=SURFACE, mew=1.0)
    ax.set_title(f"(a) approximation ratio, max {ar.max():.4f}", fontsize=9.5)
    ax.set_xlabel(r"$\gamma$"); ax.set_ylabel(r"$\beta$")
    ax.grid(False)
    plt.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)

    ax = fig.add_subplot(132)
    cf2 = ax.contourf(gs, bs, regret, 40, cmap=CMAP_CONTEXT)
    ax.contour(gs, bs, regret, 12, colors=INK, linewidths=0.35, alpha=0.4)
    ax.plot(gs[i], bs[j], marker="*", ms=16, color=SERIES[1], mec=SURFACE, mew=1.0)
    ax.set_title(f"(b) regret $C_{{max}} - \\langle H_C\\rangle$, min {regret.min():.3f}",
                 fontsize=9.5)
    ax.set_xlabel(r"$\gamma$"); ax.set_ylabel(r"$\beta$")
    ax.grid(False)
    plt.colorbar(cf2, ax=ax, fraction=0.046, pad=0.03)

    ax = fig.add_subplot(133, projection="3d")
    G, B = np.meshgrid(gs, bs)
    ax.plot_surface(G, B, ar, cmap=CMAP_AR, linewidth=0, antialiased=True)
    ax.set_title("(c) surface", fontsize=9.5)
    ax.set_xlabel(r"$\gamma$"); ax.set_ylabel(r"$\beta$"); ax.set_zlabel("AR")
    ax.view_init(elev=38, azim=-60)

    _finish(fig, f"{gt}, n = {n}: the p = 1 landscape "
                 f"($\\gamma^* = {gs[i]:.3f}$, $\\beta^* = {bs[j]:.3f}$)")
    return [savefig(fig, _path(out, "landscape_p1", opts))]


@figure("trajectories", "landscape",
        "[old] each method's schedule drawn as a trajectory over the p = 1 landscape",
        needs_engine=True)
def fig_trajectories(results, out, opts):
    """Where the layers of a deep schedule sit relative to the p = 1 optimum.

    The anchored claim is that a good deep schedule sweeps from low gamma / high
    beta to high gamma / low beta, crossing the p = 1 ridge rather than sitting
    on it.  Drawn over the landscape, that is immediate.
    """
    import matplotlib.pyplot as plt

    gt, n = _pick(results, opts)
    try:
        engine, inst = results.engine(gt, n, 0)
    except KeyError:
        return []
    p = max(results.depths)
    r = int(opts.get("landscape_res", 121))

    methods = [m for m in results.methods if results.angles(m, gt, n, p, 0)]
    if not methods:
        return []
    g_hi = max(math.pi, max(float(np.max(results.angles(m, gt, n, p, 0)[0][0]))
                            for m in methods) * 1.05)
    b_hi = max(math.pi / 2, max(float(np.max(results.angles(m, gt, n, p, 0)[0][1]))
                                for m in methods) * 1.05)
    gs, bs, ar = _p1_landscape(engine, r, g_hi, b_hi)

    ncol = min(4, len(methods))
    nrow = math.ceil(len(methods) / ncol)
    fig, axs = _fig(nrow, ncol, w=2.9, h=2.7, sharex=True, sharey=True)
    cols = depth_ramp(p)
    for k, m in enumerate(methods):
        ax = axs[k // ncol][k % ncol]
        ax.contourf(gs, bs, ar, 24, cmap=CMAP_CONTEXT, alpha=0.95)
        g, b, rec = results.angles(m, gt, n, p, 0)[0]
        ax.plot(g, b, color=INK, lw=1.2, alpha=0.8, zorder=3)
        ax.scatter(g, b, c=range(len(g)), cmap=CMAP_AR, s=26, zorder=4,
                   edgecolors=SURFACE, linewidths=0.6)
        ax.plot(g[0], b[0], marker="o", ms=8, mfc="none", mec=SERIES[1], mew=1.6, zorder=5)
        ax.plot(g[-1], b[-1], marker="*", ms=13, color=SERIES[1], mec=SURFACE,
                mew=0.8, zorder=5)
        ax.set_title(f"{_short(m, 16)}\nAR {rec['ar']:.4f}", fontsize=8)
        ax.grid(False)
        if k // ncol == nrow - 1:
            ax.set_xlabel(r"$\gamma$")
        if k % ncol == 0:
            ax.set_ylabel(r"$\beta$")
    for k in range(len(methods), nrow * ncol):
        axs[k // ncol][k % ncol].axis("off")
    _finish(fig, f"{gt}, n = {n}: depth-{p} schedules over the p = 1 landscape "
                 f"(open circle: layer 1; star: layer {p}; light to dark: layer order)")
    return [savefig(fig, _path(out, "landscape_trajectories", opts))]


@figure("scheduled_landscapes", "landscape",
        "[old] the two-dimensional base plane of the ramp, by depth",
        needs_engine=True)
def fig_scheduled_landscapes(results, out, opts):
    """The landscape a sampler actually searches.

    A rule reduces 2p angles to a small base; for the anchored family that base
    is the endpoint pair, so the surface below is the one the S draws explore.
    It flattens and widens with depth, which is why sampling gets easier deeper.
    """
    import matplotlib.pyplot as plt

    gt, n = _pick(results, opts)
    try:
        engine, inst = results.engine(gt, n, 0)
    except KeyError:
        return []
    r = int(opts.get("landscape_res", 81))
    depths = results.depths
    ref_g = math.pi / inst.sigma_E
    ref_b = math.pi / 2

    fig, axs = _fig(1, len(depths), w=3.5, h=3.1)
    for k, p in enumerate(depths):
        ax = axs[0][k]
        ges, bes, ar = _grid(engine, p, 2.2 * ref_g, 1.25 * ref_b, r)
        cf = ax.contourf(ges, bes, ar.T, 30, cmap=CMAP_AR)
        ax.contour(ges, bes, ar.T, 10, colors=SURFACE, linewidths=0.35, alpha=0.55)
        j, i = np.unravel_index(int(np.argmax(ar.T)), ar.T.shape)
        ax.plot(ges[i], bes[j], marker="*", ms=14, color=SERIES[1], mec=SURFACE, mew=1.0)
        cal = results.anchors_of(gt, n, p)
        if cal:
            gr, br = cal["kappa_gamma_range"], cal["kappa_beta_range"]
            ax.add_patch(plt.Rectangle((gr[0] * ref_g, br[0] * ref_b),
                                       (gr[1] - gr[0]) * ref_g, (br[1] - br[0]) * ref_b,
                                       fill=False, ec=INK, lw=1.3, ls=(0, (4, 2)), zorder=5))
        ax.set_title(f"p = {p}, max AR {ar.max():.4f}", fontsize=9)
        ax.set_xlabel(r"$\gamma_{end}$")
        if k == 0:
            ax.set_ylabel(r"$\beta_{end}$")
        ax.grid(False)
        plt.colorbar(cf, ax=ax, fraction=0.046, pad=0.03)
    _finish(fig, f"{gt}, n = {n}: the endpoint plane the sampler searches "
                 f"(dashed: the calibrated box)")
    return [savefig(fig, _path(out, "landscape_endpoint_plane", opts))]


@figure("landscape_overlap", "landscape",
        "[old] level sets of the endpoint plane across depths, overlaid",
        needs_engine=True)
def fig_overlap(results, out, opts):
    """How the good region moves and grows with depth, on one pair of axes."""
    gt, n = _pick(results, opts)
    try:
        engine, inst = results.engine(gt, n, 0)
    except KeyError:
        return []
    r = int(opts.get("landscape_res", 81))
    ref_g = math.pi / inst.sigma_E
    ref_b = math.pi / 2
    depths = results.depths
    cols = depth_ramp(len(depths))
    levels = opts.get("levels", (0.90, 0.95, 0.98))

    fig, axs = _fig(1, len(levels), w=3.6, h=3.3, sharex=True, sharey=True)
    planes = {}
    for p in depths:
        planes[p] = _grid(engine, p, 2.2 * ref_g, 1.25 * ref_b, r)
    for j, lv in enumerate(levels):
        ax = axs[0][j]
        for k, p in enumerate(depths):
            ges, bes, ar = planes[p]
            if ar.max() < lv:
                continue
            ax.contour(ges, bes, ar.T, [lv], colors=[cols[k]], linewidths=1.8)
            ax.plot([], [], color=cols[k], lw=2.0, label=f"p = {p}")
        ax.set_title(f"AR $\\geq$ {lv}", fontsize=9.5)
        ax.set_xlabel(r"$\gamma_{end}$")
        if j == 0:
            ax.set_ylabel(r"$\beta_{end}$")
        nice_grid(ax)
    clean_legend(axs[0][0], loc="best", fontsize=7.5)
    _finish(fig, f"{gt}, n = {n}: the region that reaches a given quality, by depth")
    return [savefig(fig, _path(out, "landscape_overlap", opts))]


@figure("flatness", "landscape",
        "[old] area of the good region against depth: how forgiving is the search?",
        needs_engine=True)
def fig_flatness(results, out, opts):
    """The area of the endpoint plane above a quality threshold.

    A growing area means a deeper circuit is *easier* to sample for, not harder,
    because a larger fraction of the endpoint box succeeds.  That is the
    quantitative version of what ``landscape_overlap`` shows.
    """
    gt_all = results.graph_types
    depths = results.depths
    n = opts.get("trend_n") or min(results.sizes)
    levels = opts.get("levels", (0.90, 0.95, 0.98))
    r = int(opts.get("landscape_res", 81))

    fig, axs = _fig(1, len(gt_all), w=4.0, h=3.3, sharey=True)
    drew = False
    for j, gt in enumerate(gt_all):
        ax = axs[0][j]
        try:
            engine, inst = results.engine(gt, n, 0)
        except KeyError:
            ax.axis("off")
            continue
        ref_g = math.pi / inst.sigma_E
        ref_b = math.pi / 2
        for k, lv in enumerate(levels):
            areas = []
            for p in depths:
                ges, bes, ar = _grid(engine, p, 2.2 * ref_g, 1.25 * ref_b, r)
                cell = (ges[1] - ges[0]) * (bes[1] - bes[0])
                total = (ges[-1] - ges[0]) * (bes[-1] - bes[0])
                areas.append(float((ar >= lv).sum()) * cell / total)
            ax.plot(depths, areas, marker="osd"[k % 3], ms=7, color=SERIES[k],
                    mec=SURFACE, mew=0.8, label=f"AR $\\geq$ {lv}")
            drew = True
        ax.set_xticks(depths)
        ax.set_title(f"{gt}, n = {n}", fontsize=9.5)
        ax.set_xlabel("depth $p$")
        if j == 0:
            ax.set_ylabel("fraction of the endpoint box above the threshold")
        nice_grid(ax)
    if not drew:
        import matplotlib.pyplot as plt
        plt.close(fig)
        return []
    clean_legend(axs[0][0], loc="best", fontsize=7.5)
    _finish(fig, "How forgiving the endpoint search is, against depth")
    return [savefig(fig, _path(out, "landscape_flatness", opts))]
