"""
figstyle.py -- the house style, and how 17 methods get encoded.

The palette is the one the prototype notebooks use, so new figures sit beside
the old ones without a visual seam.  Its four-hue categorical subset was checked
with a colour-vision validator rather than by eye: worst adjacent pair
DeltaE 9.1 under protanopia and 22.9 under normal vision, all four inside the
lightness band and above the chroma floor.  Two of the hues fall below 3:1
contrast against the surface, which is why every figure here carries axis labels
and a legend or direct labels -- identity is never colour alone.

Encoding 17 methods
-------------------
A categorical palette tops out around eight hues, and cycling them is what makes
a 17-series line chart unreadable.  So colour is never asked to carry method
identity across the whole set.  Instead:

* comparisons across all methods are ranked bars, heat maps or small multiples,
  where position or a single sequential ramp does the work;
* where lines are unavoidable (depth sweeps), the anchored family and the
  optimiser are coloured and directly labelled while the published baselines
  recede to grey, which is the composite encoding that keeps the comparison the
  figure is actually about legible;
* families (baseline / anchored / optimiser) and graph types are at most three
  categories, and those do use the validated hues.

Sequential quantities use one hue light to dark.  Signed quantities (a method
minus LogINTERP, a win rate minus one half) use the two-hue diverging map with a
neutral grey midpoint, never a rainbow.
"""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex, to_rgb

__all__ = ["apply_style", "SURFACE", "INK", "INK2", "MUTED", "GRID", "AXIS",
           "SERIES", "CMAP_AR", "CMAP_DIVERGING", "CMAP_CONTEXT", "HALO",
           "family_colour", "method_style", "depth_ramp", "clean_legend",
           "FAMILY_COLOUR", "PROTOCOL_COLOUR", "savefig", "nice_grid"]

# ---------------------------------------------------------------- palette
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5",
             "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
GRAY_RAMP = ["#fcfcfb", "#f0efec", "#e1e0d9", "#c3c2b7", "#a3a29b", "#898781", "#6b6a65", "#52514e"]

CMAP_AR = LinearSegmentedColormap.from_list("ar_blue", BLUE_RAMP)
CMAP_CONTEXT = LinearSegmentedColormap.from_list("ar_gray", GRAY_RAMP)
#: two hues with a neutral midpoint -- for signed quantities only
CMAP_DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red",
                                                   ["#2a78d6", "#f0efec", "#e34948"])
HALO = [pe.withStroke(linewidth=3, foreground=SURFACE)]

#: at most three categories, so the validated hues are safe here
FAMILY_COLOUR = {"anchored": SERIES[0], "baseline": MUTED, "optimiser": SERIES[1]}
PROTOCOL_COLOUR = {"Sampling": SERIES[0], "Optimised": SERIES[1]}
GRAPH_COLOUR = {"3-regular": SERIES[0], "weighted-3-regular": SERIES[1],
                "erdos-renyi": SERIES[2]}

#: the rules that carry the study's claim, drawn in colour; everything else recedes
HIGHLIGHT = ["BayesInt", "BayesInt-TS", "A-LogINTERP", "A-LogINTERP-P",
             "A-LogINTERP-BMA", "LogINTERP", "RAMP", "COBYLA"]
_HL_COLOUR = {
    "BayesInt": SERIES[0], "BayesInt-TS": SERIES[6], "A-LogINTERP": SERIES[2],
    "A-LogINTERP-P": SERIES[5], "A-LogINTERP-BMA": SERIES[3],
    "LogINTERP": INK, "RAMP": SERIES[4], "COBYLA": SERIES[1],
}
_HL_MARKER = {"BayesInt": "o", "BayesInt-TS": "P", "A-LogINTERP": "s",
              "A-LogINTERP-P": "D", "A-LogINTERP-BMA": "^", "LogINTERP": "v",
              "RAMP": "X", "COBYLA": "*"}


def apply_style() -> None:
    """Install the house rcParams.  Recessive grid and axes, thin marks."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
        "axes.titlecolor": INK, "text.color": INK,
        "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round", "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": "semibold",
        "legend.frameon": False, "legend.fontsize": 8.5,
        "figure.dpi": 110, "savefig.dpi": 150, "image.interpolation": "nearest",
        "savefig.bbox": "tight",
    })
    mpl.rcParams["axes.prop_cycle"] = mpl.cycler(color=SERIES)


def family_colour(family: str) -> str:
    return FAMILY_COLOUR.get(family, MUTED)


def method_style(method: str, highlight_only: bool = True) -> dict:
    """Line style for a method: coloured and marked if it carries the claim.

    Everything else is drawn thin and grey, so a depth sweep over 17 methods
    still reads as a comparison of the few that matter against a band of the
    rest.
    """
    base = method.split("[")[0]
    if base in _HL_COLOUR:
        return dict(color=_HL_COLOUR[base], lw=2.0, marker=_HL_MARKER[base],
                    ms=6, mec=SURFACE, mew=0.9, zorder=3,
                    ls="--" if "[" in method else "-")
    if highlight_only:
        return dict(color=MUTED, lw=1.0, alpha=0.55, marker=None, zorder=1)
    return dict(color=MUTED, lw=1.4, marker=".", ms=4, zorder=2)


def depth_ramp(n: int):
    """``n`` ordinal steps of the blue ramp, light (shallow) to dark (deep)."""
    return [to_hex(c) for c in CMAP_AR(np.linspace(0.25, 0.95, max(n, 1)))]


def clean_legend(ax, **kw):
    leg = ax.legend(**kw)
    for t in leg.get_texts():
        t.set_color(INK2)
    return leg


def nice_grid(ax, axis: str = "both") -> None:
    ax.set_axisbelow(True)
    ax.grid(True, axis=axis, color=GRID, lw=0.7)


def savefig(fig, path, close: bool = True) -> str:
    fig.savefig(path)
    if close:
        plt.close(fig)
    return str(path)
