"""
common.py -- the method registry, the plot style, and the loaders.

One place decides which methods this analysis draws, what colour and marker
each one gets, and in what order they appear in every legend and every table.
The rule the whole package obeys:

    siQAOA is red and drawn on top; COBYLA is black and dashed; every
    one-shot schedule rule gets its own colour and its own marker.

Only the ten series below are drawn.  The run also contains RAMP and the
anchored/Bayesian variants (A-LogINTERP*, BayesInt*); they are read from the
same files but excluded here, so a figure never silently changes meaning when
a different run is passed in.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

__all__ = [
    "Series", "SERIES", "METHODS", "RULES", "BASELINES", "SIQAOA", "COBYLA",
    "style_of", "label_of", "order_of", "use_style", "load_run", "Run",
    "FIGSIZE", "save_figure", "cell_label", "pretty_p", "GRAPH_LABEL",
    "GRAPH_TEX", "plot_kwargs",
]

SIQAOA = "siQAOA"
COBYLA = "COBYLA"


@dataclass(frozen=True)
class Series:
    key: str            # the ``method`` string in records_flat.csv
    label: str          # how it appears in legends
    colour: str
    marker: str
    linestyle: str = "-"
    lw: float = 1.6
    ms: float = 5.5
    zorder: int = 3
    protocol: str = "Sampling"


#: drawn in this order, everywhere
SERIES = (
    Series("INTERP",       "INTERP",                "#1f77b4", "o"),
    Series("FOURIER",      "FOURIER",               "#ff7f0e", "s"),
    Series("LogINTERP",    "LogINTERP",             "#2ca02c", "^"),
    Series("dQA-CRAB[F]",  "dQA-CRAB [F]",          "#9467bd", "v"),
    Series("dQA-CRAB[C]",  "dQA-CRAB [C]",          "#8c564b", "<"),
    Series("LINXFER",      "LINXFER",               "#17becf", "D", ms=4.8),
    Series("LOTUS",        "LOTUS",                 "#7f7f7f", "P"),
    Series("IterInterp",   "Iterative Interp.",     "#e377c2", "X"),
    Series(SIQAOA,         "siQAOA (sampling)",     "#d62728", "*",
           lw=2.6, ms=11.0, zorder=10),
    Series(COBYLA,         "COBYLA (optimised)",    "#000000", "h",
           linestyle="--", lw=2.0, ms=5.5, zorder=9, protocol="Optimised"),
)

_BY_KEY = {s.key: s for s in SERIES}
METHODS = tuple(s.key for s in SERIES)
#: the one-shot expansion rules, i.e. everything that is neither siQAOA nor COBYLA
RULES = tuple(k for k in METHODS if k not in (SIQAOA, COBYLA))
#: everything siQAOA is compared against
BASELINES = tuple(k for k in METHODS if k != SIQAOA)

#: plain text, for matplotlib (which renders mathtext, not LaTeX)
GRAPH_LABEL = {
    "3-regular": "unweighted 3-regular",
    "weighted-3-regular": "weighted 3-regular",
    "erdos-renyi": "Erdos-Renyi, $q=0.5$",
}
#: the same names with the accents, for the document
GRAPH_TEX = {
    "3-regular": "unweighted 3-regular",
    "weighted-3-regular": "weighted 3-regular",
    "erdos-renyi": r"Erd\H{o}s--R\'enyi ($q=0.5$)",
}

FIGSIZE = (7.0, 4.4)


def style_of(method: str) -> Series:
    return _BY_KEY[method]


def label_of(method: str) -> str:
    return _BY_KEY[method].label


def order_of(method: str) -> int:
    return METHODS.index(method)


_ALIAS = {"ms": "markersize", "lw": "linewidth", "ls": "linestyle", "c": "color",
          "mec": "markeredgecolor", "mfc": "markerfacecolor", "mew": "markeredgewidth"}


def plot_kwargs(method: str, **over):
    """The full artist style for ``method``; keyword overrides win.

    Matplotlib refuses a call that carries both ``ms`` and ``markersize``, so
    the short forms are folded onto the long ones before the update.
    """
    s = _BY_KEY[method]
    kw = dict(color=s.colour, marker=s.marker, linestyle=s.linestyle,
              linewidth=s.lw, markersize=s.ms, zorder=s.zorder, label=s.label,
              markeredgecolor=s.colour, markerfacecolor="none"
              if method not in (SIQAOA, COBYLA) else s.colour,
              markeredgewidth=1.2)
    kw.update({_ALIAS.get(k, k): v for k, v in over.items()})
    return kw


def use_style() -> None:
    """A plain, journal-ish matplotlib style: serif text, thin frames, no grid noise."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 130,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 9.5,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "grid.linestyle": ":",
        "legend.fontsize": 8.2,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "0.75",
        "legend.handlelength": 2.4,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "lines.solid_capstyle": "round",
        "figure.autolayout": False,
    })


def pretty_p(p) -> str:
    return f"$p={int(p)}$"


def cell_label(n, p) -> str:
    return f"$n={int(n)}$, $p={int(p)}$"


# --------------------------------------------------------------------- loading
@dataclass
class Run:
    """Everything the figures read, loaded once."""

    path: str
    flat: pd.DataFrame            # records_flat.csv, restricted to SERIES
    study: dict
    trace: pd.DataFrame | None    # COBYLA best-so-far curves
    samples: pd.DataFrame | None  # one draw per row, the one-shot rules
    siq: pd.DataFrame | None      # one draw per row, siQAOA (with p_opt)
    extra: pd.DataFrame | None    # per-row evaluation accounting

    @property
    def nodes(self):
        return sorted(self.flat["n"].unique())

    @property
    def depths(self):
        return sorted(self.flat["p"].unique())

    @property
    def graph_types(self):
        order = ["3-regular", "weighted-3-regular", "erdos-renyi"]
        present = set(self.flat["graph_type"].unique())
        return [g for g in order if g in present] + sorted(present - set(order))

    @property
    def n_instances(self) -> int:
        return int(self.flat["instance"].nunique())

    def sub(self, method=None, n=None, p=None, graph_type=None) -> pd.DataFrame:
        d = self.flat
        if method is not None:
            d = d[d["method"] == method] if isinstance(method, str) \
                else d[d["method"].isin(method)]
        if n is not None:
            d = d[d["n"] == n]
        if p is not None:
            d = d[d["p"] == p]
        if graph_type is not None:
            d = d[d["graph_type"] == graph_type]
        return d

    def pivot(self, column: str, methods=METHODS) -> pd.DataFrame:
        """``column`` as a table indexed by task, one column per method.

        The index is (graph_type, n, p, instance), so every row is one QAOA
        problem solved by every method -- which is what makes the comparisons
        paired and the statistics honest.
        """
        d = self.flat[self.flat["method"].isin(methods)]
        t = d.pivot_table(index=["graph_type", "n", "p", "instance"],
                          columns="method", values=column, aggfunc="first")
        keep = [m for m in methods if m in t.columns]
        return t[keep].dropna(how="any")


def load_run(path: str, with_cache: bool = True) -> Run:
    """Read ``records_flat.csv``, ``study.json`` and, if built, the caches."""
    path = os.path.abspath(os.path.expanduser(path))
    flat = pd.read_csv(os.path.join(path, "records_flat.csv"))
    flat = flat[flat["method"].isin(METHODS) & (flat["status"] == "ok")].copy()
    flat["order"] = flat["method"].map(order_of)
    flat = flat.sort_values(["order", "graph_type", "n", "p", "instance"])
    with open(os.path.join(path, "study.json")) as fh:
        study = json.load(fh)

    trace = samples = siq = extra = None
    cdir = os.path.join(path, "analysis", "cache")
    if with_cache and os.path.isdir(cdir):
        def _rd(name, **kw):
            f = os.path.join(cdir, name)
            return pd.read_csv(f, **kw) if os.path.isfile(f) else None
        trace = _rd("cobyla_trace.csv.gz")
        samples = _rd("ar_samples.csv.gz")
        siq = _rd("siqaoa_samples.csv.gz")
        extra = _rd("row_extra.csv")
    return Run(path=path, flat=flat, study=study, trace=trace,
               samples=samples, siq=siq, extra=extra)


def save_figure(fig, outdir: str, name: str, formats=("pdf", "png")) -> list:
    os.makedirs(outdir, exist_ok=True)
    out = []
    for ext in formats:
        f = os.path.join(outdir, f"{name}.{ext}")
        fig.savefig(f)
        out.append(f)
    return out


def finite(x) -> np.ndarray:
    a = np.asarray(x, float)
    return a[np.isfinite(a)]
