#!/usr/bin/env python3
"""
make_plots.py -- every comparison figure, from a run directory.

    python make_plots.py results/main                     # all figures
    python make_plots.py results/main --list              # what it can draw
    python make_plots.py results/main --only ranking pareto gamma_beta_trend
    python make_plots.py results/main --group compare schedule
    python make_plots.py results/main --format png --dpi 200
    python make_plots.py results/main --no-landscapes     # skip the ones that re-simulate
    python make_plots.py results/main --out figures/paper

Figures land in ``<run>/figures`` unless ``--out`` says otherwise.

Groups
------
    schedule   what the angles look like: profiles, trends, the time axis
    compare    method against method: rankings, heat maps, win rates, ECDFs
    protocol   Sampling against Optimised: cost, convergence, the Pareto front
    sampler    the draws themselves: endpoint search, budget, selection value
    instance   the problem, its calibration, and a one-page overview
    landscape  the figures ported from the prototype that re-evaluate circuits

Requirements: numpy, pandas, matplotlib.  networkx is optional and used by one
figure.  qiskit is not needed even for the landscape group, which uses the exact
numpy backend of ``engine.py``.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib                                                        # noqa: E402

matplotlib.use("Agg")

from siqaoa.figdata import Results                                       # noqa: E402
from siqaoa.figures import FIGURES, render                               # noqa: E402
from siqaoa.figstyle import apply_style                                  # noqa: E402

GROUP_ORDER = ["instance", "schedule", "compare", "protocol", "sampler", "landscape"]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", default="results/main",
                    help="the run directory written by run_study.py")
    ap.add_argument("--out", default=None, help="where to write (default: <run>/figures)")
    ap.add_argument("--list", action="store_true", help="list the figures and exit")
    ap.add_argument("--only", nargs="+", default=None, help="draw only these figures")
    ap.add_argument("--group", nargs="+", default=None, choices=GROUP_ORDER,
                    help="draw only these groups")
    ap.add_argument("--no-landscapes", action="store_true",
                    help="skip the group that re-evaluates circuits")
    ap.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    ap.add_argument("--dpi", type=int, default=150)

    s = ap.add_argument_group("figure options")
    s.add_argument("--trend-method", default="COBYLA",
                   help="method whose angles the schedule figures show (default: COBYLA, "
                        "the optimised reference)")
    s.add_argument("--trend-n", type=int, default=None,
                   help="graph size for the schedule and landscape figures")
    s.add_argument("--graph-type", default=None,
                   help="graph type for the single-panel figures")
    s.add_argument("--search-method", default="RAMP",
                   help="method used to score the draws in the endpoint-search figure")
    s.add_argument("--raw-angles", action="store_true",
                   help="plot the angles exactly as recorded instead of folding them "
                        "into the symmetry-canonical domain first; the fold is what "
                        "makes a per-layer box plot meaningful on unweighted graphs")
    s.add_argument("--landscape-res", type=int, default=None,
                   help="grid resolution of the landscape figures (default: per figure)")
    s.add_argument("--levels", type=float, nargs="+", default=None,
                   help="quality thresholds for the overlap and flatness figures")
    return ap


def main() -> None:
    args = build_parser().parse_args()

    if args.list:
        print(f"{'figure':<22} {'group':<10} description")
        print("-" * 104)
        for g in GROUP_ORDER:
            for name, spec in FIGURES.items():
                if spec.group == g:
                    print(f"{name:<22} {spec.group:<10} {spec.description}")
        return

    res = Results(args.run)
    out = args.out or os.path.join(res.path, "figures")
    os.makedirs(out, exist_ok=True)

    apply_style()
    matplotlib.rcParams["savefig.dpi"] = args.dpi

    opts = dict(format=args.format, trend_method=args.trend_method,
                trend_n=args.trend_n, graph_type=args.graph_type,
                search_method=args.search_method, canonical=not args.raw_angles)
    if args.landscape_res:
        opts["landscape_res"] = args.landscape_res
    if args.levels:
        opts["levels"] = tuple(args.levels)

    names = list(FIGURES)
    if args.group:
        names = [n for n in names if FIGURES[n].group in args.group]
    if args.only:
        unknown = [n for n in args.only if n not in FIGURES]
        if unknown:
            raise SystemExit(f"unknown figure(s) {unknown}; try --list")
        names = [n for n in args.only]
    if args.no_landscapes:
        names = [n for n in names if not FIGURES[n].needs_engine]
    names.sort(key=lambda n: (GROUP_ORDER.index(FIGURES[n].group), n))

    print(res.describe())
    print(f"\ndrawing {len(names)} figure(s) into {out}\n")

    written, skipped, failed = [], [], []
    t0 = time.time()
    for name in names:
        t1 = time.time()
        try:
            paths = render(name, res, out, opts)
        except Exception as exc:
            failed.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  FAIL  {name:<22} {type(exc).__name__}: {exc}")
            if os.environ.get("SIQAOA_DEBUG"):
                traceback.print_exc()
            continue
        if not paths:
            skipped.append(name)
            print(f"  skip  {name:<22} (nothing in this run to draw)")
            continue
        written += paths
        for p in paths:
            print(f"  ok    {name:<22} {os.path.basename(p):<38} {time.time() - t1:5.1f}s")

    print(f"\n{len(written)} figure(s) in {time.time() - t0:.1f}s -> {out}")
    if skipped:
        print(f"skipped (no data): {', '.join(skipped)}")
    if failed:
        print("failed:")
        for name, err in failed:
            print(f"  {name}: {err}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
