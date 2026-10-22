#!/usr/bin/env python3
"""
run_study.py -- the siQAOA benchmark driver.

    # the full study (the defaults are the grid in the brief)
    python run_study.py --workers 64 --out results/main

    # one graph type, one size, fewer draws
    python run_study.py --graph-types 3-regular --nodes 12 --samples 32 --out results/quick

    # the Sampling track only, with the control prior, to price the hypothesis
    python run_study.py --tracks sampling --prior uniform-box --out results/control

    # what the calibration is worth: the same study without it
    python run_study.py --tracks sampling --no-calibrate --out results/uncalibrated

    # the gamma-endpoint ablation: pi vs pi/mean(w) vs pi/sigma_E
    python run_study.py --ablate-anchor --tracks sampling --out results/anchor

    # rebuild the tables from an existing run without recomputing anything
    python run_study.py --report-only --out results/main

Runs are resumable: rerun the same command and finished tasks are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from siqaoa.instances import GRAPH_TYPES                                  # noqa: E402
from siqaoa.priors import PRIORS                                          # noqa: E402
from siqaoa.report import write_reports                                   # noqa: E402
from siqaoa.rules import DEFAULT_RULES, RULES, variant_label              # noqa: E402
from siqaoa.runner import run_study                                       # noqa: E402
from siqaoa.study import StudyConfig                                      # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    g = ap.add_argument_group("grid")
    g.add_argument("--nodes", type=int, nargs="+", default=[12, 16, 18],
                   help="qubits / graph nodes (default: 12 16 18)")
    g.add_argument("--depths", type=int, nargs="+", default=[4, 10, 16, 22, 28, 34, 40],
                   help="QAOA depths p (default: 4 10 16 22 28 34 40)")
    g.add_argument("--graph-types", nargs="+", default=list(GRAPH_TYPES),
                   choices=list(GRAPH_TYPES))
    g.add_argument("--instances", type=int, default=10, help="instances per (type, n)")
    g.add_argument("--er-p", type=float, default=0.5, help="edge probability for erdos-renyi")
    g.add_argument("--seed", type=int, default=2026)

    t = ap.add_argument_group("tracks")
    t.add_argument("--tracks", nargs="+", default=["optimised", "sampling"],
                   choices=["optimised", "sampling"])
    t.add_argument("--samples", type=int, default=64,
                   help="S: prior draws per instance in the Sampling track")
    t.add_argument("--prior", default="anchored-ramp", choices=list(PRIORS))
    t.add_argument("--prior-depths", type=int, nargs="+", default=[1, 2, 3],
                   help="depths of the sampled base sets (default: 1 2 3)")
    t.add_argument("--prior-jitter", type=float, default=0.08)
    t.add_argument("--prior-shape", type=float, default=0.12,
                   help="spread of the ramp's shape exponent")
    t.add_argument("--kappa-gamma-range", type=float, nargs=2, default=[0.35, 1.60],
                   metavar=("LO", "HI"),
                   help="log-uniform range of gamma_end / reference, searched per draw")
    t.add_argument("--kappa-beta-range", type=float, nargs=2, default=[0.20, 1.10],
                   metavar=("LO", "HI"),
                   help="log-uniform range of beta_end / (pi/2), searched per draw")
    t.add_argument("--no-stratified", action="store_true",
                   help="draw the endpoint scales independently instead of by Latin hypercube")
    t.add_argument("--methods", nargs="+", default=None,
                   help=f"subset of rules to run; choose from {sorted(RULES)}")
    t.add_argument("--save-all-angles", action="store_true",
                   help="store the angles of every draw, not only the best (large)")

    d = ap.add_argument_group("adaptive sampler (Sampling track)")
    d.add_argument("--no-adaptive", action="store_true",
                   help="do not run the two-stage adaptive sampler; leaves only the "
                        "16 one-shot rules")
    d.add_argument("--adaptive-budget", type=int, default=256,
                   help="circuits the adaptive sampler spends per instance and depth")
    d.add_argument("--adaptive-stages", type=int, default=2,
                   help="draw-select-refit rounds; 1 is one-shot, 2 is the default, "
                        "4-6 measured about +0.0025 AR better on weighted graphs")
    d.add_argument("--adaptive-harmonics", type=int, default=2,
                   help="K anchor-preserving sine harmonics added to the ramp; raise "
                        "only together with --adaptive-stages")
    d.add_argument("--adaptive-amp", type=float, default=0.25)
    d.add_argument("--adaptive-elite", type=float, default=0.15)

    c = ap.add_argument_group("endpoint calibration (Sampling track)")
    c.add_argument("--no-calibrate", action="store_true",
                   help="skip the calibration phase and use the global --kappa-*-range")
    c.add_argument("--cal-instances", type=int, default=3,
                   help="held-out instances per (graph type, n) used to measure the "
                        "endpoint scales; they are never scored")
    c.add_argument("--cal-grid", type=int, nargs=2, default=[24, 18], metavar=("NG", "NB"),
                   help="coarse scan grid; refinement rounds follow")
    c.add_argument("--cal-refine", type=int, default=2, help="refinement rounds")
    c.add_argument("--cal-width", type=float, nargs=2, default=[1.80, 2.60],
                   metavar=("F_MIN", "F_MAX"),
                   help="narrowest and widest multiplicative search range around the "
                        "measured centre; f ~ 2 measured best, and a narrow box is "
                        "worse than no calibration at all")

    a = ap.add_argument_group("anchors")
    a.add_argument("--anchor", default="auto", choices=["auto", "pi", "wbar", "sigma"],
                   help="reference scale for gamma_end (default: auto = pi/sigma_E, "
                        "which calibrate_anchors.py measures to be the right normaliser)")
    a.add_argument("--kappa-gamma", type=float, default=1.0,
                   help="fixed multiplier on the reference gamma_end; the Sampling "
                        "track normally searches this per draw instead")
    a.add_argument("--kappa-beta", type=float, default=1.0,
                   help="fixed multiplier on beta_end = pi/2")
    a.add_argument("--ablate-anchor", action="store_true",
                   help="run the study once per gamma_end convention, into <out>/anchor-<name>")

    o = ap.add_argument_group("optimised track")
    o.add_argument("--optimizer", default="COBYLA",
                   choices=["COBYLA", "Nelder-Mead", "Powell", "L-BFGS-B"])
    o.add_argument("--ladder", default="sweep", choices=["sweep", "full"],
                   help="'sweep': one run per reported depth; 'full': one per intermediate depth")
    o.add_argument("--budget-scale", type=int, default=200,
                   help="circuit evaluations per depth = budget-scale * p")
    o.add_argument("--budget-cap", type=int, default=20000)
    o.add_argument("--opt-restarts", type=int, default=2, help="random restarts at p = 1")
    o.add_argument("--trace-max", type=int, default=256,
                   help="max saved points of the optimisation trajectory per depth")

    e = ap.add_argument_group("execution")
    e.add_argument("--workers", type=int, default=8, help="1..64")
    e.add_argument("--backend", default="auto", choices=["auto", "numba", "qiskit", "numpy"],
                   help="simulator. 'auto' (the default) uses the numba kernels when "
                        "numba is installed and falls back to qiskit otherwise. All "
                        "backends are the same model: tests/test_engine.py asserts they "
                        "agree with Aer to 1e-10, and measured agreement is ~1e-16. "
                        "numba is 3-7x faster than qiskit at the sizes in the grid.")
    e.add_argument("--max-batch", type=int, default=2048)
    e.add_argument("--out", default="results/main")
    e.add_argument("--verbose", "-v", type=int, default=1, choices=[0, 1, 2])
    e.add_argument("--status-every", type=float, default=60.0)
    e.add_argument("--report-only", action="store_true",
                   help="rebuild the tables from an existing --out and exit")
    e.add_argument("--list-methods", action="store_true")
    return ap


def resolve_backend(name: str) -> str:
    """Turn ``auto`` into a concrete backend, and compile the kernels once.

    The compile happens in the parent, before the worker pool forks, for two
    reasons: the workers then inherit the compiled code instead of each paying
    for it, and ``cache=True`` has written it to ``__pycache__`` by the time a
    spawned worker looks.
    """
    if name not in ("auto", "numba"):
        return name
    from siqaoa import kernels
    if not kernels.available():
        if name == "numba":
            raise SystemExit("--backend numba needs numba installed (pip install numba); "
                             f"the import failed with: {kernels.NUMBA_ERROR}")
        print("backend: numba not installed, falling back to qiskit "
              "(pip install numba is worth 3-7x here)")
        return "qiskit"
    print(f"backend: numba, kernels compiled in {kernels.warmup():.1f}s")
    return "numba"


def config_from_args(args, out: str | None = None, anchor: str | None = None) -> StudyConfig:
    rules = tuple(DEFAULT_RULES)
    if args.methods:
        wanted = set(args.methods)
        rules = tuple((n, c) for n, c in DEFAULT_RULES
                      if n in wanted or variant_label(n, c) in wanted)
        if not rules:
            raise SystemExit(f"no rule matched {sorted(wanted)}; known rules: {sorted(RULES)}")
    return StudyConfig(
        nodes=tuple(args.nodes), depths=tuple(args.depths),
        graph_types=tuple(args.graph_types), n_instances=args.instances,
        er_p=args.er_p, seed=args.seed, tracks=tuple(args.tracks),
        n_samples=args.samples, prior=args.prior, prior_depths=tuple(args.prior_depths),
        prior_s_jitter=args.prior_jitter, prior_s_shape=args.prior_shape,
        prior_kappa_gamma_range=tuple(args.kappa_gamma_range),
        prior_kappa_beta_range=tuple(args.kappa_beta_range),
        prior_stratified=not args.no_stratified,
        adaptive=not args.no_adaptive, adaptive_budget=args.adaptive_budget,
        adaptive_stages=args.adaptive_stages, adaptive_harmonics=args.adaptive_harmonics,
        adaptive_amp=args.adaptive_amp, adaptive_elite=args.adaptive_elite,
        calibrate=not args.no_calibrate, cal_instances=args.cal_instances,
        cal_grid=tuple(args.cal_grid), cal_refine=args.cal_refine,
        cal_f_min=args.cal_width[0], cal_f_max=args.cal_width[1],
        rules=rules, save_all_angles=args.save_all_angles,
        anchor=anchor or args.anchor, kappa_gamma=args.kappa_gamma, kappa_beta=args.kappa_beta,
        optimizer=args.optimizer, ladder=args.ladder, budget_scale=args.budget_scale,
        budget_cap=args.budget_cap, opt_restarts=args.opt_restarts, trace_max=args.trace_max,
        backend=args.backend, workers=args.workers, out=out or args.out,
        verbose=args.verbose, status_every=args.status_every, max_batch=args.max_batch,
    )


def main() -> None:
    args = build_parser().parse_args()

    if args.list_methods:
        print(f"{'rule':<18} {'family':<10} reference")
        for name, cls in sorted(RULES.items()):
            print(f"{name:<18} {cls.family:<10} {cls.citation}")
        print("\ndefault benchmark set:")
        for n, c in DEFAULT_RULES:
            print(f"  {variant_label(n, c)}")
        return

    if args.report_only:
        write_reports(args.out)
        return

    args.backend = resolve_backend(args.backend)

    if args.ablate_anchor:
        for conv in ("pi", "wbar", "sigma"):
            out = os.path.join(args.out, f"anchor-{conv}")
            print(f"\n=== gamma_end convention: {conv} -> {out} ===")
            cfg = config_from_args(args, out=out, anchor=conv)
            run_study(cfg)
            write_reports(out)
        return

    cfg = config_from_args(args)
    run_study(cfg)
    write_reports(cfg.out)


if __name__ == "__main__":
    main()
