#!/usr/bin/env python3
"""
run_qoblib.py -- the siQAOA benchmark on QOBLIB: MIP -> QUBO/HUBO -> QAOA.

Every QOBLIB model file is read as the MIP it is, mapped with pylotus5
(codebase_v5) -- or, for LABS, by substituting the defined c_k variables out,
which gives the native quartic cost on N qubits -- and every instance that fits
an exact 2^n statevector is run through the same two protocols as
run_study.py: the COBYLA INTERP ladder (Optimised) and the 16 one-shot rules
plus the adaptive siQAOA sampler (Sampling).  Ground truth is exact: every
instance is enumerated, its ground states are decoded back to the MIP and
checked against QOBLIB's best-known value.

    # what would run, and why the rest of QOBLIB does not
    python run_qoblib.py --list-instances

    # the full benchmark (defaults: 8..20 qubits, p = 4 10 16 22 28 34 40)
    python run_qoblib.py --workers 64 --out results/qoblib

    # one family, a quick shape of the result
    python run_qoblib.py --families 02-labs --max-qubits 14 --depths 4 10 \\
                         --budget-scale 100 --out results/qoblib_labs

    # the Sampling track only, calibrated on neighbouring LABS lengths
    python run_qoblib.py --tracks sampling --cal-window 2 --out results/qoblib_cal2

    # LABS as QUBO (Rosenberg products) instead of the native quartic cost
    python run_qoblib.py --families 02-labs --hubo off --out results/qoblib_labs_qubo

    # rebuild the tables from an existing run
    python run_qoblib.py --report-only --out results/qoblib

Runs are resumable: rerun the same command and finished tasks are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from siqaoa.priors import PRIORS                                          # noqa: E402
from siqaoa.rules import DEFAULT_RULES, RULES, variant_label              # noqa: E402

from siqaoa_qoblib.study import QoblibConfig                              # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    q = ap.add_argument_group("QOBLIB instances")
    q.add_argument("--qoblib-root", default="",
                   help="QOBLIB checkout (default: $QOBLIB_ROOT, then a 'QOBLIB-main' "
                        "folder above this script)")
    q.add_argument("--pylotus5", default="",
                   help="codebase_v5 directory holding pylotus5 (default: $PYLOTUS5_PATH, "
                        "then a 'codebase_v5' folder above this script)")
    q.add_argument("--families", nargs="+", default=[],
                   help="families to include, by folder or number, e.g. 01-marketsplit 02 07")
    q.add_argument("--models", nargs="+", default=[],
                   help="formulation folders to include, e.g. binary_linear integer")
    q.add_argument("--pattern", default="", help="regex on family/model[/subset]/instance")
    q.add_argument("--min-qubits", type=int, default=8,
                   help="smallest mapped instance to run (default 8)")
    q.add_argument("--max-qubits", type=int, default=20,
                   help="largest mapped instance to run; the statevector and the ground "
                        "truth are both 2^n (default 20, hard ceiling 28)")
    q.add_argument("--policy", default="tight", choices=["tight", "generic"],
                   help="pylotus5 conversion policy (default tight: presolve reductions "
                        "and slack-free penalties)")
    q.add_argument("--hubo", default="auto", choices=["auto", "off"],
                   help="'auto': substitute variables defined by an equality, giving a "
                        "higher-order cost with no penalty (LABS: N qubits, quartic); "
                        "'off': always pylotus5's QUBO")
    q.add_argument("--penalty-factor", type=float, default=1.0,
                   help="multiplies pylotus5's penalty weight lambda (1 is provably exact; "
                        "below 1 is an ablation, and instances whose ground state is then "
                        "infeasible are flagged penalty_exact = False)")
    q.add_argument("--keep-separable", action="store_true",
                   help="also run instances with no multi-qubit term (presolve-decided)")
    q.add_argument("--scan-max-kb", type=int, default=256,
                   help="parse LP files up to this size to count qubits; larger ones take "
                        "the count from codebase_v5/results/qubo_summary.csv")

    g = ap.add_argument_group("grid")
    g.add_argument("--depths", type=int, nargs="+", default=[16, 32, 48],
                   help="QAOA depths p (default: 4 10 16 22 28 34 40, as run_study.py)")
    g.add_argument("--seed", type=int, default=2026)

    t = ap.add_argument_group("tracks (as run_study.py)")
    t.add_argument("--tracks", nargs="+", default=["optimised", "sampling"],
                   choices=["optimised", "sampling"])
    t.add_argument("--samples", type=int, default=64,
                   help="S: prior draws per instance in the Sampling track")
    t.add_argument("--prior", default="anchored-ramp", choices=list(PRIORS))
    t.add_argument("--prior-depths", type=int, nargs="+", default=[1, 2, 3])
    t.add_argument("--prior-jitter", type=float, default=0.08)
    t.add_argument("--prior-shape", type=float, default=0.12)
    t.add_argument("--kappa-gamma-range", type=float, nargs=2, default=[0.35, 1.60],
                   metavar=("LO", "HI"),
                   help="global range of gamma_end / (pi/sigma_E); used by uncalibrated targets")
    t.add_argument("--kappa-beta-range", type=float, nargs=2, default=[0.20, 1.10],
                   metavar=("LO", "HI"))
    t.add_argument("--no-stratified", action="store_true")
    t.add_argument("--methods", nargs="+", default=None,
                   help=f"subset of rules; choose from {sorted(RULES)}")
    t.add_argument("--save-all-angles", action="store_true")

    d = ap.add_argument_group("adaptive sampler, siQAOA (Sampling track)")
    d.add_argument("--no-adaptive", action="store_true")
    d.add_argument("--adaptive-budget", type=int, default=256)
    d.add_argument("--adaptive-stages", type=int, default=2)
    d.add_argument("--adaptive-harmonics", type=int, default=2)
    d.add_argument("--adaptive-amp", type=float, default=0.25)
    d.add_argument("--adaptive-elite", type=float, default=0.15)

    c = ap.add_argument_group("calibration (leave-one-out within a QOBLIB class)")
    c.add_argument("--no-calibrate", action="store_true",
                   help="skip the phase; every target uses the global kappa ranges")
    c.add_argument("--cal-window", type=int, default=0,
                   help="held-out sources are the other instances of the class within this "
                        "many qubits (default 0: same size; LABS needs >= 1 to calibrate)")
    c.add_argument("--cal-grid", type=int, nargs=2, default=[24, 18], metavar=("NG", "NB"))
    c.add_argument("--cal-refine", type=int, default=2)
    c.add_argument("--cal-width", type=float, nargs=2, default=[1.80, 2.60],
                   metavar=("F_MIN", "F_MAX"))
    c.add_argument("--cal-gamma-span", type=float, nargs=2, default=[0.20, 2.5],
                   metavar=("LO", "HI"),
                   help="coarse scan range of kappa_gamma (siqaoa's MaxCut default). A scan "
                        "optimum near HI is flagged edge_gamma in calibration.json; widen "
                        "it then")
    c.add_argument("--cal-beta-span", type=float, nargs=2, default=[0.05, 1.3],
                   metavar=("LO", "HI"))

    a = ap.add_argument_group("anchors")
    a.add_argument("--anchor", default="auto", choices=["auto", "pi", "wbar", "sigma"],
                   help="gamma_end reference (auto = pi/sigma_E; the cost is normalised to "
                        "sigma_E = 1, so all four coincide at pi except 'wbar')")
    a.add_argument("--kappa-gamma", type=float, default=1.0)
    a.add_argument("--kappa-beta", type=float, default=1.0)

    o = ap.add_argument_group("optimised track (as run_study.py)")
    o.add_argument("--optimizer", default="COBYLA",
                   choices=["COBYLA", "Nelder-Mead", "Powell", "L-BFGS-B"])
    o.add_argument("--ladder", default="sweep", choices=["sweep", "full"])
    o.add_argument("--budget-scale", type=int, default=200)
    o.add_argument("--budget-cap", type=int, default=20000)
    o.add_argument("--opt-restarts", type=int, default=2)
    o.add_argument("--trace-max", type=int, default=256)

    m = ap.add_argument_group("metrics")
    m.add_argument("--shots", type=int, default=1024,
                   help="shot count for p_hit_shots, the chance of seeing a MIP optimum")

    e = ap.add_argument_group("execution")
    e.add_argument("--workers", type=int, default=8, help="1..64")
    e.add_argument("--backend", default="auto", choices=["auto", "numba", "numpy"],
                   help="auto = numba when installed, else numpy. The QOBLIB cost is a "
                        "general diagonal (fields, penalties, quartic LABS terms), which "
                        "only these two backends apply exactly; the circuit itself is "
                        "cross-checked against Qiskit in tests/test_qoblib.py")
    e.add_argument("--max-batch", type=int, default=2048)
    e.add_argument("--out", default="results/qoblib")
    e.add_argument("--verbose", "-v", type=int, default=1, choices=[0, 1, 2])
    e.add_argument("--status-every", type=float, default=60.0)
    e.add_argument("--report-only", action="store_true",
                   help="rebuild the tables from an existing --out and exit")
    e.add_argument("--list-instances", action="store_true",
                   help="size and map every QOBLIB file, print what would run, write "
                        "<out>/coverage.csv, and exit")
    e.add_argument("--list-methods", action="store_true")
    return ap


def resolve_backend(name: str) -> str:
    """``auto`` -> numba if importable, else numpy; compile the kernels once here."""
    if name == "numpy":
        return name
    from siqaoa import kernels
    if not kernels.available():
        if name == "numba":
            raise SystemExit("--backend numba needs numba (pip install numba); import "
                             f"failed with: {kernels.NUMBA_ERROR}")
        print("backend: numba not installed, using numpy (pip install numba is worth 3-5x)")
        return "numpy"
    print(f"backend: numba, kernels compiled in {kernels.warmup():.1f}s")
    return "numba"


def config_from_args(args) -> QoblibConfig:
    from siqaoa_qoblib.paths import find_pylotus5, find_qoblib

    rules = tuple(DEFAULT_RULES)
    if args.methods:
        wanted = set(args.methods)
        rules = tuple((n, c) for n, c in DEFAULT_RULES
                      if n in wanted or variant_label(n, c) in wanted)
        if not rules:
            raise SystemExit(f"no rule matched {sorted(wanted)}; known rules: {sorted(RULES)}")
    # resolve both locations now, so every worker (spawned or forked) uses the same
    qroot = find_qoblib(args.qoblib_root or None)
    p5 = find_pylotus5(args.pylotus5 or None)
    fams = []
    for f in args.families:
        fams.append(f if "-" in f else f.zfill(2))
    return QoblibConfig(
        qoblib_root=qroot, pylotus5_path=p5, families=tuple(fams),
        models=tuple(args.models), pattern=args.pattern, policy=args.policy,
        hubo=args.hubo, penalty_factor=args.penalty_factor, min_qubits=args.min_qubits,
        max_qubits=args.max_qubits, keep_separable=args.keep_separable,
        scan_max_kb=args.scan_max_kb,
        depths=tuple(args.depths), seed=args.seed, tracks=tuple(args.tracks),
        n_samples=args.samples, prior=args.prior, prior_depths=tuple(args.prior_depths),
        prior_s_jitter=args.prior_jitter, prior_s_shape=args.prior_shape,
        prior_kappa_gamma_range=tuple(args.kappa_gamma_range),
        prior_kappa_beta_range=tuple(args.kappa_beta_range),
        prior_stratified=not args.no_stratified, rules=rules,
        save_all_angles=args.save_all_angles,
        adaptive=not args.no_adaptive, adaptive_budget=args.adaptive_budget,
        adaptive_stages=args.adaptive_stages, adaptive_harmonics=args.adaptive_harmonics,
        adaptive_amp=args.adaptive_amp, adaptive_elite=args.adaptive_elite,
        calibrate=not args.no_calibrate, cal_window=args.cal_window,
        cal_grid=tuple(args.cal_grid), cal_refine=args.cal_refine,
        cal_f_min=args.cal_width[0], cal_f_max=args.cal_width[1],
        cal_gamma_span=tuple(args.cal_gamma_span), cal_beta_span=tuple(args.cal_beta_span),
        anchor=args.anchor, kappa_gamma=args.kappa_gamma, kappa_beta=args.kappa_beta,
        optimizer=args.optimizer, ladder=args.ladder, budget_scale=args.budget_scale,
        budget_cap=args.budget_cap, opt_restarts=args.opt_restarts,
        trace_max=args.trace_max, shots=args.shots,
        backend=args.backend, workers=args.workers, out=args.out, verbose=args.verbose,
        status_every=args.status_every, max_batch=args.max_batch)


def main() -> None:
    args = build_parser().parse_args()

    if args.list_methods:
        print(f"{'rule':<18} {'family':<10} reference")
        for name, cls in sorted(RULES.items()):
            print(f"{name:<18} {cls.family:<10} {cls.citation}")
        print(f"{'siQAOA':<18} {'adaptive':<10} this work (the two-stage anchored sampler)")
        print(f"{'COBYLA':<18} {'optimiser':<10} Optimised track, INTERP ladder")
        print("\ndefault Sampling-track rule set:")
        for n, c in DEFAULT_RULES:
            print(f"  {variant_label(n, c)}")
        return

    from siqaoa_qoblib.report import write_qoblib_reports

    if args.report_only:
        write_qoblib_reports(args.out)
        return

    if args.list_instances:
        from siqaoa_qoblib.catalog import coverage_text, write_coverage
        from siqaoa_qoblib.runner import prepare_instances

        cfg = config_from_args(args)
        records, coverage = prepare_instances(cfg)
        os.makedirs(cfg.out, exist_ok=True)
        write_coverage(os.path.join(cfg.out, "coverage.csv"), coverage)
        print("\n" + coverage_text(coverage))
        print(f"\n{'class':<46} {'instance':<34} {'enc':<5} {'n':>3} {'terms':>6} "
              f"{'deg':>3} {'optimum':>9} {'QOBLIB':>8}")
        for r in records:
            m = r["meta"]
            bk = "--" if m.get("bkv") is None else (f"{m['bkv']:g}" + ("" if m.get("bkv_match") else "!"))
            print(f"{r['class_key']:<46} {r['name']:<34} {r['encoding']:<5} {r['n']:>3} "
                  f"{m.get('n_terms', 0):>6} {m.get('max_degree', 0):>3} "
                  f"{m.get('mip_opt'):>9g} {bk:>8}")
        print(f"\n{len(records)} instance(s); coverage written to "
              f"{os.path.join(cfg.out, 'coverage.csv')}")
        return

    args.backend = resolve_backend(args.backend)
    cfg = config_from_args(args)
    from siqaoa_qoblib.runner import run_qoblib_study
    run_qoblib_study(cfg)
    write_qoblib_reports(cfg.out)


if __name__ == "__main__":
    main()
