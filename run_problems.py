#!/usr/bin/env python3
"""
run_problems.py -- the siQAOA benchmark on generated combinatorial problems.

``run_study.py`` benchmarks the schedule rules on MaxCut and ``run_qoblib.py``
on QOBLIB's MIP library.  This driver does the same on nine generated families,
so the comparison covers constrained graph problems, clause problems and dense
spin glasses rather than one cost structure.

    # MIS on all three ensembles, both ansaetze, a quick grid
    python run_problems.py --families mis --nodes 12 14 --depths 4 10 16 \
        --instances 5 --workers 8 --out results/mis

    # everything, the default grid
    python run_problems.py --families all --workers 32 --out results/problems-all

    # the penalty formulation only, for a clean cross-family comparison
    python run_problems.py --families all --mixers X --out results/penalty-only

    # how much the penalty weight matters: 1.0 is the tightest verified weight
    python run_problems.py --families mis --penalty-factor 4 --out results/heavy-penalty

    # what is available, and what each family is
    python run_problems.py --list-families
    python run_problems.py --list-methods

    # rebuild the tables from an existing run without recomputing anything
    python run_problems.py --report-only --out results/problems-all

Runs are resumable: rerun the same command and finished tasks are skipped.
The output directory is the same shape ``run_study.py`` writes, so
``make_analysis.py`` reads it without changes.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from siqaoa.priors import PRIORS                                      # noqa: E402
from siqaoa.rules import DEFAULT_RULES, RULES, variant_label          # noqa: E402
from siqaoa_problems.families import FAMILIES, list_families          # noqa: E402
from siqaoa_problems.mixers import MIXERS                             # noqa: E402
from siqaoa_problems.report import write_problem_reports              # noqa: E402
from siqaoa_problems.runner import run_problem_study                  # noqa: E402
from siqaoa_problems.study import ProblemConfig                       # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)

    g = ap.add_argument_group("problems")
    g.add_argument("--families", nargs="+", default=["mis"],
                   help="family keys, or 'all' (default: mis). --list-families to see them")
    g.add_argument("--ensembles", nargs="+", default=[],
                   help="restrict to these ensembles (default: every ensemble of every family)")
    g.add_argument("--mixers", nargs="+", default=["X", "constrained"],
                   help="'X' (penalised QUBO), 'constrained' (the family's own "
                        "feasibility-preserving mixer, where it has one), or a mixer by "
                        f"name: {', '.join(sorted(MIXERS))}. Default: X constrained")
    g.add_argument("--penalty-factor", type=float, default=1.0,
                   help="multiplier on the smallest verified penalty weight (default 1.0; "
                        "below 1 breaks the optimality guarantee on purpose)")

    d = ap.add_argument_group("family knobs")
    d.add_argument("--graph-density", type=float, default=0.35,
                   help="edge density for the MIS / vertex-cover ensembles")
    d.add_argument("--clique-density", type=float, default=0.60)
    d.add_argument("--planted-frac", type=float, default=0.35,
                   help="planted clique size as a fraction of n")
    d.add_argument("--unweighted", action="store_true",
                   help="unit vertex weights for MIS and vertex cover")
    d.add_argument("--cardinality", type=int, default=0,
                   help="portfolio K (default 0: n // 2)")
    d.add_argument("--risk-aversion", type=float, default=1.0)
    d.add_argument("--knapsack-ratio", type=float, default=0.5,
                   help="capacity as a fraction of the total weight")
    d.add_argument("--knapsack-weight-max", type=int, default=8)
    d.add_argument("--clause-ratio-2", type=float, default=3.0, help="m/n for 2-SAT")
    d.add_argument("--clause-ratio-3", type=float, default=4.26,
                   help="m/n for 3-SAT (4.26 is the satisfiability threshold)")
    d.add_argument("--npp-kappa", type=float, default=0.8,
                   help="number-partitioning bits/n; the transition is at 1")

    g = ap.add_argument_group("grid")
    g.add_argument("--nodes", type=int, nargs="+", default=[12, 14, 16],
                   help="qubits (default: 12 14 16)")
    g.add_argument("--depths", type=int, nargs="+", default=[4, 10, 16, 22, 28],
                   help="QAOA depths p (default: 4 10 16 22 28)")
    g.add_argument("--instances", type=int, default=10, help="instances per cell")
    g.add_argument("--seed", type=int, default=2026)

    t = ap.add_argument_group("tracks")
    t.add_argument("--tracks", nargs="+", default=["optimised", "sampling"],
                   choices=["optimised", "sampling"])
    t.add_argument("--samples", type=int, default=64,
                   help="prior draws per instance in the Sampling track")
    t.add_argument("--prior", default="anchored-ramp", choices=sorted(PRIORS))
    t.add_argument("--rules", nargs="+", default=None,
                   help=f"schedule rules to run (default: {' '.join(sorted(set(DEFAULT_RULES[i][0] for i in range(len(DEFAULT_RULES)))))})")
    t.add_argument("--no-adaptive", action="store_true", help="skip the siQAOA sampler")
    t.add_argument("--adaptive-budget", type=int, default=256)
    t.add_argument("--adaptive-stages", type=int, default=2)
    t.add_argument("--save-all-angles", action="store_true")

    c = ap.add_argument_group("calibration")
    c.add_argument("--no-calibrate", action="store_true")
    c.add_argument("--cal-instances", type=int, default=3)
    c.add_argument("--cal-grid", type=int, nargs=2, default=[24, 18])
    c.add_argument("--cal-refine", type=int, default=2)
    c.add_argument("--cal-gamma-span", type=float, nargs=2, default=[0.15, 3.0],
                   help="coarse gamma scan, relative to the reference anchor")
    c.add_argument("--cal-beta-span", type=float, nargs=2, default=[0.04, 1.8],
                   help="coarse beta scan; the constrained mixers need a wider box "
                        "than MaxCut does")

    o = ap.add_argument_group("optimised track")
    o.add_argument("--optimizer", default="COBYLA")
    o.add_argument("--ladder", default="sweep", choices=["sweep", "final"])
    o.add_argument("--budget-scale", type=int, default=200)
    o.add_argument("--budget-cap", type=int, default=20_000)
    o.add_argument("--restarts", type=int, default=2)

    e = ap.add_argument_group("execution")
    e.add_argument("--backend", default="numba", choices=["numba", "numpy"],
                   help="a generated cost needs a backend that phases from the cost "
                        "vector; the qiskit and qulacs paths cannot (default: numba)")
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--shots", type=int, default=1024,
                   help="shot budget used only for the reported p_hit_shots")
    e.add_argument("--out", default="results/problems")
    e.add_argument("--quiet", action="store_true")
    e.add_argument("--status-every", type=float, default=60.0)
    e.add_argument("--max-batch", type=int, default=2048)

    a = ap.add_argument_group("actions")
    a.add_argument("--list-families", action="store_true",
                   help="print the families, their ensembles and their mixers, and exit")
    a.add_argument("--list-methods", action="store_true",
                   help="print the schedule rules and exit")
    a.add_argument("--dry-run", action="store_true",
                   help="print the cells and the task count, compute nothing")
    a.add_argument("--report-only", action="store_true",
                   help="rebuild the tables from an existing --out and exit")
    return ap


def _families(names) -> tuple:
    if len(names) == 1 and names[0] == "all":
        return tuple(FAMILIES)
    unknown = [n for n in names if n not in FAMILIES]
    if unknown:
        raise SystemExit(f"unknown famil{'y' if len(unknown) == 1 else 'ies'} "
                         f"{unknown}; choose from {sorted(FAMILIES)} or 'all'")
    return tuple(names)


def config_from_args(a) -> ProblemConfig:
    rules = tuple(DEFAULT_RULES)
    if a.rules:
        unknown = [r for r in a.rules if r not in RULES]
        if unknown:
            raise SystemExit(f"unknown rule(s) {unknown}; choose from {sorted(RULES)}")
        rules = tuple((r, {}) for r in a.rules)
    return ProblemConfig(
        families=_families(a.families), ensembles=tuple(a.ensembles),
        mixers=tuple(a.mixers), nodes=tuple(a.nodes), depths=tuple(a.depths),
        n_instances=a.instances, seed=a.seed, penalty_factor=a.penalty_factor,
        graph_density=a.graph_density, clique_density=a.clique_density,
        planted_frac=a.planted_frac, unweighted=a.unweighted,
        cardinality=a.cardinality, risk_aversion=a.risk_aversion,
        knapsack_ratio=a.knapsack_ratio, knapsack_weight_max=a.knapsack_weight_max,
        clause_ratio_2=a.clause_ratio_2, clause_ratio_3=a.clause_ratio_3,
        npp_kappa=a.npp_kappa,
        tracks=tuple(a.tracks), n_samples=a.samples, prior=a.prior, rules=rules,
        save_all_angles=a.save_all_angles,
        adaptive=not a.no_adaptive, adaptive_budget=a.adaptive_budget,
        adaptive_stages=a.adaptive_stages,
        calibrate=not a.no_calibrate, cal_instances=a.cal_instances,
        cal_grid=tuple(a.cal_grid), cal_refine=a.cal_refine,
        cal_gamma_span=tuple(a.cal_gamma_span), cal_beta_span=tuple(a.cal_beta_span),
        optimizer=a.optimizer, ladder=a.ladder, budget_scale=a.budget_scale,
        budget_cap=a.budget_cap, opt_restarts=a.restarts,
        backend=a.backend, workers=a.workers, shots=a.shots, out=a.out,
        verbose=0 if a.quiet else 1, status_every=a.status_every,
        max_batch=a.max_batch)


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)

    if a.list_families:
        print("problem families\n")
        print(list_families())
        print("mixers\n")
        for k, v in MIXERS.items():
            print(f"  {k:<14s}{v}")
        return 0
    if a.list_methods:
        print("schedule rules\n")
        for name, opts in DEFAULT_RULES:
            print(f"  {variant_label(name, opts)}")
        print("\n  siQAOA        the adaptive sampler (--no-adaptive to skip)")
        print(f"  {a.optimizer:<14s}the Optimised track's optimiser")
        return 0
    if a.report_only:
        write_problem_reports(a.out, verbose=not a.quiet)
        return 0

    cfg = config_from_args(a)
    if a.dry_run:
        cells = cfg.cells()
        print(f"{len(cfg.families)} famil{'y' if len(cfg.families) == 1 else 'ies'}, "
              f"{len(cells)} cells, {cfg.n_instances} instances each, "
              f"{len(cfg.depths)} depths, {len(cfg.tracks)} track(s)")
        for f, e, m, n in cells:
            print(f"  {f}/{e}[{m}] n={n}")
        from siqaoa_problems.study import enumerate_tasks
        print(f"\n{len(enumerate_tasks(cfg))} tasks")
        return 0

    run_problem_study(cfg)
    write_problem_reports(cfg.out, verbose=not a.quiet)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
