#!/usr/bin/env python3
"""
calibrate_anchors.py -- where do the two endpoints of the ramp actually sit?

The hypothesis says a good QAOA schedule is a ramp pinned at gamma(0) = 0,
gamma(1) = gamma_end, beta(0) = beta_end, beta(1) = 0.  This script takes the
bare ramp

    gamma_m = gamma_end * t^gamma_m,    beta_m = beta_end * (1 - t^beta_m)

with no sampled information in it at all, and scans its two endpoints on real
instances with the exact optimum known.  It answers three questions that decide
how ``priors.py`` is written.

  1. Is the ramp structure right?  Read the best AR column.
  2. Which reference scale linearises gamma_end across graph types: pi, pi/mean(w)
     or pi/sigma_E?  Read the spread of each kappa column; the right reference is
     the one whose kappa varies least.
  3. Is a single kappa enough, or must it be searched?  Read the spread of kappa
     within a column across n, graph type and instance.

    python calibrate_anchors.py                               # the default sweep
    python calibrate_anchors.py --nodes 8 12 --depths 4 12 24 --reps 5
    python calibrate_anchors.py --workers 8 --csv anchors.csv

The result recorded at the time of writing, over 3-regular, weighted-3-regular
and Erdos-Renyi at n = 8, 12, 14:

    the ramp reaches AR 0.997 at p = 12 and 0.9999 at p = 24 on 3-regular;
    gamma_end / (pi / sigma_E) lies in [0.65, 1.00] while gamma_end / pi lies in
    [0.38, 0.80], so sigma_E is the better reference;
    beta_end / (pi/2) lies in [0.27, 0.60], so pi/2 is roughly twice too large;
    and both drift with n and with graph type, so neither is a constant.

That is why the Sampling track searches the two scales per draw rather than
fixing them, and why ``--anchor auto`` resolves to pi/sigma_E.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from siqaoa.engine import QAOAEngine                                      # noqa: E402
from siqaoa.instances import GRAPH_TYPES, make_instance                   # noqa: E402
from siqaoa.rules import ramp_schedule                                    # noqa: E402


def scan_one(args_tuple) -> dict:
    """Two-stage scan of (gamma_end, beta_end) for one instance and depth."""
    graph_type, n, p, rep, seed, backend, n_g, n_b = args_tuple
    inst = make_instance(graph_type, n, np.random.default_rng([seed, rep]),
                         f"{graph_type}_n{n}_r{rep}", seed=seed)
    eng = QAOAEngine(inst, backend=backend)
    ref_g = np.pi / inst.sigma_E

    def _scan(g_lo, g_hi, b_lo, b_hi, ng, nb):
        ges = np.geomspace(g_lo, g_hi, ng)
        bes = np.geomspace(b_lo, b_hi, nb)
        G, B = [], []
        for ge in ges:
            for be in bes:
                g, b = ramp_schedule(p, ge, be, 0.0)
                G.append(g); B.append(b)
        ar = eng.ar(np.array(G), np.array(B))
        k = int(np.argmax(ar))
        return ges[k // nb], bes[k % nb], float(ar.max())

    ge, be, ar = _scan(0.20 * ref_g, 2.5 * ref_g, 0.05 * np.pi / 2, 1.3 * np.pi / 2, n_g, n_b)
    ge, be, ar = _scan(ge / 1.35, ge * 1.35, be / 1.35, be * 1.35, 13, 13)   # refine

    ar_hyp = float(eng.ar(*[x[None, :] for x in ramp_schedule(p, np.pi, np.pi / 2, 0.0)])[0])
    return dict(graph_type=graph_type, n=n, p=p, rep=rep,
                sigma_E=inst.sigma_E, w_mean=inst.w_mean, c_max=inst.c_max,
                gamma_end=float(ge), beta_end=float(be), ar_best=ar,
                ar_at_pi_pi2=ar_hyp,
                kappa_pi=float(ge / np.pi),
                kappa_wbar=float(ge / (np.pi / inst.w_mean)),
                kappa_sigma=float(ge / ref_g),
                kappa_beta=float(be / (np.pi / 2)),
                n_evals=int(eng.n_evaluations))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph-types", nargs="+", default=list(GRAPH_TYPES),
                    choices=list(GRAPH_TYPES))
    ap.add_argument("--nodes", type=int, nargs="+", default=[8, 12, 14])
    ap.add_argument("--depths", type=int, nargs="+", default=[4, 12, 24])
    ap.add_argument("--reps", type=int, default=3, help="instances per (type, n)")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--grid", type=int, nargs=2, default=[28, 20], metavar=("NG", "NB"),
                    help="coarse grid size; a 13 x 13 refinement always follows")
    ap.add_argument("--backend", default="numpy", choices=["qiskit", "numpy"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--csv", default=None, help="also write the raw rows here")
    args = ap.parse_args()

    jobs = [(gt, n, p, r, args.seed, args.backend, args.grid[0], args.grid[1])
            for gt in args.graph_types for n in args.nodes
            for p in args.depths for r in range(args.reps)]
    print(f"calibrating {len(jobs)} (type, n, p, instance) points on {args.workers} workers "
          f"| backend {args.backend}\n")

    rows = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(scan_one, j) for j in jobs]
            for k, f in enumerate(as_completed(futs), 1):
                rows.append(f.result())
                print(f"\r  {k}/{len(jobs)}", end="", flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            rows.append(scan_one(j))
            print(f"\r  {k}/{len(jobs)}", end="", flush=True)
    print("\n")

    rows.sort(key=lambda r: (r["graph_type"], r["n"], r["p"], r["rep"]))
    hdr = (f"{'graph type':<20}{'n':>3}{'p':>4}{'sigma_E':>9}{'gamma_end':>11}{'beta_end':>10}"
           f"{'k_pi':>8}{'k_wbar':>8}{'k_sigma':>9}{'k_beta':>8}{'AR':>8}{'AR(pi,pi/2)':>13}")
    print(hdr)
    print("-" * len(hdr))
    for gt in args.graph_types:
        for n in args.nodes:
            for p in args.depths:
                sel = [r for r in rows if r["graph_type"] == gt and r["n"] == n and r["p"] == p]
                if not sel:
                    continue
                m = {k: float(np.mean([r[k] for r in sel])) for k in
                     ("sigma_E", "gamma_end", "beta_end", "kappa_pi", "kappa_wbar",
                      "kappa_sigma", "kappa_beta", "ar_best", "ar_at_pi_pi2")}
                print(f"{gt:<20}{n:>3}{p:>4}{m['sigma_E']:>9.3f}{m['gamma_end']:>11.3f}"
                      f"{m['beta_end']:>10.3f}{m['kappa_pi']:>8.3f}{m['kappa_wbar']:>8.3f}"
                      f"{m['kappa_sigma']:>9.3f}{m['kappa_beta']:>8.3f}{m['ar_best']:>8.4f}"
                      f"{m['ar_at_pi_pi2']:>13.4f}")

    print("\nspread of each reference scale over every point "
          "(the smallest spread names the right reference):")
    for key, label in (("kappa_pi", "gamma_end / pi"),
                       ("kappa_wbar", "gamma_end / (pi/mean w)"),
                       ("kappa_sigma", "gamma_end / (pi/sigma_E)"),
                       ("kappa_beta", "beta_end  / (pi/2)")):
        v = np.array([r[key] for r in rows])
        print(f"  {label:<26} min {v.min():.3f}  median {np.median(v):.3f}  max {v.max():.3f}  "
              f"ratio max/min {v.max() / max(v.min(), 1e-9):.2f}")

    print("\nsuggested log-uniform search ranges for the Sampling track "
          "(the observed range, widened by 25% on each side):")
    for key, flag in (("kappa_sigma", "--kappa-gamma-range"), ("kappa_beta", "--kappa-beta-range")):
        v = np.array([r[key] for r in rows])
        print(f"  {flag} {v.min() / 1.25:.2f} {v.max() * 1.25:.2f}")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nraw rows written to {args.csv}")


if __name__ == "__main__":
    main()
