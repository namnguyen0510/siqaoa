#!/usr/bin/env python3
"""
benchmark_backends.py -- how fast is each simulator, and do they agree?

    python benchmark_backends.py                       # n = 20, p = 16, one instance
    python benchmark_backends.py --n 18 20 --p 8 16 32
    python benchmark_backends.py --graph-type erdos-renyi --batch 16
    python benchmark_backends.py --backends qiskit qulacs

Two things are measured, and the second is the one that matters for the study.

    single   one angle set at a time, which is what COBYLA does: the Optimised
             track's whole cost is a long sequence of single evaluations.
    batch    ``--batch`` angle sets handed over together, which is what the
             Sampling track does: every rule and every draw at one depth goes in
             one call.

Agreement is checked before any timing is reported.  A backend that is fast and
wrong is worse than useless, and qulacs needs two sign conventions handled to be
right (see ``engine.py``), so the check is not a formality: the script refuses
to print a speed-up for a backend that disagrees with Aer by more than 1e-10.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

# qulacs reads OMP_NUM_THREADS when it is imported, so the thread count has to
# be set before any backend is pulled in -- hence the early, pre-import parse
_THREADS = None
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _THREADS = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _THREADS = _a.split("=", 1)[1]
if _THREADS is not None and int(_THREADS) > 0:
    for _v in ("OMP_NUM_THREADS", "QULACS_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_v] = str(int(_THREADS))

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from siqaoa.engine import QAOAEngine                                     # noqa: E402
from siqaoa.instances import GRAPH_TYPES, make_instance                  # noqa: E402

TOL = 1e-10


def available(names) -> list:
    """The requested backends that can actually be imported here."""
    out = []
    for b in names:
        try:
            if b == "qiskit":
                import qiskit_aer                                        # noqa: F401
            elif b == "qulacs":
                import qulacs                                            # noqa: F401
            elif b == "numba":
                from siqaoa import kernels
                if not kernels.available():
                    raise ImportError(kernels.NUMBA_ERROR)
                # compile before anything is timed, so the first cell is not
                # charged for it
                print(f"  (numba: kernels compiled in {kernels.warmup(parallel=True):.1f}s)")
            out.append(b)
        except ImportError:
            print(f"  (skipping {b}: not installed)")
    return out


def time_call(fn, repeats: int, warmup: int = 1):
    """Best-of ``repeats`` wall-clock seconds, after a warm-up call.

    Best-of rather than mean: the first call builds circuits and observables,
    and a shared machine adds noise in one direction only, so the minimum is the
    honest estimate of the cost of the work itself.
    """
    for _ in range(warmup):
        fn()
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def run_cell(graph_type: str, n: int, p: int, backends, batch: int,
             repeats: int, seed: int, threads: int = 1) -> dict:
    print(f"\n=== {graph_type}, n = {n}, p = {p} "
          f"({1 << n:,} amplitudes) ===")
    t0 = time.perf_counter()
    inst = make_instance(graph_type, n, np.random.default_rng(seed), f"bench_n{n}", seed=seed)
    print(f"instance: {inst.n_edges} edges, C_max = {inst.c_max:.4f}, "
          f"brute force over {1 << n:,} assignments in {time.perf_counter() - t0:.1f}s")

    rng = np.random.default_rng(seed + 1)
    G1 = rng.uniform(0.0, 1.5, (1, p))
    B1 = rng.uniform(0.0, 0.8, (1, p))
    GB = rng.uniform(0.0, 1.5, (batch, p))
    BB = rng.uniform(0.0, 0.8, (batch, p))

    engines = {b: QAOAEngine(inst, backend=b, threads=threads) for b in backends}

    # ---- agreement first ------------------------------------------------
    ref_name = "qiskit" if "qiskit" in engines else backends[0]
    ref = engines[ref_name].probabilities(G1, B1)
    ok = {}
    for b, e in engines.items():
        d = float(np.abs(e.probabilities(G1, B1) - ref).max())
        ok[b] = d <= TOL
        flag = "ok" if ok[b] else "MISMATCH"
        print(f"  agreement vs {ref_name}: {b:<7} max|dp| = {d:.2e}  {flag}")

    # ---- timing ---------------------------------------------------------
    rows = {}
    for b, e in engines.items():
        if not ok[b]:
            print(f"  {b:<7} disagrees with {ref_name}; not timing it")
            continue
        t_single = time_call(lambda e=e: e.probabilities(G1, B1), repeats)
        t_batch = time_call(lambda e=e: e.probabilities(GB, BB), max(1, repeats // 2))
        rows[b] = dict(single=t_single, batch=t_batch, per_item=t_batch / batch)
    return dict(graph_type=graph_type, n=n, p=p, n_edges=inst.n_edges,
                rows=rows, batch=batch)


def report(results, batch: int) -> None:
    print("\n" + "=" * 78)
    print(f"{'cell':<26}{'backend':<9}{'single (s)':>12}{'batch (s)':>12}"
          f"{'per item (s)':>14}{'speed-up':>10}")
    print("-" * 78)
    for r in results:
        if not r["rows"]:
            continue
        base = r["rows"].get("qiskit", {}).get("per_item")
        label = f"{r['graph_type'][:12]} n={r['n']} p={r['p']}"
        for i, (b, d) in enumerate(sorted(r["rows"].items(),
                                          key=lambda kv: kv[1]["per_item"])):
            sp = "--" if not base else f"{base / d['per_item']:.1f}x"
            print(f"{label if i == 0 else '':<26}{b:<9}{d['single']:>12.4f}"
                  f"{d['batch']:>12.4f}{d['per_item']:>14.5f}{sp:>10}")
    print("-" * 78)
    print(f"single = one angle set (what COBYLA does); batch = {batch} sets in one call "
          f"(what the Sampling track does)")
    print("speed-up is per evaluated angle set, relative to the qiskit backend")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, nargs="+", default=[20])
    ap.add_argument("--p", type=int, nargs="+", default=[16])
    ap.add_argument("--graph-type", default="3-regular", choices=list(GRAPH_TYPES))
    ap.add_argument("--backends", nargs="+", default=list(QAOAEngine.BACKENDS),
                    choices=list(QAOAEngine.BACKENDS))
    ap.add_argument("--batch", type=int, default=8,
                    help="angle sets per batched call (default 8)")
    ap.add_argument("--threads", type=int, default=1,
                    help="simulator threads for EVERY backend (default 1, which is "
                         "what run_study.py's workers use; 0 lets each simulator "
                         "decide for itself)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    print(f"backends requested: {', '.join(args.backends)}")
    backends = available(args.backends)
    if not backends:
        raise SystemExit("no usable backend")

    print(f"threads per backend: {args.threads if args.threads else 'auto'} "
          f"({os.cpu_count()} cpus visible)")
    results = [run_cell(args.graph_type, n, p, backends, args.batch,
                        args.repeats, args.seed, args.threads)
               for n in args.n for p in args.p]
    report(results, args.batch)


if __name__ == "__main__":
    main()
