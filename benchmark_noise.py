#!/usr/bin/env python3
"""
benchmark_noise.py -- seconds per noisy circuit, numba kernel against Aer.

    python benchmark_noise.py                           # n = 6 8 10, p = 4 8
    python benchmark_noise.py --nodes 8 --depths 4 6 8 --gate-set rzz

Both backends compute the exact density matrix of the same circuit under the
same NoiseModel channels; the table also prints how far apart they are.  Run it
on the machine that will run the study: the numbers set how large a grid is
affordable (one task of ``run_noise_study.py`` is a few thousand circuits).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from siqaoa.instances import make_instance                                # noqa: E402
from siqaoa_noise import dmkernel                                         # noqa: E402
from siqaoa_noise.engine import NoisyQAOAEngine, density_matrix_bytes     # noqa: E402
from siqaoa_noise.model import PRESETS, NoiseSpec                         # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nodes", type=int, nargs="+", default=[6, 8, 10])
    ap.add_argument("--depths", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--graph-type", default="erdos-renyi",
                    choices=["3-regular", "weighted-3-regular", "erdos-renyi"])
    ap.add_argument("--gate-set", default="cx", choices=["cx", "rzz"])
    ap.add_argument("--preset", default="heron-r2", choices=sorted(PRESETS))
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    spec = NoiseSpec.from_preset(args.preset, level=args.level, gate_set=args.gate_set)
    backends = (["numba"] if dmkernel.available() else []) + ["aer"]
    if "numba" in backends:
        dmkernel.warmup()
    print(f"{args.graph_type}, gate set {args.gate_set}, {args.preset} at level {args.level:g}; "
          f"seconds per circuit, one core\n")
    print(f"{'n':>3} {'p':>3} {'DM MiB':>8} " + " ".join(f"{b:>9}" for b in backends)
          + ("   speed-up   max|dp|" if len(backends) == 2 else ""))
    for n in args.nodes:
        inst = make_instance(args.graph_type, n, np.random.default_rng(1), "bench", seed=1)
        for p in args.depths:
            rng = np.random.default_rng(p)
            G = rng.uniform(-1, 1, (args.repeats, p))
            B = rng.uniform(-1, 1, (args.repeats, p))
            times, probs = {}, {}
            for b in backends:
                eng = NoisyQAOAEngine(inst, spec, noise_backend=b)
                eng.exact_probabilities(G[:1], B[:1])              # build, compile, warm
                t0 = time.perf_counter()
                probs[b] = eng.exact_probabilities(G, B)
                times[b] = (time.perf_counter() - t0) / args.repeats
            line = (f"{n:>3} {p:>3} {density_matrix_bytes(n) / 2**20:8.1f} "
                    + " ".join(f"{times[b]:9.3f}" for b in backends))
            if len(backends) == 2:
                line += (f"   {times['aer'] / times['numba']:7.1f}x"
                         f"   {np.abs(probs['aer'] - probs['numba']).max():.1e}")
            print(line, flush=True)


if __name__ == "__main__":
    main()
