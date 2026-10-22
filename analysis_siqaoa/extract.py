"""
extract.py -- turn ``records.jsonl`` into small caches the figures can reload.

``records.jsonl`` is the complete record of a run: every angle vector, every
COBYLA trace, every draw of every one-shot rule.  For a full study that is
hundreds of megabytes, far more than any plot needs and far too slow to reparse
for every figure.  This module streams it once and writes four small tables:

    cobyla_trace.csv.gz   the optimiser's best-so-far curve, as
                          (instance, p, n_eval, ar) -- the x axis of every
                          "how many circuits did it cost" figure
    ar_samples.csv.gz     every draw of every one-shot rule, (method, k, ar)
    siqaoa_samples.csv.gz siQAOA's draws, with their per-draw p_opt
    row_extra.csv         the per-row accounting that records_flat.csv drops
                          (sample_evals, calibration_evals_amortised,
                          total_seconds, best_sample)

Everything else the figures need is already in ``records_flat.csv``.

The caches are written next to the run, under ``<run>/analysis/cache/``, and
are rebuilt only when missing or when ``--force`` is given: ``records.jsonl``
never changes once a run has finished.
"""
from __future__ import annotations

import gzip
import json
import os
import sys
import time

__all__ = ["CACHE_FILES", "cache_dir", "caches_present", "extract"]

#: rules kept in the caches; everything else in the run is skipped on the way in
KEEP_METHODS = (
    "INTERP", "FOURIER", "LogINTERP", "dQA-CRAB[F]", "dQA-CRAB[C]",
    "LINXFER", "LOTUS", "IterInterp", "siQAOA", "COBYLA",
)

CACHE_FILES = ("cobyla_trace.csv.gz", "ar_samples.csv.gz",
               "siqaoa_samples.csv.gz", "row_extra.csv")


def cache_dir(run: str) -> str:
    return os.path.join(run, "analysis", "cache")


def caches_present(run: str) -> bool:
    d = cache_dir(run)
    return all(os.path.isfile(os.path.join(d, f)) for f in CACHE_FILES)


def _f(x, default=""):
    return "" if x is None else repr(float(x)) if isinstance(x, float) else str(x)


def extract(run: str, keep=KEEP_METHODS, force: bool = False, verbose: bool = True) -> str:
    """Stream ``<run>/records.jsonl`` into ``<run>/analysis/cache/``."""
    src = os.path.join(run, "records.jsonl")
    if not os.path.isfile(src):
        raise FileNotFoundError(f"{src} not found; the caches need the full record file")
    out = cache_dir(run)
    os.makedirs(out, exist_ok=True)
    if caches_present(run) and not force:
        if verbose:
            print(f"[extract] caches already in {out}; --force to rebuild")
        return out

    keep = set(keep)
    # a substring test on the raw line is ~20x cheaper than parsing a record
    # only to throw it away, and two thirds of a full run is rules this
    # analysis does not draw
    needles = tuple(f'"method": "{m}"' for m in keep)
    t0 = time.time()
    n_lines = n_kept = 0

    trace_f = gzip.open(os.path.join(out, "cobyla_trace.csv.gz"), "wt", newline="")
    samp_f = gzip.open(os.path.join(out, "ar_samples.csv.gz"), "wt", newline="")
    siq_f = gzip.open(os.path.join(out, "siqaoa_samples.csv.gz"), "wt", newline="")
    row_f = open(os.path.join(out, "row_extra.csv"), "w", newline="")
    trace_f.write("instance_name,graph_type,n,p,n_eval,ar\n")
    samp_f.write("instance_name,graph_type,n,p,method,k,ar\n")
    siq_f.write("instance_name,graph_type,n,p,k,ar,p_opt\n")
    row_f.write("instance_name,graph_type,n,p,method,sample_evals,setup_evals,"
                "calibration_evals_amortised,n_evals,cum_evals,seconds,cum_seconds,"
                "total_seconds,best_sample,n_samples\n")
    try:
        with open(src, "r") as fh:
            for line in fh:
                n_lines += 1
                if not any(s in line for s in needles):
                    continue
                r = json.loads(line)
                m = r.get("method")
                if m not in keep:
                    continue
                n_kept += 1
                name = r.get("instance_name", "")
                gt = r.get("graph_type", "")
                n, p = r.get("n"), r.get("p")
                c_max = float(r.get("c_max") or 1.0)
                stem = f"{name},{gt},{n},{p}"

                row_f.write(",".join([
                    stem, m,
                    _f(r.get("sample_evals")), _f(r.get("setup_evals")),
                    _f(r.get("calibration_evals_amortised")),
                    _f(r.get("n_evals")), _f(r.get("cum_evals")),
                    _f(r.get("seconds")), _f(r.get("cum_seconds")),
                    _f(r.get("total_seconds")),
                    _f(r.get("best_sample")), _f(r.get("n_samples")),
                ]) + "\n")

                tr = r.get("trace")
                if tr:
                    trace_f.write("".join(
                        f"{stem},{d['n_eval']},{d['energy'] / c_max!r}\n" for d in tr))

                ars = r.get("ar_samples")
                if ars:
                    if m == "siQAOA":
                        pos = r.get("p_opt_samples") or [None] * len(ars)
                        siq_f.write("".join(
                            f"{stem},{k},{a!r},{_f(q)}\n"
                            for k, (a, q) in enumerate(zip(ars, pos))))
                    else:
                        samp_f.write("".join(
                            f"{stem},{m},{k},{a!r}\n" for k, a in enumerate(ars)))
                if verbose and n_lines % 5000 == 0:
                    print(f"[extract] {n_lines} records, {n_kept} kept, "
                          f"{time.time() - t0:.0f}s", flush=True)
    finally:
        for f in (trace_f, samp_f, siq_f, row_f):
            f.close()
    if verbose:
        sizes = ", ".join(f"{f} {os.path.getsize(os.path.join(out, f)) / 1e6:.1f} MB"
                          for f in CACHE_FILES)
        print(f"[extract] {n_lines} records read, {n_kept} kept, "
              f"{time.time() - t0:.0f}s -> {out}\n           {sizes}")
    return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    if not args:
        print("usage: python extract.py RUN_DIR [--force]")
        raise SystemExit(2)
    extract(args[0], force="--force" in sys.argv)
