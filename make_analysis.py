#!/usr/bin/env python3
"""
make_analysis.py -- figures, tables and the written analysis for one run.

    python make_analysis.py results/main-full-sept22

reads the run, builds the caches it needs from ``records.jsonl`` the first
time, draws every figure, computes every statistic, and writes the LaTeX
document that discusses them.  Everything lands under ``<run>/analysis/``:

    analysis/figures/*.pdf, *.png     28 figures
    analysis/tables/*.tex, *.csv      the tables, and stats.json
    analysis/analysis.tex             the document
    analysis/cache/                   the extracted curves (rebuilt with --force)

The document quotes no number that this script did not compute, so re-running
it after a longer run rewrites the prose to match.

Options
    --force-cache   re-extract the caches even if they are present
    --only PREFIX   draw only figures whose name contains PREFIX (repeatable)
    --no-document   figures and tables only
    --skip-figures  reuse the figures on disk; redo only tables and document
    --boot N        bootstrap resamples (default 10000)
    --pdflatex      also try to compile analysis.tex
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis_siqaoa import extract, figures, tables          # noqa: E402
from analysis_siqaoa.common import load_run                   # noqa: E402
from analysis_siqaoa.document import write_document           # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the run directory (the one holding records_flat.csv)")
    ap.add_argument("--force-cache", action="store_true",
                    help="re-extract the caches from records.jsonl")
    ap.add_argument("--only", action="append", default=None,
                    help="draw only figures whose name contains this")
    ap.add_argument("--no-document", action="store_true")
    ap.add_argument("--skip-figures", action="store_true",
                    help="reuse the figures already drawn and only redo the "
                         "tables and the document")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--pdflatex", action="store_true",
                    help="run pdflatex on the document afterwards")
    a = ap.parse_args(argv)

    run_dir = os.path.abspath(os.path.expanduser(a.run))
    if not os.path.isfile(os.path.join(run_dir, "records_flat.csv")):
        print(f"error: {run_dir} does not look like a run "
              "(no records_flat.csv)", file=sys.stderr)
        return 2

    t0 = time.time()
    if a.force_cache or not extract.caches_present(run_dir):
        if os.path.isfile(os.path.join(run_dir, "records.jsonl")):
            extract.extract(run_dir, force=a.force_cache)
        else:
            print("[analysis] records.jsonl is absent; the draw-level and optimiser-"
                  "trace figures will be skipped", file=sys.stderr)

    out = os.path.join(run_dir, "analysis")
    run = load_run(run_dir)
    print(f"[analysis] {len(run.flat)} rows, {run.n_instances} instances per cell, "
          f"{len(run.nodes)}x{len(run.depths)} cells")

    meta_path = os.path.join(out, "tables", "figures_meta.json")
    if a.skip_figures and os.path.isfile(meta_path):
        with open(meta_path) as fh:
            meta = [tuple(r) for r in json.load(fh)]
        print(f"[analysis] reusing {len(meta)} figures already in "
              f"{os.path.join(out, 'figures')}")
    else:
        meta = figures.make_all(run, os.path.join(out, "figures"), only=a.only)
        if not a.only:
            # a partial draw must not overwrite the record of the full set, or
            # a later --skip-figures would build a document with holes in it
            os.makedirs(os.path.dirname(meta_path), exist_ok=True)
            with open(meta_path, "w") as fh:
                json.dump(meta, fh, indent=1)
        print(f"[analysis] {len(meta)} figures -> {os.path.join(out, 'figures')}")

    res = tables.compute(run, n_boot=a.boot)
    tables.write_tables(res, os.path.join(out, "tables"))
    tables.write_stats_json(res, os.path.join(out, "tables", "stats.json"))
    print(f"[analysis] tables and stats.json -> {os.path.join(out, 'tables')}")

    if not a.no_document and not a.only:
        path = write_document(res, meta, out)
        print(f"[analysis] document -> {path}")
        if a.pdflatex:
            for _ in range(2):
                r = subprocess.run(["pdflatex", "-interaction=nonstopmode",
                                    "-halt-on-error", os.path.basename(path)],
                                   cwd=out, capture_output=True, text=True)
            if r.returncode == 0:
                print(f"[analysis] pdf -> {os.path.join(out, 'analysis.pdf')}")
            else:
                print("[analysis] pdflatex failed; last 25 lines:", file=sys.stderr)
                print("\n".join(r.stdout.splitlines()[-25:]), file=sys.stderr)
    print(f"[analysis] done in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
