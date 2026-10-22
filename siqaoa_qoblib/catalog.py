"""
catalog.py -- which QOBLIB model files the benchmark runs, and why the others do not.

Every LP file under the QOBLIB root is sized; the ones whose mapped cost has
between ``min_qubits`` and ``max_qubits`` qubits are candidates, and the rest
are reported with the reason in ``coverage.csv``.  An exact statevector at
``n`` qubits costs ``2^n`` amplitudes and the ground truth needs all ``2^n``
energies, so the ceiling is a hard one: at the default of 20 the runnable part
of QOBLIB is market split (``ms_03``), LABS, the small Birkhoff instances and
the two smallest independent-set graphs.  The coverage table is the honest
record of that, family by family.

Sizing is cheap and never enumerates:

* files up to ``scan_max_kb`` (compressed) are parsed; the HUBO substitution is
  tried structurally, and otherwise ``pylotus5.mip_to_qubo(..., build=False)``
  returns the exact qubit count without building the QUBO;
* larger files are not parsed -- none of them comes near 30 qubits -- and their
  count is taken from ``codebase_v5/results/qubo_summary.csv`` when it exists.

The candidates are then mapped in full (``mapping.map_instance``), which is
where an instance can still drop out: a cost with no multi-qubit term is
*separable* (presolve has already decided it and any p = 1 schedule solves it),
and a constant cost has nothing to optimise.  ``--keep-separable`` keeps the
former.
"""
from __future__ import annotations

import csv
import os
import re
import time
from dataclasses import dataclass, field

from .mapping import InstanceSpec

__all__ = ["Selection", "size_file", "select_instances", "load_summary",
           "write_coverage"]

COVERAGE_FIELDS = ("key", "family", "model", "subset", "instance", "bytes", "encoding",
                   "qubits", "qubits_source", "mip_n_vars", "mip_n_bin", "mip_n_int",
                   "mip_n_cont", "mip_n_rows", "status", "note")


@dataclass
class Selection:
    candidates: list = field(default_factory=list)      # [InstanceSpec]
    coverage: dict = field(default_factory=dict)        # key -> coverage row


def load_summary(path: str | None, policy: str) -> dict:
    """pylotus5's per-file sizes: ``{key: row}`` for one policy."""
    if not path or not os.path.isfile(path):
        return {}
    out = {}
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            if r.get("policy") == policy:
                out[r["key"]] = r
    return out


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def size_file(mf, policy, hubo: str = "auto", summary: dict | None = None,
              scan_max_kb: int = 256, min_qubits: int = 0, max_qubits: int = 10**9) -> dict:
    """A coverage row for one model file: its qubit count and where it came from.

    With pylotus5's summary at hand only the files that could fit are parsed:
    those whose summary count is inside the window (the mapping will parse them
    anyway) and, with ``hubo='auto'``, those with few enough binaries that the
    substitution could bring them inside it.  Every other count is the summary's,
    which is exact for the policy it was computed under.
    """
    from pylotus5 import mip_to_qubo, read_lp

    from .hubo import substitute_defined_variables

    row = dict(key=mf.key, family=mf.family, model=mf.model, subset=mf.subset,
               instance=mf.instance, bytes=int(mf.bytes), encoding="", qubits="",
               qubits_source="", status="", note="")
    s = (summary or {}).get(mf.key)
    q_sum = _int(s.get("q_total")) if s is not None else None
    if s is not None and q_sum is not None:
        row.update(encoding="qubo", qubits=q_sum, qubits_source="pylotus5 summary",
                   mip_n_vars=_int(s.get("mip_n_vars")), mip_n_bin=_int(s.get("mip_n_bin")),
                   mip_n_int=_int(s.get("mip_n_int")), mip_n_cont=_int(s.get("mip_n_cont")),
                   mip_n_rows=_int(s.get("mip_n_rows")))
        n_bin = _int(s.get("mip_n_bin"))
        could_hubo = (hubo == "auto" and n_bin is not None and n_bin <= max_qubits
                      and (_int(s.get("mip_n_int")) or _int(s.get("mip_n_cont"))))
        in_window = min_qubits <= q_sum <= max_qubits
        if not (could_hubo or in_window) or mf.bytes > scan_max_kb * 1024:
            return row
    elif mf.bytes > scan_max_kb * 1024:
        row.update(status="not-scanned",
                   note=f"file above --scan-max-kb {scan_max_kb}; no pylotus5 summary row")
        return row
    try:
        model = read_lp(mf.path)
    except Exception as exc:                                  # noqa: BLE001
        row.update(status="unsupported", note=f"{type(exc).__name__}: {exc}")
        return row
    c = model.counts()
    row.update(mip_n_vars=c["n_vars"], mip_n_bin=c["n_bin"], mip_n_int=c["n_int"],
               mip_n_cont=c["n_cont"], mip_n_rows=c["n_rows"])
    if hubo == "auto":
        hm, why = substitute_defined_variables(model, policy)
        if hm is not None:
            row.update(encoding="hubo", qubits=int(hm.n), qubits_source="parsed")
            return row
        row["note"] = f"hubo: {why}"
    res = mip_to_qubo(model, policy, build=False)
    row.update(encoding="qubo", qubits=_int(res.report.get("q_total")), qubits_source="parsed")
    return row


def select_instances(root: str, policy_name: str = "tight", hubo: str = "auto",
                     penalty_factor: float = 1.0, min_qubits: int = 8, max_qubits: int = 20,
                     families=None, models=None, pattern: str | None = None,
                     summary_csv: str | None = None, scan_max_kb: int = 256,
                     log=print) -> Selection:
    """Size every model file and return the candidates plus the coverage table."""
    from pylotus5.qoblib.catalog import discover
    from pylotus5.qubo.policy import get_policy

    policy = get_policy(policy_name, penalty_factor=float(penalty_factor))
    summary = load_summary(summary_csv, policy_name)
    files = discover(root, kinds=("lp",), families=list(families) if families else None,
                     models=list(models) if models else None)
    rx = re.compile(pattern) if pattern else None
    sel = Selection()
    t0 = time.time()
    for mf in files:
        if rx is not None and not rx.search(mf.key):
            sel.coverage[mf.key] = dict(key=mf.key, family=mf.family, model=mf.model,
                                        subset=mf.subset, instance=mf.instance,
                                        bytes=int(mf.bytes), status="excluded",
                                        note="does not match --pattern")
            continue
        row = size_file(mf, policy, hubo, summary, scan_max_kb, min_qubits, max_qubits)
        q = row.get("qubits")
        if not row.get("status"):
            if q == "" or q is None:
                row.update(status="unsized")
            elif q == 0:
                row.update(status="solved-by-presolve",
                           note="presolve fixes every variable; nothing left for a circuit")
            elif q > max_qubits:
                row.update(status="above-max-qubits")
            elif q < min_qubits:
                row.update(status="below-min-qubits")
            else:
                row.update(status="candidate")
                sel.candidates.append(InstanceSpec.from_model_file(
                    mf, policy=policy_name, hubo=hubo, penalty_factor=penalty_factor))
        sel.coverage[mf.key] = row
    if log:
        log(f"catalog: {len(files)} LP files sized in {time.time() - t0:.1f}s, "
            f"{len(sel.candidates)} within {min_qubits}..{max_qubits} qubits")
    return sel


def write_coverage(path: str, coverage: dict) -> None:
    rows = sorted(coverage.values(), key=lambda r: r["key"])
    extra = sorted({k for r in rows for k in r} - set(COVERAGE_FIELDS))
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(COVERAGE_FIELDS) + extra, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def coverage_text(coverage: dict) -> str:
    """One line per family/formulation: how many files, how many run, and why not."""
    groups: dict = {}
    for r in coverage.values():
        g = groups.setdefault((r["family"], r["model"]), dict(total=0, statuses={}, q=[]))
        g["total"] += 1
        g["statuses"][r.get("status", "")] = g["statuses"].get(r.get("status", ""), 0) + 1
        q = r.get("qubits")
        if isinstance(q, int) and q > 0:
            g["q"].append(q)
    lines = [f"{'family / formulation':<52} {'files':>5} {'run':>4} {'qubits min-max':>16}  status"]
    for (fam, model), g in sorted(groups.items()):
        run = g["statuses"].get("selected", 0)
        qr = f"{min(g['q'])}-{max(g['q'])}" if g["q"] else "--"
        st = ", ".join(f"{k} {v}" for k, v in sorted(g["statuses"].items()) if k != "selected")
        lines.append(f"{fam + ' / ' + model:<52} {g['total']:>5} {run:>4} {qr:>16}  {st}")
    return "\n".join(lines)
