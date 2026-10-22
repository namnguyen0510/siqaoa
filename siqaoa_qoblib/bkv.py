"""
bkv.py -- QOBLIB's best-known values, read from each family's solutions/README.md.

Every ``<family>/solutions/README.md`` carries an auto-generated table between
``<!-- BKV:START -->`` and ``<!-- BKV:END -->``:

    | Instance | Best Known | Status | Source | Date |
    | labs012  | 10         | optimal | reference | -- |

The benchmark enumerates every instance it runs, so it knows the exact optimum
of the model it built.  This table is the independent check that the MIP ->
QUBO/HUBO mapping preserved it.  Market split is a pure feasibility problem and
its table says ``feasible``; its models minimise a residual (sum s_i, or
sum (A x - b)^2) whose optimum is 0 exactly when the instance is feasible, so
``feasible`` is read as 0 for that family and for no other.
"""
from __future__ import annotations

import math
import os
import re

__all__ = ["load_bkv", "bkv_for", "compare_to_bkv"]

_ROW = re.compile(r"^\|\s*([^|]+?)\s*\|\s*([^|]*?)\s*\|\s*([^|]*?)\s*\|")
_FEASIBILITY_FAMILIES = ("01-marketsplit",)


def _canon(name: str) -> str:
    # zero padding after a dash is not significant (bhS-06-001 == bhS-6-001)
    return re.sub(r"-0+(\d)", r"-\1", name.strip())


def load_bkv(root: str) -> dict:
    """``{(family, canonical instance): {"raw", "value", "status"}}`` for all families."""
    out: dict = {}
    if not root or not os.path.isdir(root):
        return out
    for fam in sorted(os.listdir(root)):
        path = os.path.join(root, fam, "solutions", "README.md")
        if not os.path.isfile(path):
            continue
        inside = False
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if "BKV:START" in line:
                    inside = True
                    continue
                if "BKV:END" in line:
                    break
                if not inside:
                    continue
                m = _ROW.match(line.strip())
                if not m:
                    continue
                inst, raw, status = m.group(1), m.group(2), m.group(3)
                if inst.lower() in ("instance", ":-------") or inst.startswith(":"):
                    continue
                value = None
                try:
                    value = float(raw.replace(",", ""))
                except ValueError:
                    if raw.lower() == "feasible" and fam in _FEASIBILITY_FAMILIES:
                        value = 0.0
                out[(fam, _canon(inst))] = dict(raw=raw, value=value, status=status.lower())
    return out


def bkv_for(table: dict, family: str, instance: str) -> dict | None:
    return table.get((family, _canon(instance)))


def compare_to_bkv(entry: dict | None, optimum: float, sense: int) -> dict:
    """How the enumerated optimum compares with QOBLIB's value.

    ``sense`` is +1 for a minimisation, -1 for a maximisation.  ``bkv_match`` is
    True when an ``optimal`` value is reproduced, and for a ``best known`` value
    when the enumerated optimum is at least as good (it is exact, so it cannot
    be worse unless the mapping is wrong).
    """
    if entry is None or entry.get("value") is None:
        return dict(bkv=None, bkv_raw=None if entry is None else entry.get("raw"),
                    bkv_status=None if entry is None else entry.get("status"),
                    bkv_match=None)
    v = float(entry["value"])
    tol = 1e-6 * max(1.0, abs(v))
    if entry.get("status", "").startswith("optimal"):
        match = abs(optimum - v) <= tol
    else:
        match = (sense * (optimum - v)) <= tol
    return dict(bkv=v, bkv_raw=entry.get("raw"), bkv_status=entry.get("status"),
                bkv_match=bool(match),
                bkv_gap=float(optimum - v) if math.isfinite(optimum) else None)
