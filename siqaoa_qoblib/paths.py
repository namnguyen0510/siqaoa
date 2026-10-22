"""
paths.py -- where the code bases this benchmark builds on live.

    siqaoa     the directory above this package (siQAOA_qs/), imported in place
    pylotus5   lotus-qubo/codebase_v5/pylotus5, the MIP -> QUBO mapping
    QOBLIB     lotus-qubo/QOBLIB-main, the instances

Each is found from, in order: an explicit argument, an environment variable
(``PYLOTUS5_PATH``, ``QOBLIB_ROOT``), then a walk upwards from this file looking
for the usual folder names.  Nothing is copied.  pylotus5 is imported where it
lives, so a fix made there is picked up here without touching this package.
"""
from __future__ import annotations

import os
import sys

__all__ = ["SIQAOA_ROOT", "ensure_siqaoa", "find_pylotus5", "ensure_pylotus5",
           "find_qoblib", "find_pylotus5_summary"]

HERE = os.path.dirname(os.path.abspath(__file__))
#: siQAOA_qs/, the directory holding both ``siqaoa`` and this package
SIQAOA_ROOT = os.path.dirname(HERE)

_FAMILY_DIRS = ("01-marketsplit", "02-labs", "07-independentset")


def _add(path: str) -> None:
    if path and path not in sys.path:
        sys.path.insert(0, path)


def ensure_siqaoa() -> None:
    """Make ``import siqaoa`` resolve to the package next to this one."""
    _add(SIQAOA_ROOT)


def _walk_up(start: str, names, levels: int = 6):
    base = os.path.abspath(start)
    for _ in range(levels):
        for name in names:
            cand = os.path.join(base, name)
            if os.path.isdir(cand):
                yield cand
        parent = os.path.dirname(base)
        if parent == base:
            break
        base = parent


def _pylotus5_parent(path: str) -> str | None:
    """The directory that contains ``pylotus5/``, given it or the package itself."""
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(os.path.join(path, "pylotus5", "__init__.py")):
        return path
    if os.path.basename(path) == "pylotus5" and os.path.isfile(os.path.join(path, "__init__.py")):
        return os.path.dirname(path)
    return None


def find_pylotus5(explicit: str | None = None) -> str:
    """Directory containing the ``pylotus5`` package (codebase_v5)."""
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("PYLOTUS5_PATH"):
        cands.append(os.environ["PYLOTUS5_PATH"])
    cands += list(_walk_up(SIQAOA_ROOT, ["codebase_v5"]))
    for c in cands:
        found = _pylotus5_parent(c)
        if found:
            return found
    raise FileNotFoundError(
        "pylotus5 (codebase_v5) not found. Pass --pylotus5 PATH or set PYLOTUS5_PATH to "
        "the codebase_v5 directory; the default search looks for a 'codebase_v5' folder "
        f"above {SIQAOA_ROOT}.")


def ensure_pylotus5(explicit: str | None = None):
    """Import pylotus5, from ``explicit`` / ``PYLOTUS5_PATH`` / codebase_v5 in that order."""
    import importlib

    if explicit or os.environ.get("PYLOTUS5_PATH"):
        _add(find_pylotus5(explicit))
    else:
        try:
            return importlib.import_module("pylotus5")
        except ImportError:
            _add(find_pylotus5(None))
    return importlib.import_module("pylotus5")


def find_qoblib(explicit: str | None = None) -> str:
    """The QOBLIB checkout (the directory holding ``01-marketsplit`` ... ``10-topology``)."""
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("QOBLIB_ROOT"):
        cands.append(os.environ["QOBLIB_ROOT"])
    cands += list(_walk_up(SIQAOA_ROOT, ["QOBLIB-main", "QOBLIB"]))
    for c in cands:
        c = os.path.abspath(os.path.expanduser(c))
        if any(os.path.isdir(os.path.join(c, d)) for d in _FAMILY_DIRS):
            return c
    raise FileNotFoundError(
        "QOBLIB checkout not found. Pass --qoblib-root PATH or set QOBLIB_ROOT; the default "
        f"search looks for 'QOBLIB-main' above {SIQAOA_ROOT}.")


def find_pylotus5_summary(pylotus5_parent: str | None) -> str | None:
    """codebase_v5/results/qubo_summary.csv, the qubit counts of every QOBLIB LP file."""
    if not pylotus5_parent:
        return None
    path = os.path.join(pylotus5_parent, "results", "qubo_summary.csv")
    return path if os.path.isfile(path) else None
