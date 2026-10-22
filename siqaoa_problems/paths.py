"""
paths.py -- make ``import siqaoa`` resolve to the package next to this one.

The benchmark imports siqaoa in place rather than installing it, so a fix made
there is picked up here without copying anything.  This is the same helper the
QOBLIB benchmark uses; it is repeated rather than imported so that this package
has no import-time dependency on that one.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
#: siQAOA_qs/, the directory holding both ``siqaoa`` and this package
SIQAOA_ROOT = os.path.dirname(HERE)

__all__ = ["SIQAOA_ROOT", "ensure_siqaoa"]


def ensure_siqaoa() -> None:
    if SIQAOA_ROOT not in sys.path:
        sys.path.insert(0, SIQAOA_ROOT)
