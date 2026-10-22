"""
polynomial.py -- the pseudo-Boolean polynomials, shared with the QOBLIB benchmark.

There is one implementation, in ``siqaoa_qoblib.polynomial``: bit basis
(``PBPoly``, x^2 = x) and Walsh/spin basis (``SpinPoly``, s^2 = 1), with the
closed forms for the mean and standard deviation of a spin polynomial over all
2^n assignments.  Re-exporting rather than copying means a fix made for the
QOBLIB path is a fix here, and the two benchmarks cannot drift into disagreeing
about what a cost polynomial is.
"""
from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

from siqaoa_qoblib.polynomial import PBPoly, SpinPoly, bit_arrays   # noqa: E402,F401

__all__ = ["PBPoly", "SpinPoly", "bit_arrays"]
