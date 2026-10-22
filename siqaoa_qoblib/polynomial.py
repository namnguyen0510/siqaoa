"""
polynomial.py -- pseudo-Boolean polynomials in the bit basis and the spin basis.

Two small classes, both dictionaries from a monomial (a sorted tuple of qubit
indices) to a coefficient.

``PBPoly``   f(x) = sum_S c_S prod_{i in S} x_i,   x_i in {0, 1}
             x_i^2 = x_i, so a product of monomials is the *union* of their
             index sets.  This is the basis MIP rows and objectives are written
             in, and the one the HUBO substitution works in.

``SpinPoly`` f(s) = sum_S c_S prod_{i in S} s_i,   s_i = 1 - 2 x_i in {+1, -1}
             s_i^2 = 1, so a product is the *symmetric difference*.  This is
             the Walsh basis, the one a QAOA cost layer is built from: every
             monomial S becomes one exp(-i gamma c_S Z_S) rotation.  The
             monomials are orthonormal under the uniform measure on bitstrings,
             hence the closed forms

                 mean     mu    = c_{}
                 std      sigma = sqrt( sum_{S != {}} c_S^2 )

             which ``QoblibProblem`` checks against the full enumeration on
             every instance it builds (the generalisation of the MaxCut
             identity sigma_E = (1/2) sqrt(sum w^2) used in calibrate_grid).

Bit order everywhere: qubit q is bit q of the basis-state index, as in
``siqaoa.engine`` and Qiskit.
"""
from __future__ import annotations

import math
from itertools import combinations

import numpy as np

__all__ = ["PBPoly", "SpinPoly", "bit_arrays"]


def _key(idx) -> tuple:
    return tuple(sorted(set(int(i) for i in idx)))


def bit_arrays(n: int, start: int, stop: int, dtype=np.float64) -> list:
    """``[bit_q(z) for z in range(start, stop)]`` for q = 0..n-1, as arrays."""
    idx = np.arange(start, stop, dtype=np.int64)
    return [((idx >> q) & 1).astype(dtype) for q in range(n)]


class _Poly:
    __slots__ = ("terms",)

    def __init__(self, terms=None):
        self.terms: dict[tuple, float] = {}
        for k, c in (terms or {}).items():
            self.add_term(k, c)

    # --------------------------------------------------------- construction
    def add_term(self, key, coeff: float) -> None:
        coeff = float(coeff)
        if coeff == 0.0:
            return
        k = _key(key)
        v = self.terms.get(k, 0.0) + coeff
        if v == 0.0:
            self.terms.pop(k, None)
        else:
            self.terms[k] = v

    @classmethod
    def constant(cls, c: float):
        p = cls()
        p.add_term((), c)
        return p

    @classmethod
    def var(cls, i: int, c: float = 1.0):
        p = cls()
        p.add_term((int(i),), c)
        return p

    def copy(self):
        p = type(self)()
        p.terms = dict(self.terms)
        return p

    # ---------------------------------------------------------- arithmetic
    def _combine(self, a: tuple, b: tuple) -> tuple:
        raise NotImplementedError

    def __add__(self, other):
        out = self.copy()
        if isinstance(other, _Poly):
            for k, c in other.terms.items():
                out.add_term(k, c)
        else:
            out.add_term((), float(other))
        return out

    __radd__ = __add__

    def __neg__(self):
        out = type(self)()
        out.terms = {k: -c for k, c in self.terms.items()}
        return out

    def __sub__(self, other):
        return self + (-other if isinstance(other, _Poly) else -float(other))

    def __rsub__(self, other):
        return (-self) + other

    def __mul__(self, other):
        if not isinstance(other, _Poly):
            f = float(other)
            out = type(self)()
            if f != 0.0:
                out.terms = {k: c * f for k, c in self.terms.items()}
            return out
        out = type(self)()
        for ka, ca in self.terms.items():
            for kb, cb in other.terms.items():
                out.add_term(self._combine(ka, kb), ca * cb)
        return out

    __rmul__ = __mul__

    # ------------------------------------------------------------ readout
    @property
    def const(self) -> float:
        return float(self.terms.get((), 0.0))

    def degree(self) -> int:
        return max((len(k) for k in self.terms), default=0)

    def degree_counts(self) -> dict:
        """Number of monomials of each degree >= 1, e.g. ``{1: 20, 2: 190}``."""
        out: dict[int, int] = {}
        for k in self.terms:
            if k:
                out[len(k)] = out.get(len(k), 0) + 1
        return dict(sorted(out.items()))

    def variables(self) -> set:
        return {i for k in self.terms for i in k}

    def __len__(self) -> int:
        return len(self.terms)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({len(self.terms)} terms, degree {self.degree()})"


class PBPoly(_Poly):
    """Polynomial in binary variables, ``x_i^2 = x_i``."""

    def _combine(self, a, b):
        return tuple(sorted(set(a) | set(b)))

    def evaluate(self, bits) -> np.ndarray:
        """Value at every column of ``bits`` (a list of per-qubit 0/1 arrays)."""
        m = len(bits[0]) if len(bits) else 1
        out = np.full(m, self.const)
        for k, c in self.terms.items():
            if not k:
                continue
            t = bits[k[0]]
            for i in k[1:]:
                t = t * bits[i]
            out += c * t
        return out

    def value(self, x) -> float:
        """Value at one assignment ``x`` (indexable by qubit)."""
        v = self.const
        for k, c in self.terms.items():
            if k and all(x[i] for i in k):
                v += c
        return float(v)

    def to_spin(self) -> "SpinPoly":
        """``x_i = (1 - s_i) / 2`` expanded monomial by monomial."""
        out = SpinPoly()
        for k, c in self.terms.items():
            d = len(k)
            scale = c / (1 << d)
            for r in range(d + 1):
                sign = -1.0 if r % 2 else 1.0
                for sub in combinations(k, r):
                    out.add_term(sub, sign * scale)
        return out


class SpinPoly(_Poly):
    """Polynomial in spins, ``s_i^2 = 1``; the Walsh / Ising form."""

    def _combine(self, a, b):
        return tuple(sorted(set(a) ^ set(b)))

    @property
    def mu(self) -> float:
        """Mean over the uniform distribution on bitstrings."""
        return self.const

    @property
    def sigma(self) -> float:
        """Standard deviation over the uniform distribution, in closed form."""
        return float(math.sqrt(sum(c * c for k, c in self.terms.items() if k)))

    def evaluate(self, bits) -> np.ndarray:
        """Value at every column of ``bits`` (per-qubit 0/1 arrays), with s = 1 - 2x."""
        m = len(bits[0]) if len(bits) else 1
        out = np.full(m, self.const)
        for k, c in self.terms.items():
            if not k:
                continue
            t = 1.0 - 2.0 * bits[k[0]]
            for i in k[1:]:
                t = t * (1.0 - 2.0 * bits[i])
            out += c * t
        return out

    def is_z2_symmetric(self) -> bool:
        """True when every monomial has even degree, i.e. f(s) = f(-s)."""
        return all(len(k) % 2 == 0 for k in self.terms)

    def pauli_terms(self, scale: float = 1.0) -> list:
        """``[(qubits, coeff * scale), ...]`` for every non-constant monomial."""
        return [(list(k), float(c * scale)) for k, c in sorted(self.terms.items()) if k]
