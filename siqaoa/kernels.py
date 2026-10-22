"""
kernels.py -- the Numba-compiled QAOA state evolution.

This is the same unitary as every other backend, written so that a JIT can keep
it in registers.  It exists because the study's cost is dominated by the
Optimised track, which is a long sequence of *single* circuit evaluations, and
NumPy is at its worst there: it cannot fuse, so one mixer qubit costs about
eight traversals of a 2^n array (multiply into a temporary, subtract, scale,
subtract, copy back) where the arithmetic needs one.  At n = 16 and p = 40 that
is 40 layers x 16 qubits x 8 passes over a megabyte.

Exactness
---------
Nothing here is an approximation and ``fastmath`` is deliberately **off**.
``fastmath`` would let the compiler reassociate floating-point operations,
which changes results in the last bits and, worse, makes them depend on the
compiler version.  With it off, the kernel does the same operations in the same
order as the reference and agrees with Qiskit Aer to ~1e-16 -- far inside the
1e-10 tolerance ``tests/test_engine.py`` enforces on every backend.

Two exact rewrites are used, and both are algebraic identities rather than
approximations:

1.  The mixer butterfly is expanded into real arithmetic.  For
    ``U = e^{-i beta X}`` acting on an amplitude pair,

        new0 = cb*a0 - i*sb*a1 = (cb*a0r + sb*a1i) + i(cb*a0i - sb*a1r)
        new1 = cb*a1 - i*sb*a0 = (cb*a1r + sb*a0i) + i(cb*a1i - sb*a0r)

    which is the complex product written out, not a simplification of it.

2.  The cost layer multiplies by ``exp(-i gamma C(z))``.  ``C(z)`` takes only
    ``|E| + 1`` distinct values on an unweighted graph -- 25 of them at n = 16
    on a 3-regular graph, against 65 536 amplitudes -- so the exponentials are
    computed once per distinct value and gathered.  Identical inputs give
    identical outputs, so this is exact; it is simply not recomputing the same
    number 65 536 times.  Weighted graphs have generically distinct cut values
    and fall back to the direct form.
"""
from __future__ import annotations

import numpy as np

__all__ = ["available", "qaoa_probs", "warmup", "NUMBA_ERROR"]

NUMBA_ERROR = None
try:
    from numba import njit, prange
    _HAVE_NUMBA = True
except Exception as _exc:                                   # pragma: no cover
    NUMBA_ERROR = str(_exc)
    _HAVE_NUMBA = False

    def njit(*a, **k):                                      # type: ignore
        def deco(fn):
            return fn
        return deco

    prange = range                                          # type: ignore


def available() -> bool:
    return _HAVE_NUMBA


# ============================================================================
#  Kernels
# ============================================================================
@njit(cache=True, nogil=True)
def _evolve_one(cuts, uniq, inv, use_table, gam, bet, n, psi):
    """Evolve ``psi`` in place through one depth-p schedule."""
    dim = psi.shape[0]
    p = gam.shape[0]
    amp = 2.0 ** (-n / 2.0)
    for i in range(dim):
        psi[i] = complex(amp, 0.0)

    ph = np.empty(uniq.shape[0], dtype=np.complex128)

    for l in range(p):
        g = gam[l]
        # ---- cost layer: multiply by exp(-i g C(z)) --------------------
        if use_table:
            for u in range(uniq.shape[0]):
                ph[u] = np.exp(complex(0.0, -g * uniq[u]))
            for i in range(dim):
                psi[i] = psi[i] * ph[inv[i]]
        else:
            # np.exp of an imaginary argument, not cos + i sin: numba lowers
            # both to the same libm pair, but the former shares the argument
            # reduction.  Measured bit-identical on 65 536 random arguments and
            # about 10% faster, which matters because this branch is where a
            # weighted graph spends half its time.
            for i in range(dim):
                psi[i] = psi[i] * np.exp(complex(0.0, -g * cuts[i]))

        # ---- mixer: e^{-i b X} on every qubit --------------------------
        b = bet[l]
        cb = np.cos(b)
        sb = np.sin(b)
        for q in range(n):
            step = 1 << q
            for base in range(0, dim, 2 * step):
                for k in range(step):
                    i0 = base + k
                    i1 = i0 + step
                    a0 = psi[i0]
                    a1 = psi[i1]
                    a0r = a0.real
                    a0i = a0.imag
                    a1r = a1.real
                    a1i = a1.imag
                    psi[i0] = complex(cb * a0r + sb * a1i, cb * a0i - sb * a1r)
                    psi[i1] = complex(cb * a1r + sb * a0i, cb * a1i - sb * a0r)
    return psi


@njit(cache=True, nogil=True)
def _probs_serial(cuts, uniq, inv, use_table, G, B, n, out):
    m = G.shape[0]
    dim = cuts.shape[0]
    psi = np.empty(dim, dtype=np.complex128)
    for r in range(m):
        _evolve_one(cuts, uniq, inv, use_table, G[r], B[r], n, psi)
        for i in range(dim):
            re = psi[i].real
            im = psi[i].imag
            out[r, i] = re * re + im * im
    return out


@njit(cache=True, nogil=True, parallel=True)
def _probs_parallel(cuts, uniq, inv, use_table, G, B, n, out):
    """One thread per angle set.  Only useful when a batch is handed over."""
    m = G.shape[0]
    dim = cuts.shape[0]
    for r in prange(m):
        psi = np.empty(dim, dtype=np.complex128)
        _evolve_one(cuts, uniq, inv, use_table, G[r], B[r], n, psi)
        for i in range(dim):
            re = psi[i].real
            im = psi[i].imag
            out[r, i] = re * re + im * im
    return out


# ============================================================================
#  Entry point
# ============================================================================
_EMPTY_F = np.zeros(1, dtype=np.float64)
_EMPTY_I = np.zeros(1, dtype=np.int32)


def qaoa_probs(cuts, table, G, B, n, threads: int = 1, out=None):
    """Output distributions for a batch of angle sets.

    ``table`` is ``(uniq, inv)`` from the engine's distinct-cut-value cache, or
    ``None`` to use the direct form.  ``inv`` is int32 there and is kept int32
    here: the gather reads it once per amplitude per layer, so halving it
    halves that stream's memory traffic.
    """
    if not _HAVE_NUMBA:                                     # pragma: no cover
        raise RuntimeError(
            "the 'numba' backend needs numba installed (pip install numba); "
            f"import failed with: {NUMBA_ERROR}")
    G = np.ascontiguousarray(G, dtype=np.float64)
    B = np.ascontiguousarray(B, dtype=np.float64)
    cuts = np.ascontiguousarray(cuts, dtype=np.float64)
    if table is not None:
        uniq = np.ascontiguousarray(table[0], dtype=np.float64)
        inv = np.ascontiguousarray(table[1], dtype=np.int32)
        use_table = True
    else:
        uniq, inv, use_table = _EMPTY_F, _EMPTY_I, False
    if out is None:
        out = np.empty((G.shape[0], cuts.shape[0]), dtype=np.float64)
    if threads != 1 and G.shape[0] > 1:
        return _probs_parallel(cuts, uniq, inv, use_table, G, B, n, out)
    return _probs_serial(cuts, uniq, inv, use_table, G, B, n, out)


def warmup(n: int = 2, parallel: bool = False) -> float:
    """Compile the kernels, so the cost is not paid inside a timed run.

    ``cache=True`` writes the compiled code under ``__pycache__``, so this is
    paid once per machine rather than once per process -- but only if something
    calls it before the pool forks.  ``run_study.py`` does.  Returns the
    seconds spent.
    """
    import time
    if not _HAVE_NUMBA:                                     # pragma: no cover
        return 0.0
    t0 = time.perf_counter()
    dim = 1 << n
    cuts = np.arange(dim, dtype=np.float64)
    uniq, inv = np.unique(cuts, return_inverse=True)
    G = np.zeros((2, 1)); B = np.zeros((2, 1))
    for tbl in (None, (uniq, inv.astype(np.int32))):
        qaoa_probs(cuts, tbl, G, B, n, threads=1)
        if parallel:
            qaoa_probs(cuts, tbl, G, B, n, threads=0)
    return time.perf_counter() - t0
