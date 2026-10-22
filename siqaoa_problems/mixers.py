"""
mixers.py -- the mixing layers, and the subspace each one is trapped in.

Three mixers, all applied to a ``(m, 2^n)`` batch of statevectors in place.

``X``            e^{-i beta sum_q X_q}, the standard QAOA mixer.  Reaches every
                 state, starts from the uniform superposition, and is the only
                 mixer an unconstrained family needs.  The penalty track uses it
                 for every family: the constraint lives in the cost, not here.

``xy-ring``      the parity ring mixer, a fixed-order product of two-qubit
                 e^{-i beta (X_a X_b + Y_a Y_b)/2} rotations on the even pairs
                 of the ring and then the odd ones.  Each factor acts as a
                 rotation inside span{|01>, |10>} and as the identity on |00>
                 and |11>, so Hamming weight is exactly conserved.  Started from
                 the Dicke state |D^n_K>, the uniform superposition over the
                 K-hot strings, the whole evolution stays inside the
                 ``sum_i x_i = K`` subspace and the cardinality constraint needs
                 no penalty at all.  Adjacent transpositions generate the full
                 symmetric group, so the ring is ergodic on that subspace.

``independence`` Hadfield's partial mixer, a fixed-order product over vertices
                 of ``exp(-i beta X_v P_v)`` where ``P_v`` projects onto the
                 states whose neighbours all equal ``control``.  With
                 ``control = 0`` and the empty set as the start, flipping v is
                 allowed exactly when it keeps the set independent, so the
                 evolution never leaves the independent sets.  With
                 ``control = 1`` and the full set as the start, the same
                 construction stays inside the vertex covers.  Max-clique uses
                 ``control = 0`` on the complement graph.

Both constrained mixers are defined as an *ordered product*, not as the
exponential of a sum: their factors do not commute, and the ordered product is
the operator the quantum alternating operator ansatz specifies.  It is exactly
unitary and exactly subspace-preserving, which is what matters; it is not an
approximation to anything and carries no Trotter error.

What this costs elsewhere
-------------------------
The numba kernel in ``siqaoa`` fuses the cost phase with the X mixer, so it can
only run the X mixer.  A constrained mixer therefore runs on the numpy path.
Measured at n = 16, p = 40 that is roughly 3x slower per circuit, which the
records carry in ``seconds``; no metric is affected.

The initial states are free on a simulator and are not free on hardware: a
Dicke state needs an O(n K) preparation circuit and the independence mixer's
multi-controlled rotations cost more than an RX.  This benchmark measures
circuit *evaluations* and schedule quality, not gate counts, so nothing here
prices that -- a comparison of the two tracks on hardware would have to.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["Mixer", "XMixer", "XYRingMixer", "IndependenceMixer", "build_mixer",
           "MIXERS"]

MIXERS = {
    "X": "e^{-i beta sum X_q}, uniform start, reaches every state",
    "xy-ring": "parity ring XY mixer, Dicke start, conserves Hamming weight",
    "independence": "Hadfield partial mixer, conserves independent sets / covers",
}


class Mixer:
    """A mixing layer and the subspace it preserves."""

    key = "?"
    #: True when ``siqaoa``'s fused numba kernel can apply this mixer
    fused = False

    def __init__(self, n: int):
        self.n = int(n)

    # ------------------------------------------------------------ interface
    def initial_state(self) -> np.ndarray:
        raise NotImplementedError

    def reachable(self) -> np.ndarray:
        """Boolean mask of the states the ansatz can put amplitude on."""
        raise NotImplementedError

    def apply(self, psi: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """``(m, 2^n)`` batch, one beta per row, modified in place."""
        raise NotImplementedError

    def qiskit_layer(self, qc, beta: float) -> None:
        """Append the exact gates of this layer, for the cross-check tests."""
        raise NotImplementedError

    def describe(self) -> dict:
        r = self.reachable()
        return dict(mixer=self.key, reachable=int(r.sum()),
                    reachable_fraction=float(r.mean()))

    # -------------------------------------------------------------- helpers
    @staticmethod
    def _rot(psi, a_idx, b_idx, cos, sin):
        """Two-level rotation [[c, -is], [-is, c]] on the paired columns."""
        a = psi[:, a_idx]
        b = psi[:, b_idx]
        na = cos * a - sin * b
        nb = cos * b - sin * a
        psi[:, a_idx] = na
        psi[:, b_idx] = nb


class XMixer(Mixer):
    key = "X"
    fused = True

    def initial_state(self) -> np.ndarray:
        return np.full(1 << self.n, 2.0 ** (-self.n / 2), dtype=complex)

    def reachable(self) -> np.ndarray:
        return np.ones(1 << self.n, dtype=bool)

    def apply(self, psi: np.ndarray, beta: np.ndarray) -> np.ndarray:
        from siqaoa.engine import _mix
        return _mix(psi, np.asarray(beta, float), self.n)

    def qiskit_layer(self, qc, beta: float) -> None:
        qc.rx(2.0 * float(beta), range(self.n))


class XYRingMixer(Mixer):
    """Hamming-weight-preserving ring mixer for a cardinality constraint."""

    key = "xy-ring"

    def __init__(self, n: int, cardinality: int):
        super().__init__(n)
        self.K = int(cardinality)
        if not 0 <= self.K <= self.n:
            raise ValueError(f"cardinality {self.K} outside [0, {n}]")
        pairs = [(q, (q + 1) % n) for q in range(n)] if n > 2 else [(0, 1)]
        if n == 2:
            pairs = [(0, 1)]
        # parity colouring: even pairs commute with each other, odd likewise;
        # an odd ring leaves one pair over, which is applied last
        self.passes = [[p for p in pairs if p[0] % 2 == 0],
                       [p for p in pairs if p[0] % 2 == 1]]
        self._idx = {}
        idx = np.arange(1 << n, dtype=np.int64)
        for a, b in pairs:
            ba = (idx >> a) & 1
            bb = (idx >> b) & 1
            u = np.flatnonzero((ba == 0) & (bb == 1))      # |0_a 1_b>
            self._idx[(a, b)] = (u, (u | (1 << a)) & ~(1 << b))
        self._weight = None

    def _popcount(self) -> np.ndarray:
        if self._weight is None:
            idx = np.arange(1 << self.n, dtype=np.int64)
            w = np.zeros(1 << self.n, dtype=np.int16)
            for q in range(self.n):
                w += ((idx >> q) & 1).astype(np.int16)
            self._weight = w
        return self._weight

    def initial_state(self) -> np.ndarray:
        psi = np.zeros(1 << self.n, dtype=complex)
        sel = self.reachable()
        psi[sel] = 1.0 / math.sqrt(int(sel.sum()))
        return psi

    def reachable(self) -> np.ndarray:
        return self._popcount() == self.K

    def apply(self, psi: np.ndarray, beta: np.ndarray) -> np.ndarray:
        b = np.asarray(beta, float).reshape(-1, 1)
        cos = np.cos(b)
        sin = 1j * np.sin(b)
        for group in self.passes:
            for pair in group:
                u, v = self._idx[pair]
                self._rot(psi, u, v, cos, sin)
        return psi

    def qiskit_layer(self, qc, beta: float) -> None:
        # e^{-i beta (XX + YY)/2} = RXX(beta) RYY(beta): XX and YY commute here
        for group in self.passes:
            for a, b in group:
                qc.rxx(float(beta), a, b)
                qc.ryy(float(beta), a, b)


class IndependenceMixer(Mixer):
    """Hadfield's partial mixer: flip a vertex only when that keeps it feasible."""

    key = "independence"

    def __init__(self, n: int, adjacency, control: int = 0, start: str = "zeros"):
        super().__init__(n)
        self.adjacency = [list(map(int, a)) for a in adjacency]
        self.control = int(control)
        self.start = start
        idx = np.arange(1 << n, dtype=np.int64)
        self._low = []
        for v in range(n):
            ok = np.ones(1 << n, dtype=bool)
            for u in self.adjacency[v]:
                bit = ((idx >> u) & 1).astype(bool)
                ok &= bit if self.control == 1 else ~bit
            low = np.flatnonzero(ok & (((idx >> v) & 1) == 0))
            self._low.append((low.astype(np.int64), (low | (1 << v)).astype(np.int64)))
        self._reach = None

    def initial_state(self) -> np.ndarray:
        psi = np.zeros(1 << self.n, dtype=complex)
        psi[0 if self.start == "zeros" else (1 << self.n) - 1] = 1.0
        return psi

    def reachable(self) -> np.ndarray:
        """The feasible set: no edge with both endpoints at ``1 - control``."""
        if self._reach is None:
            idx = np.arange(1 << self.n, dtype=np.int64)
            ok = np.ones(1 << self.n, dtype=bool)
            bad = 1 - self.control
            for v in range(self.n):
                bv = ((idx >> v) & 1) == bad
                for u in self.adjacency[v]:
                    if u <= v:
                        continue
                    ok &= ~(bv & (((idx >> u) & 1) == bad))
            self._reach = ok
        return self._reach

    def apply(self, psi: np.ndarray, beta: np.ndarray) -> np.ndarray:
        b = np.asarray(beta, float).reshape(-1, 1)
        cos = np.cos(b)
        sin = 1j * np.sin(b)
        for lo, hi in self._low:
            if lo.size:
                self._rot(psi, lo, hi, cos, sin)
        return psi

    def qiskit_layer(self, qc, beta: float) -> None:
        for v in range(self.n):
            ctrl = self.adjacency[v]
            if not ctrl:
                qc.rx(2.0 * float(beta), v)
                continue
            if self.control == 0:
                qc.x(ctrl)
            qc.mcrx(2.0 * float(beta), ctrl, v)
            if self.control == 0:
                qc.x(ctrl)


def build_mixer(key: str, n: int, data: dict | None = None) -> Mixer:
    """The mixer a family asked for, from the data its generator recorded."""
    data = data or {}
    if key == "X":
        return XMixer(n)
    if key == "xy-ring":
        if data.get("kind") != "xy-ring":
            raise ValueError("this family does not define a cardinality constraint, "
                             "so the xy-ring mixer has no subspace to preserve")
        return XYRingMixer(n, data["cardinality"])
    if key == "independence":
        if data.get("kind") != "independence":
            raise ValueError("this family does not define an independence structure, "
                             "so the independence mixer has nothing to preserve")
        return IndependenceMixer(n, data["adjacency"], control=data.get("control", 0),
                                 start=data.get("start", "zeros"))
    raise ValueError(f"unknown mixer {key!r}; choose from {sorted(MIXERS)}")
