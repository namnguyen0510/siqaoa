"""
hubo.py -- MIP -> higher-order binary cost, by substituting defined variables.

Why this exists
---------------
pylotus5 turns every QOBLIB model into a QUBO.  For LABS that is expensive in
qubits: the integer model

    minimise    sum_k c_k^2
    subject to  c_k = sum_i (2 x_i - 1)(2 x_{i+k} - 1),   c_k integer,  x binary

needs every c_k encoded in bits plus a Rosenberg qubit per product inside a
row -- 18 qubits at N = 4 and 27 at N = 5.  But each c_k is *defined* by its
row: it appears in that one equality, linearly, next to binaries only.
Substituting the row into the objective removes the variable and the row
together, and what is left is the native LABS cost, a degree-4 polynomial in
the N sequence bits.  That is the cost LABS-QAOA is normally run on (every
monomial is one multi-qubit Z rotation), and on the exact statevector engine it
is no more expensive to simulate than a QUBO.

What is substituted
-------------------
In the normal form pylotus5's presolve produces (minimise, rows ``=`` or
``<=``), a non-binary variable v is *defined* when

    * it appears in exactly one row entry, linearly, with coefficient a != 0,
    * that row is an equality, and every other entry of the row is binary,
    * no other variable is defined by the same row.

The row then gives ``v = P_v(x) = (b - rest(x)) / a``, a polynomial in the
binaries.  The substitution is applied only when *every* non-binary variable is
defined and *every* row is used up by a definition, so the result is an
unconstrained polynomial with no penalty weight to choose.  Anything else is
left to pylotus5's QUBO path, with the reason recorded.

The substitution is exact only if P_v(x) respects v's domain for every x: its
bounds, and integrality when v is an integer.  That is checked by enumerating
all 2^n assignments (``HuboModel.check_domains``), which the benchmark does
anyway for its ground truth; a model that fails it falls back to the QUBO path.
For LABS the check always passes (|C_k| <= N - k by construction).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .polynomial import PBPoly, SpinPoly, bit_arrays

__all__ = ["Definition", "HuboModel", "substitute_defined_variables"]

_CHUNK = 1 << 18


@dataclass
class Definition:
    var: int                  # normal-form index of the defined variable
    name: str
    row: int                  # normal-form row that defines it
    poly: PBPoly              # its value, as a polynomial in the qubits
    lb: float
    ub: float
    integer: bool


@dataclass
class HuboModel:
    """An unconstrained polynomial cost over the binaries of a MIP's normal form."""

    n: int                             # qubits
    qubit_vars: np.ndarray             # normal-form variable of each qubit
    qubit_names: list
    definitions: list                  # [Definition]
    obj_const: float
    obj_lin: dict                      # normal-form var -> coefficient
    obj_quad: dict                     # (var_i, var_j) -> coefficient, i <= j
    presolve: object                   # pylotus5 PresolveResult
    n_orig: int
    report: dict = field(default_factory=dict)

    @property
    def obj_sign(self) -> int:
        """Original objective = obj_sign * energy (energy is the minimised normal form)."""
        return int(self.presolve.obj_sign)

    # ------------------------------------------------------------ algebra
    def _value_poly(self, v: int, cache: dict) -> PBPoly:
        if v in cache:
            return cache[v]
        pos = np.flatnonzero(self.qubit_vars == v)
        if pos.size:
            p = PBPoly.var(int(pos[0]))
        else:
            p = next(d.poly for d in self.definitions if d.var == v)
        cache[v] = p
        return p

    def objective_poly(self) -> PBPoly:
        """The cost expanded in the qubits (bit basis), minimised."""
        cache: dict = {}
        out = PBPoly.constant(self.obj_const)
        for v, c in self.obj_lin.items():
            out = out + self._value_poly(v, cache) * c
        for (i, j), c in self.obj_quad.items():
            out = out + (self._value_poly(i, cache) * self._value_poly(j, cache)) * c
        return out

    def spin_poly(self) -> SpinPoly:
        return self.objective_poly().to_spin()

    # ------------------------------------------------------- enumeration
    def _vectors(self, bits) -> dict:
        vals = {int(v): bits[q] for q, v in enumerate(self.qubit_vars)}
        for d in self.definitions:
            vals[d.var] = d.poly.evaluate(bits)
        return vals

    def energies(self, chunk: int = _CHUNK) -> np.ndarray:
        """The cost at all 2^n assignments, evaluated structurally.

        Each defined variable is evaluated once as a vector and the objective is
        combined from those vectors, which is O(n^2 2^n) for LABS where the
        expanded quartic would be O(n^3 2^n).
        """
        N = 1 << self.n
        out = np.empty(N)
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            bits = bit_arrays(self.n, s, e)
            vals = self._vectors(bits)
            acc = np.full(e - s, float(self.obj_const))
            for v, c in self.obj_lin.items():
                acc += c * vals[v]
            for (i, j), c in self.obj_quad.items():
                acc += c * (vals[i] * vals[j])
            out[s:e] = acc
        return out

    def check_domains(self, chunk: int = _CHUNK):
        """``(ok, reason, ranges)``: does every P_v(x) stay inside v's domain?"""
        lo = {d.var: np.inf for d in self.definitions}
        hi = {d.var: -np.inf for d in self.definitions}
        frac = {d.var: 0.0 for d in self.definitions}
        N = 1 << self.n
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            bits = bit_arrays(self.n, s, e)
            for d in self.definitions:
                v = d.poly.evaluate(bits)
                lo[d.var] = min(lo[d.var], float(v.min()))
                hi[d.var] = max(hi[d.var], float(v.max()))
                if d.integer:
                    frac[d.var] = max(frac[d.var], float(np.abs(v - np.round(v)).max()))
        ranges = {}
        for d in self.definitions:
            ranges[d.name] = (lo[d.var], hi[d.var])
            tol = 1e-9 * max(1.0, abs(d.lb) if np.isfinite(d.lb) else 1.0,
                             abs(d.ub) if np.isfinite(d.ub) else 1.0)
            if lo[d.var] < d.lb - tol or hi[d.var] > d.ub + tol:
                return False, (f"{d.name} = P(x) ranges over [{lo[d.var]:g}, {hi[d.var]:g}], "
                               f"outside its bounds [{d.lb:g}, {d.ub:g}]"), ranges
            if d.integer and frac[d.var] > 1e-9:
                return False, f"{d.name} = P(x) is not integral for every x", ranges
        return True, "ok", ranges

    # ---------------------------------------------------------- decoding
    def decode(self, bits) -> np.ndarray:
        """One qubit assignment -> the original MIP variable vector."""
        bits = np.asarray(bits, float)
        xn = np.zeros(self.presolve.model.n_vars)
        xn[self.qubit_vars] = bits
        for d in self.definitions:
            xn[d.var] = d.poly.value(bits)
        return self.presolve.lift(xn, self.n_orig)


def substitute_defined_variables(model, policy):
    """Try the substitution on a pylotus5 ``MIPModel``.

    Returns ``(HuboModel, "ok")`` or ``(None, reason)``.  The presolve is the one
    ``policy`` prescribes, so the qubits are the binaries pylotus5 would keep.
    """
    from pylotus5.mip.model import BIN, CONT, EQ
    from pylotus5.mip.presolve import presolve

    pre = presolve(model, policy.presolve_options())
    if pre.infeasible:
        return None, "presolve found the model infeasible"
    nm = pre.model
    m = nm.n_rows
    vt, lb, ub = nm.vtype, nm.lb, nm.ub
    is_bin = (vt == BIN) | ((vt != CONT) & (lb >= 0) & (ub <= 1))
    nonbin = np.flatnonzero(~is_bin)
    if nonbin.size == 0:
        return None, "every variable is binary; the QUBO path gives the same cost"

    lin_row = np.repeat(np.arange(m), np.diff(nm.row_ptr))
    q_row = np.repeat(np.arange(m), np.diff(nm.qrow_ptr))
    occ: dict[int, list] = {int(v): [] for v in nonbin}
    for e in range(nm.col.size):
        c = int(nm.col[e])
        if c in occ:
            occ[c].append(("lin", int(lin_row[e]), e))
    for e in range(nm.qi.size):
        for c in {int(nm.qi[e]), int(nm.qj[e])}:
            if c in occ:
                occ[c].append(("quad", int(q_row[e]), e))

    qubit_vars = np.flatnonzero(is_bin)
    qubit_of = {int(v): q for q, v in enumerate(qubit_vars)}
    defs, used = [], set()
    for v in nonbin:
        v = int(v)
        name = nm.var_names[v]
        hits = occ[v]
        if not hits:
            return None, f"{name} appears in no row, so no row defines it"
        if len(hits) != 1:
            return None, f"{name} appears in {len(hits)} row entries"
        kind, r, e = hits[0]
        if kind != "lin":
            return None, f"{name} appears inside a product in a row"
        if nm.sense[r] != EQ:
            return None, f"the row holding {name} is an inequality"
        if r in used:
            return None, f"row {r} would define two variables"
        a = float(nm.val[e])
        poly = PBPoly.constant(float(nm.rhs[r]) / a)
        for e2 in range(int(nm.row_ptr[r]), int(nm.row_ptr[r + 1])):
            if e2 == e:
                continue
            c2 = int(nm.col[e2])
            if not is_bin[c2]:
                return None, f"the row defining {name} also holds non-binary {nm.var_names[c2]}"
            poly.add_term((qubit_of[c2],), -float(nm.val[e2]) / a)
        for e2 in range(int(nm.qrow_ptr[r]), int(nm.qrow_ptr[r + 1])):
            i, j = int(nm.qi[e2]), int(nm.qj[e2])
            if not (is_bin[i] and is_bin[j]):
                return None, f"the row defining {name} holds a product of non-binaries"
            poly.add_term((qubit_of[i], qubit_of[j]), -float(nm.qv[e2]) / a)
        used.add(r)
        defs.append(Definition(var=v, name=name, row=r, poly=poly, lb=float(lb[v]),
                               ub=float(ub[v]), integer=bool(vt[v] != CONT)))
    if len(used) != m:
        return None, (f"{m - len(used)} constraint row(s) remain after the substitution; "
                      "the HUBO path handles models that become unconstrained")

    obj_lin = {int(v): float(nm.obj_lin[v]) for v in np.flatnonzero(nm.obj_lin)}
    obj_quad: dict = {}
    for i, j, c in zip(nm.obj_qi, nm.obj_qj, nm.obj_qv):
        key = (int(min(i, j)), int(max(i, j)))
        obj_quad[key] = obj_quad.get(key, 0.0) + float(c)
    hm = HuboModel(
        n=int(qubit_vars.size), qubit_vars=qubit_vars,
        qubit_names=[nm.var_names[v] for v in qubit_vars], definitions=defs,
        obj_const=float(nm.obj_const), obj_lin=obj_lin, obj_quad=obj_quad,
        presolve=pre, n_orig=model.n_vars,
        report=dict(hubo_defined_vars=len(defs), hubo_rows_substituted=len(used),
                    **{f"pre_{k}": v for k, v in pre.log.items()}))
    return hm, "ok"
