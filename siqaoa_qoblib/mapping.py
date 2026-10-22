"""
mapping.py -- one QOBLIB model file -> a diagonal QAOA cost with exact ground truth.

The pipeline for one LP file
----------------------------
1. ``pylotus5.read_lp``                       the MIP exactly as QOBLIB ships it
2. HUBO substitution (``hubo.py``)            when every non-binary variable is
                                              defined by an equality (LABS): an
                                              N-qubit polynomial, no penalty
   otherwise ``pylotus5.mip_to_qubo``         presolve, bounded-coefficient binary
                                              encoding, slack-free penalties where
                                              possible, squared penalties otherwise
3. enumeration of all 2^n assignments        the energy E(z) the QAOA cost is built
                                              from, and, for every z, the decoded
                                              MIP point, whether it is feasible, and
                                              its objective in the model's own sense
4. ground truth and checks                    E_min and every ground state; the MIP
                                              optimum over decoded feasible points;
                                              whether the penalty is exact (every
                                              ground state decodes to a MIP optimum);
                                              the closed-form mean and width of the
                                              Walsh expansion against the enumeration;
                                              QOBLIB's best-known value

Nothing here is heuristic.  An instance whose penalty turns out not to be exact
is kept but flagged (``penalty_exact = False``) so the report can say so, and
``--penalty-factor`` below 1 is the only way to produce one: pylotus5's default
weight is provably exact for integer data.

Workers rebuild the instance from the LP file rather than receiving 2^n-long
arrays, and check the SHA-1 of the energy vector against the parent's, so a
run cannot silently mix two different mappings of the same file.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from .bkv import bkv_for, compare_to_bkv
from .hubo import substitute_defined_variables
from .polynomial import SpinPoly, bit_arrays

__all__ = ["InstanceSpec", "MappedInstance", "map_instance", "TooManyQubits",
           "qubo_energies", "qubo_spin", "energy_sha1", "MAX_ENUM_QUBITS"]

_CHUNK = 1 << 18
#: hard ceiling on enumeration; above this the 2^n arrays stop fitting a laptop
MAX_ENUM_QUBITS = 28


class TooManyQubits(ValueError):
    """The mapped instance is larger than the requested qubit ceiling."""

    def __init__(self, n: int, limit: int, encoding: str):
        super().__init__(f"{encoding} needs {n} qubits, above the limit of {limit}")
        self.n, self.limit, self.encoding = n, limit, encoding


# ============================================================================
#  Specification
# ============================================================================
@dataclass
class InstanceSpec:
    """Everything needed to rebuild one mapped instance, in a worker or later."""

    key: str                  # family/model[/subset]/instance, pylotus5's ModelFile.key
    family: str
    model: str
    subset: str
    instance: str
    path: str
    bytes: int = 0
    policy: str = "tight"
    hubo: str = "auto"        # "auto": substitute defined variables when possible; "off"
    penalty_factor: float = 1.0

    @property
    def class_key(self) -> str:
        """The calibration class: instances of one formulation (and subset)."""
        parts = [self.family, self.model] + ([self.subset] if self.subset else [])
        return "/".join(parts)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "InstanceSpec":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})

    @classmethod
    def from_model_file(cls, mf, policy="tight", hubo="auto", penalty_factor=1.0):
        return cls(key=mf.key, family=mf.family, model=mf.model, subset=mf.subset,
                   instance=mf.instance, path=mf.path, bytes=int(mf.bytes),
                   policy=policy, hubo=hubo, penalty_factor=float(penalty_factor))


# ============================================================================
#  Evaluation helpers
# ============================================================================
def qubo_energies(q, chunk: int = _CHUNK) -> np.ndarray:
    """``E(z)`` of a pylotus5 QUBO at every z in [0, 2^n).

    Accumulated term by term in a fixed order, never through BLAS: a matrix
    product may sum in a thread-count-dependent order, and the parent and its
    workers must produce bit-identical energies (their SHA-1 is compared).
    """
    n = int(q.n)
    N = 1 << n
    diag = q.rows == q.cols
    dr, dv = q.rows[diag].astype(int), q.vals[diag]
    orr, oc, ov = q.rows[~diag].astype(int), q.cols[~diag].astype(int), q.vals[~diag]
    out = np.empty(N)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        bits = bit_arrays(n, s, e)
        acc = np.full(e - s, float(q.offset))
        for r, v in zip(dr, dv):
            acc += v * bits[r]
        for r, c, v in zip(orr, oc, ov):
            acc += v * (bits[r] * bits[c])
        out[s:e] = acc
    return out


def qubo_spin(q) -> SpinPoly:
    """The Ising form of a pylotus5 QUBO (``x = (1 - s)/2``) as a SpinPoly."""
    h, (Ji, Jj, Jv), off = q.to_ising()
    sp = SpinPoly()
    sp.add_term((), off)
    for i in np.flatnonzero(h):
        sp.add_term((int(i),), float(h[i]))
    for i, j, v in zip(Ji, Jj, Jv):
        sp.add_term((int(i), int(j)), float(v))
    return sp


def energy_sha1(E: np.ndarray) -> str:
    return hashlib.sha1(np.ascontiguousarray(E, dtype=np.float64).tobytes()).hexdigest()


def _decode_masks(model, vm, nq: int, chunk: int = 1 << 16):
    """For every z: is the decoded MIP point feasible, and what is its objective.

    The decoding is pylotus5's (``VariableMap.decode``) vectorised: variable bits
    -> normal-form values -> lifted to the original variables (fixed ones
    restored).  Slack and auxiliary qubits do not enter the decoded point, so a
    bitstring with an inconsistent slack still decodes to the MIP point its
    variable bits encode -- which is what a user of the sample would read off.
    Feasibility is checked on the *original* model (rows, bounds, integrality).
    """
    enc, pre = vm.encoding, vm.presolve
    nb = int(vm.n_var_bits)
    owner = enc.bit_owner()
    W = np.zeros((nb, enc.n_vars))
    W[np.arange(nb), owner] = enc.bit_coef
    n_orig, m = model.n_vars, model.n_rows

    A = np.zeros((m, n_orig))
    rows = np.repeat(np.arange(m), np.diff(model.row_ptr))
    np.add.at(A, (rows, model.col), model.val)
    # quadratic parts as dense matrices, so x^T Q x is one BLAS product per chunk
    qrows = np.repeat(np.arange(m), np.diff(model.qrow_ptr))
    Qrow = {}
    for r, i, j, v in zip(qrows, model.qi, model.qj, model.qv):
        Qrow.setdefault(int(r), np.zeros((n_orig, n_orig)))[i, j] += v
    Qobj = None
    if model.obj_qv.size:
        Qobj = np.zeros((n_orig, n_orig))
        np.add.at(Qobj, (model.obj_qi, model.obj_qj), model.obj_qv)
    tol_row = 1e-6 * np.maximum(1.0, np.abs(model.rhs))
    EQ, LE = 0, 1
    is_eq = model.sense == EQ
    is_le = model.sense == LE
    lb, ub = model.lb, model.ub
    int_mask = model.vtype != 0                                   # CONT == 0

    N = 1 << nq
    feasible = np.empty(N, dtype=bool)
    objective = np.empty(N)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        B = np.stack(bit_arrays(nb, s, e), axis=1) if nb else np.zeros((e - s, 0))
        Xn = enc.offset[None, :] + enc.step[None, :] * (B @ W)
        X = np.empty((e - s, n_orig))
        X[:, pre.orig_index] = Xn
        if pre.fixed_index.size:
            X[:, pre.fixed_index] = pre.fixed_value
        act = X @ A.T if m else np.zeros((e - s, 0))
        for r, Q in Qrow.items():
            act[:, r] += np.einsum("ki,ki->k", X @ Q, X)
        res = act - model.rhs[None, :]
        ok = np.ones(e - s, dtype=bool)
        if m:
            ok &= np.all(np.where(is_eq[None, :], np.abs(res) <= tol_row[None, :],
                                  np.where(is_le[None, :], res <= tol_row[None, :],
                                           res >= -tol_row[None, :])), axis=1)
        with np.errstate(invalid="ignore"):
            ok &= np.all((X >= lb[None, :] - 1e-9) & (X <= ub[None, :] + 1e-9), axis=1)
        if int_mask.any():
            ok &= np.all(np.abs(X[:, int_mask] - np.round(X[:, int_mask])) <= 1e-9, axis=1)
        f = model.obj_const + X @ model.obj_lin
        if Qobj is not None:
            f = f + np.einsum("ki,ki->k", X @ Qobj, X)
        feasible[s:e] = ok
        objective[s:e] = f
    return feasible, objective


def _gamma_unit(E: np.ndarray):
    """Largest g with every E(z) - E_min an integer multiple of g, or None.

    Then exp(-i (gamma + 2 pi / g) E) = exp(-i gamma E) up to a global phase,
    so gamma has period 2 pi / g in the physical units of E.
    """
    d = E - E.min()
    scale = max(1.0, float(np.abs(d).max()))
    if np.abs(d - np.round(d)).max() > 1e-9 * scale or scale > 2.0 ** 52:
        return None
    u = np.unique(np.round(d).astype(np.int64))
    u = u[u > 0]
    if u.size == 0:
        return None
    return int(np.gcd.reduce(u))


# ============================================================================
#  The mapped instance
# ============================================================================
@dataclass
class MappedInstance:
    spec: InstanceSpec
    encoding: str                   # "qubo" or "hubo"
    n: int
    energies: np.ndarray            # E(z), minimised, physical units (penalties included)
    feasible: np.ndarray            # bool, decode(z) is feasible for the original MIP
    mip_obj: np.ndarray             # objective of decode(z), in the model's own sense
    obj_sense: int                  # +1 the model minimises, -1 it maximises
    spin: SpinPoly | None
    mip_opt_mask: np.ndarray = None # bool, decode(z) is feasible and optimal for the MIP
    decode: object = None           # callable bits -> original MIP vector
    info: dict = field(default_factory=dict)

    @property
    def min_sense_obj(self) -> np.ndarray:
        return self.obj_sense * self.mip_obj


def map_instance(spec: InstanceSpec, max_qubits: int = 22, bkv_table: dict | None = None,
                 with_spin: bool = True) -> MappedInstance:
    """Build, enumerate and verify one instance.  Raises ``TooManyQubits``."""
    from pylotus5 import mip_to_qubo, read_lp
    from pylotus5.qubo.policy import get_policy

    t0 = time.perf_counter()
    limit = int(min(max_qubits, MAX_ENUM_QUBITS))
    model = read_lp(spec.path)
    policy = get_policy(spec.policy, penalty_factor=float(spec.penalty_factor))
    info: dict = dict(key=spec.key, class_key=spec.class_key, policy=spec.policy,
                      penalty_factor=float(spec.penalty_factor))
    info.update({f"mip_{k}": v for k, v in model.counts().items()})

    encoding, hm, why = "qubo", None, "hubo disabled"
    if spec.hubo == "auto":
        hm, why = substitute_defined_variables(model, policy)
        if hm is not None:
            if hm.n > limit:
                raise TooManyQubits(hm.n, limit, "hubo")
            ok, reason, ranges = hm.check_domains()
            if ok:
                encoding = "hubo"
                info["hubo_ranges"] = {k: list(v) for k, v in ranges.items()}
            else:
                why, hm = f"domain check failed: {reason}", None
    info["hubo_note"] = "applied" if encoding == "hubo" else why

    if encoding == "hubo":
        n = hm.n
        E = hm.energies()
        feasible = np.ones(E.size, dtype=bool)
        sense = int(model.obj_sense)
        mip_obj = hm.obj_sign * E                   # objective in the model's own sense
        spin = hm.spin_poly() if with_spin else None
        decode = hm.decode
        info.update(hm.report)
        info.update(q_total=n, qubits_from="binary variables after substitution",
                    lam=0.0)
    else:
        res = mip_to_qubo(model, policy)
        if res.qubo is None:
            raise ValueError(f"{spec.key}: pylotus5 did not build a QUBO "
                             f"({res.report.get('status')}: {res.report.get('note', '')})")
        q, vm = res.qubo, res.varmap
        n = int(q.n)
        if n > limit:
            raise TooManyQubits(n, limit, "qubo")
        E = qubo_energies(q)
        feasible, mip_obj = _decode_masks(model, vm, n)
        sense = int(model.obj_sense)
        spin = qubo_spin(q) if with_spin else None
        decode = vm.decode
        keep = ("q_total", "q_bin", "q_int", "q_cont", "q_slack", "q_aux", "lam",
                "n_couplings", "rows_total", "rows_dropped", "rows_native_truth",
                "rows_native_clique", "rows_squared_eq", "rows_squared_le",
                "rows_infeasible", "coef_bits", "float64_exact", "exact")
        info.update({k: res.report[k] for k in keep if k in res.report})
        info.update({k: v for k, v in res.report.items() if k.startswith("pre_")})

    if n == 0:
        raise ValueError(f"{spec.key}: presolve fixes every variable (0 qubits)")

    # ------------------------------------------------------------ ground truth
    Emin, Emax = float(E.min()), float(E.max())
    tolE = 1e-9 * max(1.0, float(np.abs(E).max()))
    ground = np.flatnonzero(E <= Emin + tolE)
    f = sense * mip_obj                                 # min-sense objective of decode(z)
    n_feas = int(feasible.sum())
    if n_feas:
        tolf = 1e-9 * max(1.0, float(np.abs(f[feasible]).max()))
        fbest = float(f[feasible].min())
        mip_opt_mask = feasible & (f <= fbest + tolf)
        mip_opt = sense * fbest
        exact = bool(np.all(feasible[ground]) and np.all(f[ground] <= fbest + tolf))
        e_is_obj = bool(abs(Emin - fbest) <= tolf)
    else:
        mip_opt_mask = np.zeros(E.size, dtype=bool)
        mip_opt, exact, e_is_obj = float("nan"), False, False

    mu, sd = float(E.mean()), float(E.std())
    info.update(
        encoding=encoding, n_qubits=n, energy_min=Emin, energy_max=Emax,
        energy_mu=mu, energy_sigma=sd, n_ground_states=int(ground.size),
        n_feasible=n_feas, feasible_fraction=n_feas / float(E.size),
        mip_opt=float(mip_opt), obj_sense="min" if sense > 0 else "max",
        n_mip_optimal=int(mip_opt_mask.sum()), penalty_exact=exact,
        ground_energy_is_objective=e_is_obj,
        sigma_objective=float(f.std()),
        penalty_share=float(sd / f.std()) if f.std() > 0 else float("inf"),
        gamma_unit=_gamma_unit(E), energy_sha1=energy_sha1(E))

    if spin is not None:
        dc = spin.degree_counts()
        info.update(n_terms=int(sum(dc.values())), terms_by_degree={str(k): v for k, v in dc.items()},
                    max_degree=int(spin.degree()), z2_symmetric=bool(spin.is_z2_symmetric()),
                    separable=bool(spin.degree() <= 1),
                    closed_form_mu=spin.mu, closed_form_sigma=spin.sigma)
        if abs(spin.mu - mu) > 1e-7 * max(1.0, abs(mu)) or \
                abs(spin.sigma - sd) > 1e-7 * max(1.0, sd):
            raise ValueError(f"{spec.key}: closed-form Walsh mean/width "
                             f"({spin.mu:.12g}, {spin.sigma:.12g}) disagree with the "
                             f"enumeration ({mu:.12g}, {sd:.12g})")

    # a ground state, decoded and re-checked on the original model
    z0 = int(ground[0])
    x0 = decode(((z0 >> np.arange(n)) & 1).astype(float))
    info.update(ground_state_feasible=bool(model.is_feasible(x0)),
                ground_state_objective=float(model.objective(x0)),
                ground_state_solution={nm: float(v) for nm, v in zip(model.var_names, x0)
                                       if v != 0.0} if model.n_vars <= 64 else None)

    if bkv_table is not None:
        info.update(compare_to_bkv(bkv_for(bkv_table, spec.family, spec.instance),
                                   float(mip_opt), sense))
    info["map_seconds"] = time.perf_counter() - t0
    info["ground_states"] = [int(z) for z in ground[:4096]]
    return MappedInstance(spec=spec, encoding=encoding, n=n, energies=E, feasible=feasible,
                          mip_obj=mip_obj, obj_sense=sense, spin=spin,
                          mip_opt_mask=mip_opt_mask, decode=decode, info=info)
