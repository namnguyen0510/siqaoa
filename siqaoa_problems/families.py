"""
families.py -- the problem families this benchmark generates, and their instances.

Every family answers the same three questions, and nothing else:

    objective(x)   the quantity to MINIMISE, as a polynomial in the n qubits
    penalty(x)     a non-negative polynomial that is 0 exactly on the states the
                   penalty is meant to allow (empty for an unconstrained family)
    feasible(x)    whether x satisfies the problem's own constraints

``objective`` and ``penalty`` are kept apart on purpose.  The penalty track
minimises ``objective + lambda * penalty`` with lambda chosen and *verified* by
``penalty.py``; the constrained-mixer track minimises ``objective`` alone and
relies on the mixer never leaving ``feasible``.  Both need the same two
polynomials, so neither formulation is privileged and the two tracks solve
provably the same problem.

The families
------------
Constrained, on the natural n qubits:

    mis             max independent set, sum_i w_i x_i with no edge inside
    max-clique      max clique; MIS on the complement graph
    vertex-cover    min cover, the bit-flip of MIS
    portfolio       cardinality-constrained mean-variance, sum_i x_i = K
    qknapsack       quadratic knapsack, sum_i w_i x_i <= W, with binary slack

Unconstrained, where the penalty is empty and only the X mixer applies:

    max-2-sat       random 2-SAT, quadratic cost
    max-3-sat       random 3-SAT at the satisfiability threshold, cubic cost
    number-partition   min (sum_i a_i s_i)^2, dense all-to-all
    sk-glass        Sherrington-Kirkpatrick, J ~ N(0, 1/n) or +-1

Each family declares its ensembles.  The ensemble is what the study calibrates
per cell and what the figures facet on, so it is carried in every record as
``graph_type`` (``"mis/unit-disk"``, ``"sk-glass/bimodal"``, ...) and the
existing analysis package groups by it without changes.

Sizes are exact: the ground truth of every instance is found by enumerating all
2^n assignments, which is what the benchmark does anyway to compute p_opt.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .polynomial import PBPoly, bit_arrays

__all__ = ["FamilySpec", "FAMILIES", "InstanceData", "generate", "ensembles_of",
           "family_spec", "cell_key", "list_families"]

_CHUNK = 1 << 18


# ============================================================================
#  Declarations
# ============================================================================
@dataclass(frozen=True)
class FamilySpec:
    key: str
    label: str
    description: str
    ensembles: tuple
    constrained: bool
    #: mixers this family can be run with; the first is the default
    mixers: tuple
    #: "min" or "max", how the family's own literature states the objective
    sense: str
    citation: str = ""

    @property
    def default_mixer(self) -> str:
        return self.mixers[0]


@dataclass
class InstanceData:
    """One generated instance: the two polynomials plus its own ground truth."""

    family: str
    ensemble: str
    name: str
    n: int
    index: int
    objective: PBPoly              # minimised
    penalty: PBPoly                # >= 0, zero on the allowed set
    feasible: np.ndarray           # bool over 2^n, the problem's own constraint
    seed: int
    meta: dict = field(default_factory=dict)
    #: the constrained mixer this instance supports, and what it needs to build
    mixer_data: dict = field(default_factory=dict)
    #: (offset, sign) mapping the minimised objective to the value the family's
    #: own literature reports: reported = offset + sign * objective.  Max-SAT
    #: minimises unsatisfied clauses and reports satisfied ones, MIS minimises
    #: the negated weight and reports the weight, and so on.
    report_map: tuple = (0.0, 1.0)

    # ------------------------------------------------------------- derived
    def objective_values(self) -> np.ndarray:
        return _evaluate(self.objective, self.n)

    def penalty_values(self) -> np.ndarray:
        return _evaluate(self.penalty, self.n) if len(self.penalty) else np.zeros(1 << self.n)

    @property
    def n_feasible(self) -> int:
        return int(self.feasible.sum())

    def optimum(self) -> tuple:
        """``(value, states)``: the minimum of the objective over the feasible set."""
        obj = self.objective_values()
        masked = np.where(self.feasible, obj, np.inf)
        best = float(masked.min())
        if not np.isfinite(best):
            raise ValueError(f"{self.name}: no feasible assignment exists")
        tol = 1e-9 * max(1.0, abs(best))
        return best, np.flatnonzero(masked <= best + tol).astype(int)

    def reported(self, objective_value):
        off, sign = self.report_map
        return off + sign * np.asarray(objective_value, float)

    def report(self) -> dict:
        best, states = self.optimum()
        return dict(family=self.family, ensemble=self.ensemble, n=self.n,
                    n_feasible=self.n_feasible,
                    feasible_fraction=self.n_feasible / float(1 << self.n),
                    optimum=best, reported_optimum=float(self.reported(best)),
                    report_map=[float(v) for v in self.report_map],
                    n_optimal=int(states.size),
                    objective_terms=len(self.objective),
                    objective_degree=self.objective.degree(),
                    penalty_terms=len(self.penalty),
                    penalty_degree=self.penalty.degree() if len(self.penalty) else 0,
                    **self.meta)


def _evaluate(poly: PBPoly, n: int) -> np.ndarray:
    """A polynomial at all 2^n assignments, in fixed term order.

    The accumulation order is the sorted term order and never BLAS, so a worker
    that rebuilds an instance gets bit-identical values to the parent and the
    run's energy checksum means something.
    """
    N = 1 << n
    out = np.zeros(N)
    if not len(poly):
        return out + poly.const
    for s in range(0, N, _CHUNK):
        e = min(N, s + _CHUNK)
        out[s:e] = poly.evaluate(bit_arrays(n, s, e))
    return out


FAMILIES = {}


def _register(spec: FamilySpec):
    FAMILIES[spec.key] = spec
    return spec


_register(FamilySpec(
    "mis", "Max independent set",
    "maximise sum_i w_i x_i with no edge having both endpoints selected",
    ensembles=("erdos-renyi", "3-regular", "unit-disk"), constrained=True,
    mixers=("X", "independence"), sense="max",
    citation="Hadfield et al. 2019; Ebadi et al. 2022 (unit disk)"))

_register(FamilySpec(
    "max-clique", "Max clique",
    "maximise |S| with S a clique; the independent set problem on the complement",
    ensembles=("erdos-renyi", "planted"), constrained=True,
    mixers=("X", "independence"), sense="max",
    citation="Lucas 2014, Sec. 2.3"))

_register(FamilySpec(
    "vertex-cover", "Min vertex cover",
    "minimise |S| with every edge having an endpoint in S; the complement of MIS",
    ensembles=("erdos-renyi", "3-regular", "unit-disk"), constrained=True,
    mixers=("X", "independence"), sense="min",
    citation="Lucas 2014, Sec. 4.3"))

_register(FamilySpec(
    "portfolio", "Cardinality-constrained portfolio",
    "maximise mu'x - q x'Sigma x subject to sum_i x_i = K",
    ensembles=("factor", "diagonal"), constrained=True,
    mixers=("X", "xy-ring"), sense="max",
    citation="Hodson et al. 2019; Wang et al. 2020 (XY mixers)"))

_register(FamilySpec(
    "qknapsack", "Quadratic knapsack",
    "maximise sum_{i<=j} p_ij x_i x_j subject to sum_i w_i x_i <= W, binary slack",
    ensembles=("random",), constrained=True,
    mixers=("X",), sense="max",
    citation="Lucas 2014, Sec. 5.2"))

_register(FamilySpec(
    "max-2-sat", "Max 2-SAT",
    "maximise the number of satisfied 2-clauses; quadratic in the spins",
    ensembles=("random",), constrained=False,
    mixers=("X",), sense="max",
    citation="Cheeseman et al. 1991"))

_register(FamilySpec(
    "max-3-sat", "Max 3-SAT",
    "maximise the number of satisfied 3-clauses; cubic in the spins",
    ensembles=("random",), constrained=False,
    mixers=("X",), sense="max",
    citation="Selman et al. 1996 (m/n = 4.26 threshold)"))

_register(FamilySpec(
    "number-partition", "Number partitioning",
    "minimise (sum_i a_i s_i)^2; dense all-to-all couplings",
    ensembles=("uniform",), constrained=False,
    mixers=("X",), sense="min",
    citation="Mertens 1998 (kappa = b/n phase transition)"))

_register(FamilySpec(
    "sk-glass", "Sherrington-Kirkpatrick",
    "minimise sum_{i<j} J_ij s_i s_j with J gaussian or bimodal",
    ensembles=("gaussian", "bimodal"), constrained=False,
    mixers=("X",), sense="min",
    citation="Farhi et al. 2022 (QAOA on SK)"))


def family_spec(key: str) -> FamilySpec:
    if key not in FAMILIES:
        raise ValueError(f"unknown family {key!r}; choose from {sorted(FAMILIES)}")
    return FAMILIES[key]


def ensembles_of(key: str) -> tuple:
    return family_spec(key).ensembles


def cell_key(family: str, ensemble: str) -> str:
    """The string carried in records as ``graph_type``: one calibration class."""
    return f"{family}/{ensemble}"


def list_families() -> str:
    w = max(len(k) for k in FAMILIES)
    out = []
    for k, s in FAMILIES.items():
        out.append(f"  {k:<{w}}  {s.label}")
        out.append(f"  {'':<{w}}  {s.description}")
        out.append(f"  {'':<{w}}  ensembles: {', '.join(s.ensembles)}; "
                   f"mixers: {', '.join(s.mixers)}")
        if s.citation:
            out.append(f"  {'':<{w}}  {s.citation}")
        out.append("")
    return "\n".join(out)


# ============================================================================
#  Graph drawing
# ============================================================================
def _gnp(n: int, q: float, rng) -> list:
    """G(n, q): every pair an independent coin flip."""
    iu = np.triu_indices(n, 1)
    keep = rng.random(iu[0].size) < q
    return [(int(a), int(b)) for a, b, k in zip(iu[0], iu[1], keep) if k]


def _random_regular(d: int, n: int, rng, tries: int = 500) -> list:
    """A random d-regular graph by the pairing model, rejecting bad pairings.

    Every vertex gets d half-edges, the whole pile is shuffled and paired.  A
    pairing that produces a self-loop or a repeated edge is thrown away and the
    shuffle repeated, which is the standard construction and is uniform over
    simple d-regular graphs conditioned on acceptance.
    """
    if (n * d) % 2:
        raise ValueError(f"a {d}-regular graph needs n*d even, got n={n}")
    stubs = np.repeat(np.arange(n), d)
    for _ in range(tries):
        perm = rng.permutation(stubs)
        edges, ok = set(), True
        for a, b in perm.reshape(-1, 2):
            a, b = int(a), int(b)
            if a == b:
                ok = False
                break
            e = (min(a, b), max(a, b))
            if e in edges:
                ok = False
                break
            edges.add(e)
        if ok:
            return sorted(edges)
    raise RuntimeError(f"could not pair a {d}-regular graph on {n} nodes in {tries} tries")


def _unit_disk(n: int, density: float, rng) -> list:
    """Points in the unit square, an edge inside the blockade radius.

    The radius is set from the target density through the expected number of
    neighbours inside a disk of area pi r^2, which is the neutral-atom geometry
    the hardware MIS literature uses.
    """
    pts = rng.random((n, 2))
    r = math.sqrt(max(density, 0.0) / math.pi)
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    iu = np.triu_indices(n, 1)
    return [(int(a), int(b)) for a, b in zip(*iu) if d[a, b] <= r]


def _is_connected(n: int, edges) -> bool:
    """Union-find; a disconnected instance is really two smaller ones."""
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    return len({find(v) for v in range(n)}) == 1


def _draw_graph(ensemble: str, n: int, rng: np.random.Generator, density: float,
                max_tries: int = 5000):
    """``(edges, meta)`` for a connected graph on n vertices.

    Connectivity is required for the same reason the MaxCut study requires it:
    a disconnected instance is really two smaller instances, its optimum
    factorises, and that makes it easier in a way that has nothing to do with
    the schedule under test.

    The draws are numpy's own rather than networkx's, so an instance depends on
    the seed and on nothing else -- a graph library changing a generator's
    internals between releases would otherwise silently change every instance
    in the benchmark.
    """
    for _ in range(max_tries):
        if ensemble in ("erdos-renyi", "planted"):
            edges = _gnp(n, density, rng)
        elif ensemble == "3-regular":
            if n % 2:
                raise ValueError(f"a 3-regular graph needs an even n, got {n}")
            edges = _random_regular(3, n, rng)
        elif ensemble == "unit-disk":
            edges = _unit_disk(n, density, rng)
        else:
            raise ValueError(f"unknown graph ensemble {ensemble!r}")
        if edges and _is_connected(n, edges):
            deg = np.zeros(n, dtype=int)
            for a, b in edges:
                deg[a] += 1
                deg[b] += 1
            return edges, dict(n_edges=len(edges), mean_degree=float(deg.mean()),
                               max_degree=int(deg.max()),
                               edge_density=2.0 * len(edges) / (n * (n - 1)))
    raise RuntimeError(f"could not draw a connected {ensemble} graph on {n} nodes "
                       f"at density {density} in {max_tries} tries")


def _adjacency(n: int, edges) -> list:
    adj = [set() for _ in range(n)]
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)
    return [sorted(a) for a in adj]


def _independent_mask(n: int, edges) -> np.ndarray:
    """True where no edge has both endpoints set."""
    idx = np.arange(1 << n, dtype=np.uint64)
    ok = np.ones(1 << n, dtype=bool)
    for i, j in edges:
        ok &= ~(((idx >> np.uint64(i)) & np.uint64(1)).astype(bool)
                & ((idx >> np.uint64(j)) & np.uint64(1)).astype(bool))
    return ok


def _popcount(n: int) -> np.ndarray:
    idx = np.arange(1 << n, dtype=np.uint32)
    c = np.zeros(1 << n, dtype=np.int16)
    for q in range(n):
        c += ((idx >> np.uint32(q)) & np.uint32(1)).astype(np.int16)
    return c


# ============================================================================
#  Generators
# ============================================================================
def _gen_mis(ensemble, n, rng, opt) -> InstanceData:
    edges, gmeta = _draw_graph(ensemble, n, rng, opt["graph_density"])
    w = (np.ones(n) if opt["unweighted"]
         else rng.uniform(0.5, 1.5, size=n))
    obj = PBPoly.constant(0.0)
    for i in range(n):
        obj.add_term((i,), -float(w[i]))                # minimise -sum w_i x_i
    pen = PBPoly.constant(0.0)
    for i, j in edges:
        pen.add_term((i, j), 1.0)                       # one per violated edge
    return InstanceData(
        family="mis", ensemble=ensemble, name="", n=n, index=0, objective=obj, penalty=pen,
        feasible=_independent_mask(n, edges), seed=0, report_map=(0.0, -1.0),
        meta=dict(weights=[float(v) for v in w], edges=[list(e) for e in edges], **gmeta),
        mixer_data=dict(kind="independence", adjacency=_adjacency(n, edges),
                        control=0, start="zeros"))


def _gen_max_clique(ensemble, n, rng, opt) -> InstanceData:
    density = opt["clique_density"] if ensemble == "erdos-renyi" else opt["graph_density"]
    if ensemble == "planted":
        # a G(n, 1/2) graph with a clique of size k written into it: the classic
        # hard-for-local-search instance, and the optimum is known by construction
        # unless the random part happens to contain a larger one, which the
        # enumeration below detects.
        edges, gmeta = _draw_graph("erdos-renyi", n, rng, 0.5)
        k = max(3, int(round(opt["planted_frac"] * n)))
        clique = sorted(rng.choice(n, size=k, replace=False).tolist())
        es = set(edges)
        for a in range(k):
            for b in range(a + 1, k):
                es.add(tuple(sorted((clique[a], clique[b]))))
        edges = sorted(es)
        gmeta.update(n_edges=len(edges), planted_clique=clique, planted_size=k,
                     edge_density=2.0 * len(edges) / (n * (n - 1)))
    else:
        edges, gmeta = _draw_graph(ensemble, n, rng, density)
    # a clique in G is an independent set in the complement
    full = {(i, j) for i in range(n) for j in range(i + 1, n)}
    comp = sorted(full - set(edges))
    obj = PBPoly.constant(0.0)
    for i in range(n):
        obj.add_term((i,), -1.0)
    pen = PBPoly.constant(0.0)
    for i, j in comp:
        pen.add_term((i, j), 1.0)
    return InstanceData(
        family="max-clique", ensemble=ensemble, name="", n=n, index=0, objective=obj, penalty=pen,
        feasible=_independent_mask(n, comp), seed=0, report_map=(0.0, -1.0),
        meta=dict(edges=[list(e) for e in edges], n_complement_edges=len(comp), **gmeta),
        mixer_data=dict(kind="independence", adjacency=_adjacency(n, comp),
                        control=0, start="zeros"))


def _gen_vertex_cover(ensemble, n, rng, opt) -> InstanceData:
    edges, gmeta = _draw_graph(ensemble, n, rng, opt["graph_density"])
    w = (np.ones(n) if opt["unweighted"] else rng.uniform(0.5, 1.5, size=n))
    obj = PBPoly.constant(0.0)
    for i in range(n):
        obj.add_term((i,), float(w[i]))                 # minimise sum w_i x_i
    pen = PBPoly.constant(0.0)
    for i, j in edges:                                  # (1 - x_i)(1 - x_j)
        pen = pen + (PBPoly.constant(1.0) - PBPoly.var(i)) * (PBPoly.constant(1.0)
                                                              - PBPoly.var(j))
    # feasible: every edge covered <=> the unselected set is independent
    comp_mask = _independent_mask(n, edges)
    feasible = comp_mask[np.arange(1 << n) ^ ((1 << n) - 1)]
    return InstanceData(
        family="vertex-cover", ensemble=ensemble, name="", n=n, index=0, objective=obj,
        penalty=pen, feasible=feasible, seed=0, report_map=(0.0, 1.0),
        meta=dict(weights=[float(v) for v in w], edges=[list(e) for e in edges], **gmeta),
        mixer_data=dict(kind="independence", adjacency=_adjacency(n, edges),
                        control=1, start="ones"))


def _gen_portfolio(ensemble, n, rng, opt) -> InstanceData:
    K = opt["cardinality"] or max(2, n // 2)
    if not 0 < K < n:
        raise ValueError(f"portfolio cardinality K={K} must lie strictly inside (0, {n})")
    mu = rng.normal(0.08, 0.05, size=n)
    if ensemble == "diagonal":
        sigma = np.diag(rng.uniform(0.02, 0.15, size=n))
    else:                                               # a random factor model
        k = max(1, n // 4)
        B = rng.normal(0.0, 0.35, size=(n, k))
        sigma = B @ B.T + np.diag(rng.uniform(0.01, 0.06, size=n))
    q = float(opt["risk_aversion"])
    obj = PBPoly.constant(0.0)
    for i in range(n):
        obj.add_term((i,), -float(mu[i]) + q * float(sigma[i, i]))   # x_i^2 = x_i
        for j in range(i + 1, n):
            obj.add_term((i, j), 2.0 * q * float(sigma[i, j]))
    card = PBPoly.constant(-float(K))
    for i in range(n):
        card.add_term((i,), 1.0)
    pen = card * card                                   # (sum x - K)^2
    feasible = _popcount(n) == K
    return InstanceData(
        family="portfolio", ensemble=ensemble, name="", n=n, index=0, objective=obj, penalty=pen,
        feasible=feasible, seed=0, report_map=(0.0, -1.0),
        meta=dict(cardinality=K, risk_aversion=q, mu=[float(v) for v in mu],
                  sigma_trace=float(np.trace(sigma)),
                  sigma_offdiag_rms=float(np.sqrt(np.mean(
                      (sigma - np.diag(np.diag(sigma))) ** 2)))),
        mixer_data=dict(kind="xy-ring", cardinality=K, start="dicke"))


def _gen_qknapsack(ensemble, n, rng, opt) -> InstanceData:
    """Quadratic knapsack with exact binary slack, so the penalty is provable.

    ``n`` is the qubit budget, not the item count: the slack register needed to
    turn ``sum w_i x_i <= W`` into an equality is charged to the same budget, so
    a 16-qubit knapsack is a smaller combinatorial problem than a 16-qubit MIS
    and the report says so.
    """
    w_max = int(opt["knapsack_weight_max"])
    # choose the item count so that items + slack bits == n
    n_items = None
    for m in range(n - 1, 1, -1):
        w_try = rng.integers(1, w_max + 1, size=m)
        cap = int(round(opt["knapsack_ratio"] * w_try.sum()))
        cap = max(int(w_try.min()), min(cap, int(w_try.sum()) - 1))
        bits = int(cap).bit_length()
        if m + bits == n:
            n_items, weights, W, n_slack = m, w_try, cap, bits
            break
    if n_items is None:                                 # fall back: fix the slack width
        n_slack = max(1, int(round(0.3 * n)))
        n_items = n - n_slack
        weights = rng.integers(1, w_max + 1, size=n_items)
        W = min(int(weights.sum()) - 1, (1 << n_slack) - 1)
        W = max(int(weights.min()), W)
    P = rng.integers(1, 21, size=(n_items, n_items)).astype(float)
    P = np.triu(P + P.T) / 2.0
    obj = PBPoly.constant(0.0)
    for i in range(n_items):
        obj.add_term((i,), -float(P[i, i]))
        for j in range(i + 1, n_items):
            obj.add_term((i, j), -float(P[i, j]))
    # sum w x + sum 2^k s_k - W == 0
    g = PBPoly.constant(-float(W))
    for i in range(n_items):
        g.add_term((i,), float(weights[i]))
    for k in range(n_slack):
        g.add_term((n_items + k,), float(1 << k))
    pen = g * g
    idx = np.arange(1 << n, dtype=np.uint64)
    load = np.zeros(1 << n)
    for i in range(n_items):
        load += float(weights[i]) * ((idx >> np.uint64(i)) & np.uint64(1))
    return InstanceData(
        family="qknapsack", ensemble=ensemble, name="", n=n, index=0, objective=obj, penalty=pen,
        feasible=load <= W + 1e-9, seed=0, report_map=(0.0, -1.0),
        meta=dict(n_items=n_items, n_slack=n_slack, capacity=int(W),
                  weights=[int(v) for v in weights],
                  total_weight=int(weights.sum()),
                  profit_mean=float(P[np.triu_indices(n_items)].mean())),
        mixer_data={})


def _clause_poly(n: int, clauses) -> PBPoly:
    """Minimised cost: the number of UNsatisfied clauses.

    A clause is a tuple of ``(variable, polarity)``; polarity 1 means the
    literal is ``x_v`` and 0 means ``not x_v``.  A clause is unsatisfied exactly
    when every literal is false, which is the product of the per-literal
    indicator, so the cost is a polynomial of the clause's own arity.
    """
    out = PBPoly.constant(0.0)
    for cl in clauses:
        term = PBPoly.constant(1.0)
        for v, pol in cl:
            lit = PBPoly.var(v) if pol else (PBPoly.constant(1.0) - PBPoly.var(v))
            term = term * (PBPoly.constant(1.0) - lit)
        out = out + term
    return out


def _random_clauses(n: int, m: int, k: int, rng) -> list:
    seen, clauses = set(), []
    guard = 0
    while len(clauses) < m and guard < 200 * m:
        guard += 1
        vs = rng.choice(n, size=k, replace=False)
        pols = rng.integers(0, 2, size=k)
        cl = tuple(sorted((int(v), int(p)) for v, p in zip(vs, pols)))
        if cl in seen:
            continue
        seen.add(cl)
        clauses.append(cl)
    return clauses


def _gen_sat(k: int):
    def gen(ensemble, n, rng, opt) -> InstanceData:
        ratio = opt["clause_ratio_2"] if k == 2 else opt["clause_ratio_3"]
        m = max(k, int(round(ratio * n)))
        clauses = _random_clauses(n, m, k, rng)
        obj = _clause_poly(n, clauses)
        vals = _evaluate(obj, n)
        return InstanceData(
            family=f"max-{k}-sat", ensemble=ensemble, name="", n=n, index=0, objective=obj,
            penalty=PBPoly.constant(0.0), feasible=np.ones(1 << n, dtype=bool), seed=0,
            report_map=(float(len(clauses)), -1.0),
            meta=dict(n_clauses=len(clauses), clause_ratio=len(clauses) / n,
                      arity=k, min_unsat=int(vals.min()),
                      satisfiable=bool(vals.min() <= 1e-9),
                      clauses=[[list(t) for t in cl] for cl in clauses]),
            mixer_data={})
    return gen


def _gen_number_partition(ensemble, n, rng, opt) -> InstanceData:
    """min (sum a_i s_i)^2 with s = 1 - 2x; kappa = bits/n sets the hardness."""
    kappa = float(opt["npp_kappa"])
    bits = max(1, int(round(kappa * n)))
    a = rng.integers(1, (1 << bits) + 1, size=n).astype(float)
    s = PBPoly.constant(0.0)
    for i in range(n):
        s.add_term((i,), -2.0 * float(a[i]))            # s_i = 1 - 2 x_i
    s = s + PBPoly.constant(float(a.sum()))
    obj = s * s
    return InstanceData(
        family="number-partition", ensemble=ensemble, name="", n=n, index=0, objective=obj,
        penalty=PBPoly.constant(0.0), feasible=np.ones(1 << n, dtype=bool), seed=0,
        meta=dict(kappa=kappa, bits=bits, a=[int(v) for v in a],
                  total=int(a.sum()), perfect_possible=bool(a.sum() % 2 == 0)),
        mixer_data={})


def _gen_sk(ensemble, n, rng, opt) -> InstanceData:
    if ensemble == "bimodal":
        J = rng.choice([-1.0, 1.0], size=(n, n))
    else:
        J = rng.normal(0.0, 1.0 / math.sqrt(n), size=(n, n))
    J = np.triu(J, 1)
    obj = PBPoly.constant(0.0)
    # s_i s_j = (1 - 2x_i)(1 - 2x_j) = 1 - 2x_i - 2x_j + 4 x_i x_j
    const = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            c = float(J[i, j])
            if c == 0.0:
                continue
            const += c
            obj.add_term((i,), -2.0 * c)
            obj.add_term((j,), -2.0 * c)
            obj.add_term((i, j), 4.0 * c)
    obj = obj + PBPoly.constant(const)
    return InstanceData(
        family="sk-glass", ensemble=ensemble, name="", n=n, index=0, objective=obj,
        penalty=PBPoly.constant(0.0), feasible=np.ones(1 << n, dtype=bool), seed=0,
        meta=dict(coupling=ensemble, n_couplings=int((n * (n - 1)) // 2),
                  J_rms=float(np.sqrt(np.mean(J[np.triu_indices(n, 1)] ** 2)))),
        mixer_data={})


_GENERATORS = {
    "mis": _gen_mis,
    "max-clique": _gen_max_clique,
    "vertex-cover": _gen_vertex_cover,
    "portfolio": _gen_portfolio,
    "qknapsack": _gen_qknapsack,
    "max-2-sat": _gen_sat(2),
    "max-3-sat": _gen_sat(3),
    "number-partition": _gen_number_partition,
    "sk-glass": _gen_sk,
}

#: every knob a generator may read, with the default the study uses
OPTIONS = dict(
    graph_density=0.35,        # E[edge density] for MIS / vertex cover ensembles
    clique_density=0.60,       # denser, so a clique is worth looking for
    planted_frac=0.35,         # planted clique size, as a fraction of n
    unweighted=False,          # MIS / vertex-cover vertex weights
    cardinality=0,             # portfolio K; 0 means n // 2
    risk_aversion=1.0,
    knapsack_ratio=0.5,        # capacity as a fraction of the total weight
    knapsack_weight_max=8,
    clause_ratio_2=3.0,        # m/n for 2-SAT
    clause_ratio_3=4.26,       # m/n for 3-SAT, the satisfiability threshold
    npp_kappa=0.8,             # bits/n; the transition is at 1
)


def generate(family: str, ensemble: str, n: int, index: int, seed: int,
             options: dict | None = None) -> InstanceData:
    """One reproducible instance.  The seed depends on every coordinate."""
    spec = family_spec(family)
    if ensemble not in spec.ensembles:
        raise ValueError(f"{family} has no ensemble {ensemble!r}; "
                         f"choose from {list(spec.ensembles)}")
    opt = dict(OPTIONS)
    opt.update(options or {})
    ss = np.random.SeedSequence([int(seed), abs(hash(family)) % (1 << 31),
                                 abs(hash(ensemble)) % (1 << 31), int(n), int(index)])
    rng = np.random.default_rng(ss)
    inst = _GENERATORS[family](ensemble, n, rng, opt)
    inst.name = f"{family}_{ensemble}_n{n}_i{index:03d}"
    inst.index = int(index)
    inst.seed = int(ss.generate_state(1)[0])
    inst.meta.setdefault("options", {k: opt[k] for k in sorted(opt)})
    if not inst.feasible.any():
        raise ValueError(f"{inst.name}: generated with no feasible assignment")
    return inst
