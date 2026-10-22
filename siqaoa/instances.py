"""
instances.py -- random MaxCut instances with their brute-force ground truth.

Graph types
-----------
    "3-regular"           random 3-regular, w_ij = 1          (Zhou et al. 2020, u3R)
    "weighted-3-regular"  random 3-regular, w_ij ~ U[0, 1]    (Zhou et al. 2020, w3R)
    "erdos-renyi"         G(n, p_edge), w_ij ~ U[0, 1]        (Sakai et al. 2025; Nguyen 2026)

Every graph is redrawn until it is connected.  The ground truth is exact: all
2^n assignments are enumerated, so C_max, the minimum Ising cost E_min = -C_max
and every optimal bitstring are known.  p_opt therefore counts both members of
each complementary pair.

Bit order: bit q of the basis-state index is vertex q is Qiskit qubit q.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np

GRAPH_TYPES = {
    "3-regular": "random 3-regular, unweighted (Zhou et al. 2020)",
    "weighted-3-regular": "random 3-regular, w ~ U[0,1] (Zhou et al. 2020; Pecci et al. 2024)",
    "erdos-renyi": "Erdos-Renyi G(n, p_edge), w ~ U[0,1] (Sakai et al. 2025; Nguyen 2026)",
}

#: graph types whose weights are all 1
UNWEIGHTED = ("3-regular",)


def cut_values(n: int, edges) -> np.ndarray:
    """C(z) for all 2^n assignments; bit q of z is the side of vertex q."""
    idx = np.arange(1 << n, dtype=np.uint32)
    out = np.zeros(1 << n, dtype=np.float64)
    for i, j, w in edges:
        out += float(w) * (((idx >> np.uint32(i)) ^ (idx >> np.uint32(j))) & np.uint32(1))
    return out


@dataclass
class MaxCutInstance:
    """One weighted graph and its exact optimum."""

    name: str
    n: int
    edges: list
    graph_type: str
    c_max: float
    optimal_states: list
    weighted: bool = True
    seed: int | None = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.edges = [(int(i), int(j), float(w)) for i, j, w in self.edges]
        self.optimal_states = [int(z) for z in self.optimal_states]
        self._cuts = None

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: dict) -> "MaxCutInstance":
        keys = ("name", "n", "edges", "graph_type", "c_max", "optimal_states",
                "weighted", "seed", "meta")
        return cls(**{k: d[k] for k in keys if k in d})

    def to_dict(self) -> dict:
        return dict(name=self.name, n=self.n, edges=[list(e) for e in self.edges],
                    graph_type=self.graph_type, c_max=self.c_max,
                    optimal_states=self.optimal_states, weighted=self.weighted,
                    seed=self.seed, meta=self.meta)

    # ------------------------------------------------------------- derived
    @property
    def cuts(self) -> np.ndarray:
        if self._cuts is None:
            self._cuts = cut_values(self.n, self.edges)
        return self._cuts

    @property
    def n_edges(self) -> int:
        return len(self.edges)

    @property
    def e_min(self) -> float:
        """Minimum Ising cost, E(z) = -C(z).  The ground truth of the study."""
        return -float(self.c_max)

    @property
    def sigma_E(self) -> float:
        """Standard deviation of the cut value over all 2^n assignments."""
        return float(self.meta.get("sigma_E") or self.cuts.std())

    @property
    def w_mean(self) -> float:
        return float(self.meta.get("w_mean") or np.mean([w for _, _, w in self.edges]))

    def verify(self) -> None:
        """Re-derive the optimum from the cut table; raises on any mismatch."""
        c = self.cuts
        cmax = float(c.max())
        opt = np.flatnonzero(np.abs(c - cmax) <= 1e-9)
        if abs(cmax - self.c_max) > 1e-9 or set(opt.tolist()) != set(self.optimal_states):
            raise ValueError(f"{self.name}: stored optimum disagrees with brute force")


# ============================================================================
#  Generation
# ============================================================================
def _draw_graph(graph_type: str, n: int, rng: np.random.Generator, er_p: float,
                max_tries: int = 10_000):
    # imported here, not at module scope, so loading a saved study for plotting
    # needs only numpy
    import networkx as nx

    if graph_type not in GRAPH_TYPES:
        raise ValueError(f"unknown graph type {graph_type!r}; choose from {sorted(GRAPH_TYPES)}")
    if graph_type in ("3-regular", "weighted-3-regular") and n % 2:
        raise ValueError("a 3-regular graph needs an even number of nodes")
    for _ in range(max_tries):
        s = int(rng.integers(0, 2**31 - 1))
        if graph_type == "erdos-renyi":
            g = nx.gnp_random_graph(n, er_p, seed=s)
        else:
            g = nx.random_regular_graph(3, n, seed=s)
        if g.number_of_edges() > 0 and nx.is_connected(g):
            return g
    raise RuntimeError(f"could not draw a connected {graph_type} graph on {n} nodes")


def make_instance(graph_type: str, n: int, rng: np.random.Generator, name: str,
                  er_p: float = 0.5, seed: int | None = None) -> MaxCutInstance:
    """One instance, brute-forced and verified."""
    g = _draw_graph(graph_type, n, rng, er_p)
    weighted = graph_type not in UNWEIGHTED
    edges = []
    for i, j in sorted((min(u, v), max(u, v)) for u, v in g.edges()):
        w = float(rng.uniform(0.0, 1.0)) if weighted else 1.0
        edges.append((int(i), int(j), w))

    cuts = cut_values(n, edges)
    c_max = float(cuts.max())
    optimal = np.flatnonzero(np.abs(cuts - c_max) <= 1e-9).astype(int).tolist()
    degrees = np.zeros(n, dtype=int)
    for i, j, _ in edges:
        degrees[i] += 1
        degrees[j] += 1

    meta = dict(
        n_edges=len(edges),
        total_weight=float(sum(w for _, _, w in edges)),
        w_mean=float(np.mean([w for _, _, w in edges])),
        mean_cut=float(cuts.mean()),
        sigma_E=float(cuts.std()),
        random_guess_ar=float(cuts.mean() / c_max),
        e_min=-c_max,
        n_optimal=len(optimal),
        degree_min=int(degrees.min()),
        degree_max=int(degrees.max()),
        all_degrees_odd=bool(np.all(degrees % 2 == 1)),
        all_degrees_even=bool(np.all(degrees % 2 == 0)),
        er_p=float(er_p) if graph_type == "erdos-renyi" else None,
        brute_force_states=int(1 << n),
    )
    inst = MaxCutInstance(name=name, n=n, edges=edges, graph_type=graph_type, c_max=c_max,
                          optimal_states=optimal, weighted=weighted, seed=seed, meta=meta)
    inst.verify()
    return inst


def make_ensemble(graph_type: str, n: int, count: int, seed: int,
                  er_p: float = 0.5) -> list[MaxCutInstance]:
    """``count`` independent instances, seeded reproducibly from (seed, type, n)."""
    ss = np.random.SeedSequence([int(seed), sorted(GRAPH_TYPES).index(graph_type), int(n)])
    rng = np.random.default_rng(ss)
    tag = {"3-regular": "u3r", "weighted-3-regular": "w3r", "erdos-renyi": "wer"}[graph_type]
    return [make_instance(graph_type, n, rng, f"{tag}_n{n}_i{i:03d}", er_p, seed)
            for i in range(count)]


# ============================================================================
#  Dataset io
# ============================================================================
def save_dataset(path: str, instances: list[MaxCutInstance], extra: dict | None = None) -> None:
    payload = dict(
        generator=dict(module="siqaoa.instances",
                       created=time.strftime("%Y-%m-%d %H:%M:%S"),
                       bit_order="bit q of the basis index = vertex q = Qiskit qubit q",
                       ground_truth="exhaustive enumeration of all 2^n assignments",
                       **(extra or {})),
        instances=[x.to_dict() for x in instances],
    )
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)


def load_dataset(path: str) -> tuple[list[MaxCutInstance], dict]:
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    return [MaxCutInstance.from_dict(x) for x in d["instances"]], d.get("generator", {})
