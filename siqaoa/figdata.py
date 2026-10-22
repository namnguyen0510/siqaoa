"""
figdata.py -- one object that turns a results folder into everything the
figures need.

A run directory written by ``run_study.py`` holds, among other things:

    study.json        the configuration and the design
    records.jsonl     one row per (task, method, depth), angles included
    base_sets.jsonl   the Sampling track's drawn base sets and endpoints
    calibration.json  each cell's measured endpoint scales
    instances/*.json  every instance with its brute-force optimum

:class:`Results` loads those lazily, so a figure that only needs the summary
never pays for the 15 MB of angles, and a figure that needs an engine only
builds one when it is asked for.

Only numpy, pandas and matplotlib are required.  networkx is optional and used
by a single figure; qiskit is never needed, because the exact numpy backend of
``engine.py`` reproduces Aer to 1e-10 and is what the landscape figures use.
"""
from __future__ import annotations

import json
import math
import os
from functools import cached_property

import numpy as np

__all__ = ["Results", "bootstrap_ci"]

_INF = {"inf": math.inf, "-inf": -math.inf, "Infinity": math.inf, "-Infinity": -math.inf}
TAG = {"3-regular": "u3r", "weighted-3-regular": "w3r", "erdos-renyi": "wer"}


def _unpack(v):
    return _INF[v] if isinstance(v, str) and v in _INF else v


def _read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def bootstrap_ci(values, n_boot: int = 4000, alpha: float = 0.05,
                 stat=np.mean, seed: int = 0):
    """Percentile bootstrap CI of ``stat``.  Returns ``(point, lo, hi)``."""
    v = np.asarray([x for x in np.ravel(values) if np.isfinite(x)], float)
    if v.size == 0:
        return math.nan, math.nan, math.nan
    if v.size == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, v.size, (n_boot, v.size))
    boot = stat(v[draws], axis=1)
    return (float(stat(v)), float(np.percentile(boot, 100 * alpha / 2)),
            float(np.percentile(boot, 100 * (1 - alpha / 2))))


class Results:
    """A loaded study directory."""

    def __init__(self, path: str):
        self.path = os.path.abspath(path)
        if not os.path.isdir(self.path):
            raise SystemExit(f"{path} is not a directory")
        if not os.path.exists(os.path.join(self.path, "records.jsonl")):
            raise SystemExit(f"{path} has no records.jsonl -- is it a run directory?")

    # ------------------------------------------------------------- inputs
    @cached_property
    def study(self) -> dict:
        p = os.path.join(self.path, "study.json")
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {}

    @cached_property
    def config(self) -> dict:
        return self.study.get("config", {})

    @cached_property
    def records(self) -> list:
        return [{k: _unpack(v) for k, v in r.items()}
                for r in _read_jsonl(os.path.join(self.path, "records.jsonl"))]

    @cached_property
    def base_sets(self) -> list:
        return _read_jsonl(os.path.join(self.path, "base_sets.jsonl"))

    @cached_property
    def calibration(self) -> list:
        p = os.path.join(self.path, "calibration.json")
        if not os.path.exists(p):
            return []
        return json.load(open(p, encoding="utf-8")).get("cells", [])

    @cached_property
    def instances(self) -> dict:
        """``{(graph_type, n): [instance dicts]}`` from ``instances/*.json``."""
        out = {}
        d = os.path.join(self.path, "instances")
        if not os.path.isdir(d):
            return out
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".json"):
                continue
            payload = json.load(open(os.path.join(d, fn), encoding="utf-8"))
            insts = payload.get("instances", [])
            if insts:
                out[(insts[0]["graph_type"], insts[0]["n"])] = insts
        return out

    # -------------------------------------------------------------- frames
    @cached_property
    def df(self):
        """Tidy per-(task, method, depth) frame, bulky columns dropped."""
        import pandas as pd

        keep = ("protocol", "method", "family", "graph_type", "n", "p", "instance",
                "instance_name", "ar", "energy", "cost", "p_opt", "T_p", "tts99",
                "tts_layers", "tts_calls", "repetitions_99", "n_evals", "cum_evals",
                "sample_evals", "calibration_evals_amortised", "seconds", "c_max",
                "e_min", "sigma_E", "ar_mean", "ar_std", "ar_median", "ar_min",
                "n_samples", "best_sample", "weighted")
        rows = [{k: r.get(k) for k in keep} for r in self.records if r.get("status") == "ok"]
        df = pd.DataFrame(rows)
        if df.empty:
            raise SystemExit("no successful records to plot")
        df["cell"] = [f"({int(n)},{int(p)})" for n, p in zip(df.n, df.p)]
        df["gap"] = 1.0 - df["ar"]
        df["ensemble"] = [f"{TAG.get(g, g)}_n{int(n)}" for g, n in zip(df.graph_type, df.n)]
        return df

    @cached_property
    def summary(self):
        """Median over the instances of each (graph type, cell, method, protocol)."""
        import pandas as pd

        g = self.df.groupby(["graph_type", "n", "p", "cell", "method", "protocol",
                             "family"], dropna=False)
        out = g.agg(n_instances=("ar", "size"), ar_median=("ar", "median"),
                    ar_mean=("ar", "mean"), ar_min=("ar", "min"), ar_max=("ar", "max"),
                    p_opt_median=("p_opt", "median"),
                    tts99_median=("tts99", "median"),
                    tts_calls_median=("tts_calls", "median"),
                    evals_median=("n_evals", "median")).reset_index()
        return out.sort_values(["graph_type", "n", "p", "ar_median"],
                               ascending=[True, True, True, False])

    # -------------------------------------------------------------- views
    @property
    def methods(self) -> list:
        order = self.df.groupby("method").ar.median().sort_values(ascending=False)
        return list(order.index)

    @property
    def sampling_methods(self) -> list:
        d = self.df[self.df.protocol == "Sampling"]
        return list(d.groupby("method").ar.median().sort_values(ascending=False).index)

    @property
    def graph_types(self) -> list:
        return sorted(self.df.graph_type.unique())

    @property
    def depths(self) -> list:
        return sorted(int(x) for x in self.df.p.unique())

    @property
    def sizes(self) -> list:
        return sorted(int(x) for x in self.df.n.unique())

    @property
    def cells(self) -> list:
        c = self.df[["graph_type", "n", "p"]].drop_duplicates()
        return [(r.graph_type, int(r.n), int(r.p))
                for r in c.sort_values(["graph_type", "n", "p"]).itertuples()]

    def angles(self, method: str, graph_type: str = None, n: int = None,
               p: int = None, instance: int = None) -> list:
        """The saved (gamma, beta) schedules matching a filter."""
        out = []
        for r in self.records:
            if r.get("status") != "ok" or r.get("method") != method:
                continue
            if graph_type is not None and r.get("graph_type") != graph_type:
                continue
            if n is not None and int(r.get("n", -1)) != int(n):
                continue
            if p is not None and int(r.get("p", -1)) != int(p):
                continue
            if instance is not None and int(r.get("instance", -1)) != int(instance):
                continue
            g, b = r.get("gamma"), r.get("beta")
            if g and b:
                out.append((np.asarray(g, float), np.asarray(b, float), r))
        return out

    def traces(self, graph_type: str = None, n: int = None, p: int = None) -> list:
        """The Optimised track's saved optimisation trajectories."""
        out = []
        for r in self.records:
            if r.get("protocol") != "Optimised" or not r.get("trace"):
                continue
            if graph_type is not None and r.get("graph_type") != graph_type:
                continue
            if n is not None and int(r.get("n", -1)) != int(n):
                continue
            if p is not None and int(r.get("p", -1)) != int(p):
                continue
            out.append(r)
        return out

    def ar_samples(self, method: str = None, graph_type: str = None,
                   n: int = None, p: int = None) -> list:
        """Per-draw approximation ratios from the Sampling track."""
        out = []
        for r in self.records:
            if r.get("protocol") != "Sampling" or not r.get("ar_samples"):
                continue
            if method is not None and r.get("method") != method:
                continue
            if graph_type is not None and r.get("graph_type") != graph_type:
                continue
            if n is not None and int(r.get("n", -1)) != int(n):
                continue
            if p is not None and int(r.get("p", -1)) != int(p):
                continue
            out.append(r)
        return out

    def draws(self, graph_type: str, n: int, p: int) -> list:
        """The drawn endpoint scales of one cell: ``[{kappa_gamma, kappa_beta, draw}]``."""
        out = []
        for rec in self.base_sets:
            if rec.get("graph_type") != graph_type or int(rec.get("n", -1)) != int(n):
                continue
            per_depth = rec.get("base_sets", {})
            entries = per_depth.get(str(int(p))) or per_depth.get(int(p))
            if not entries:
                continue
            for e in entries:
                a = e.get("anchors", {})
                out.append(dict(instance=rec.get("instance"), draw=e.get("draw"),
                                kappa_gamma=a.get("kappa_gamma"),
                                kappa_beta=a.get("kappa_beta"),
                                gamma_end=a.get("gamma_end"),
                                beta_end=a.get("beta_end"), sets=e.get("sets", {})))
        return out

    def instance_obj(self, graph_type: str, n: int, instance: int = 0):
        """The saved instance as a :class:`MaxCutInstance` (no networkx needed)."""
        from .instances import MaxCutInstance

        lst = self.instances.get((graph_type, int(n)))
        if not lst or int(instance) >= len(lst):
            return None
        return MaxCutInstance.from_dict(lst[int(instance)])

    def engine(self, graph_type: str, n: int, instance: int = 0):
        """A numpy-backend engine for one saved instance (no qiskit needed)."""
        from .engine import QAOAEngine
        from .instances import MaxCutInstance

        lst = self.instances.get((graph_type, int(n)))
        if not lst:
            raise KeyError(f"no saved instances for {graph_type} n={n}; "
                           f"is instances/ present in {self.path}?")
        inst = MaxCutInstance.from_dict(lst[int(instance)])
        return QAOAEngine(inst, backend="numpy"), inst

    def anchors_of(self, graph_type: str, n: int, p: int):
        """The calibrated endpoint scales of a cell, or None."""
        for c in self.calibration:
            if (c["graph_type"] == graph_type and int(c["n"]) == int(n)
                    and int(c["p"]) == int(p)):
                return c
        return None

    def describe(self) -> str:
        cfg = self.config
        return (f"{self.path}\n"
                f"  graph types : {', '.join(self.graph_types)}\n"
                f"  n           : {self.sizes}\n"
                f"  depths      : {self.depths}\n"
                f"  instances   : {cfg.get('n_instances', '?')} per (type, n)\n"
                f"  draws S     : {cfg.get('n_samples', '?')}\n"
                f"  methods     : {len(self.methods)}\n"
                f"  records     : {len(self.df)} rows over {len(self.cells)} cells\n"
                f"  calibration : {len(self.calibration)} cell(s)")
