"""
sampling.py -- the Sampling track.

Protocol.  S parameter sets are drawn from the prior at p = 1, 2, 3 and each
expansion rule maps every draw to the target depth q.  No cost function is
optimised and no rule sees a circuit.  The S expanded schedules of a rule are
then evaluated and the best is reported, which is the sampling analogue of a
random-restart budget and is what makes the score comparable with an optimiser
that also spends circuits before returning one answer.

    score        max over the S draws of the approximation ratio
    n_evals      S, plus the circuits the prior spent (0 unless the "trained"
                 prior is used) and the calibration cost amortised over the
                 instances of the cell
    saved        the best schedule's angles, the approximation ratio of every
                 draw, the drawn base sets, the drawn endpoints, the calibration
                 the draw used

Endpoint ranges per depth.  What a draw searches over is the two endpoint
scales, and their optimum moves with the depth as well as with the graph.  The
design row of a draw -- its position in the Latin hypercube, its shape exponent
and its jitter -- is therefore fixed per draw index and shared by every depth,
while the map from that row to (gamma_end, beta_end) uses the range the
calibration measured for *this* cell.  Draw 7 is the same draw at p = 4 and at
p = 40; it is only rescaled.

All rules at one depth are evaluated in a single batched simulator call, so the
whole track costs one Aer invocation per (instance, depth) chunk rather than one
per schedule.
"""
from __future__ import annotations

import time

import numpy as np

from .adaptive import AdaptiveSpec, sample_adaptive
from .priors import PriorSpec, draw_design, draw_sets
from .rules.base import Context

__all__ = ["sample_sets", "run_sampling"]


def sample_sets(prior: PriorSpec, ctx: Context, n_samples: int, base_seed,
                engine=None, kappa_ranges=None, design=None):
    """Draw ``n_samples`` base-set triples.

    Returns ``(list_of_sets, list_of_anchors, setup_evals)``.  The anchors are
    per draw because the endpoint scales are part of what is sampled; the rule
    that expands a draw is given that draw's anchors, not the reference ones.
    """
    seed = [*np.atleast_1d(base_seed).tolist()]
    if design is None:
        design = draw_design(prior, int(n_samples), np.random.default_rng([*seed, 0xD3516]))
    sets_list, anchors_list, setup = [], [], 0
    for s in range(int(n_samples)):
        rng = np.random.default_rng([*seed, 0x5A3D, s])
        sets, anchors, cost = draw_sets(prior, ctx, rng, u=design[s], engine=engine,
                                        kappa_ranges=kappa_ranges)
        sets_list.append(sets)
        anchors_list.append(anchors)
        setup += int(cost)
    return sets_list, anchors_list, setup


def run_sampling(engine, instance, depths, rules, prior: PriorSpec, ctx: Context,
                 n_samples: int, base_seed, save_all_angles: bool = False,
                 calibration=None, calibration_share: int = 1,
                 adaptive: AdaptiveSpec = None, progress=None):
    """The Sampling track for one instance.  One row per (rule, depth).

    ``calibration`` is a :class:`~siqaoa.calibrate.Calibration`; when present it
    supplies the endpoint search range of each cell and the circuits it cost.
    ``calibration_share`` is the number of benchmark instances that share one
    calibration, used to amortise that cost into ``n_evals``.
    """
    t_start = time.perf_counter()
    seed = [*np.atleast_1d(base_seed).tolist()]
    # one design, shared by every depth: a draw index means the same draw throughout
    design = draw_design(prior, int(n_samples), np.random.default_rng([*seed, 0xD3516]))

    rows = []
    base_sets_by_depth = {}
    for q in sorted(int(p) for p in depths):
        t0 = time.perf_counter()
        k_ranges = None
        cal_evals = 0
        cal_note = None
        if calibration is not None:
            k_ranges = calibration.ranges(instance.graph_type, instance.n, q)
            cal_evals = calibration.evals(instance.graph_type, instance.n, q)
            cell = calibration.get(instance.graph_type, instance.n, q)
            cal_note = None if cell is None else dict(
                kappa_gamma=cell.kappa_gamma, kappa_beta=cell.kappa_beta,
                kappa_gamma_range=list(cell.kappa_gamma_range),
                kappa_beta_range=list(cell.kappa_beta_range),
                ramp_ar=cell.ar_mean, n_instances=cell.n_instances)

        if progress is not None:
            tag = ("uncalibrated" if k_ranges is None else
                   f"kg in [{k_ranges[0][0]:.2f}, {k_ranges[0][1]:.2f}]")
            progress.stage(f"p={q}: {n_samples} draws, {tag}")

        sets_list, anchors_list, setup_evals = sample_sets(
            prior, ctx, n_samples, base_seed, engine, kappa_ranges=k_ranges, design=design)

        # a context per draw: it carries that draw's endpoints, so an anchored
        # rule pins to the endpoints its own draw chose, and a distinct seed, so
        # the stochastic rules differ between draws
        contexts = [Context(anchors=anchors_list[s], weighted=ctx.weighted,
                            sigma_E=ctx.sigma_E, w_mean=ctx.w_mean,
                            seed=int(ctx.seed) + 7919 * s, extra=dict(ctx.extra))
                    for s in range(len(sets_list))]

        # ---- expansion (no circuits) -------------------------------------
        G, B, owner, failures = [], [], [], {}
        for label, rule in rules:
            for s, sets in enumerate(sets_list):
                try:
                    g, b = rule.expand(sets, q, contexts[s])
                    g = np.asarray(g, float).ravel()
                    b = np.asarray(b, float).ravel()
                    if g.size != q or b.size != q or not (np.all(np.isfinite(g))
                                                          and np.all(np.isfinite(b))):
                        raise ValueError(
                            f"rule returned {g.size}/{b.size} finite angles, expected {q}")
                except Exception as exc:
                    failures.setdefault(label, []).append(
                        f"draw {s}: {type(exc).__name__}: {exc}")
                    continue
                G.append(g); B.append(b); owner.append((label, s))

        if not G:
            continue

        # ---- one batched evaluation for every rule and every draw --------
        # Reduced, not materialised.  The whole (rules x draws, 2^n) matrix is
        # 2.1 GiB at n = 18 and is what used to OOM-kill workers; only the
        # energies and the winning row of each rule are needed, so the engine
        # streams the batch and keeps one distribution per rule.
        energies, best_row = engine.best_by_group(
            np.vstack(G), np.vstack(B), [lab for lab, _ in owner])
        ar_all = energies / engine.c_max
        eval_seconds = time.perf_counter() - t0

        by_rule: dict[str, list[int]] = {}
        for k, (label, _) in enumerate(owner):
            by_rule.setdefault(label, []).append(k)

        share = max(int(calibration_share), 1)
        cal_amortised = cal_evals / share

        for label, rule in rules:
            idx = by_rule.get(label)
            if not idx:
                rows.append(dict(method=label, p=int(q), status="failed",
                                 errors=failures.get(label, [])[:5]))
                continue
            ars = ar_all[idx]
            kbest, pr_best = best_row[label]
            g, b = G[kbest], B[kbest]
            m = engine.metrics_from_probs(pr_best, g, b)
            m.pop("p", None)                                 # supplied explicitly below
            n_ev = len(idx) + setup_evals + cal_amortised
            row = dict(
                method=label, p=int(q), status="ok",
                family=rule.family, citation=rule.citation, config=dict(rule.cfg),
                gamma=[float(x) for x in g], beta=[float(x) for x in b],
                best_sample=int(owner[kbest][1]),
                drawn_anchors=anchors_list[owner[kbest][1]].describe(),
                calibration=cal_note,
                n_samples=len(idx), n_evals=float(n_ev),
                sample_evals=len(idx), setup_evals=int(setup_evals),
                calibration_evals=int(cal_evals),
                calibration_evals_amortised=float(cal_amortised),
                seconds=float(eval_seconds * len(idx) / max(len(owner), 1)),
                ar_samples=[float(v) for v in ars],
                ar_mean=float(np.mean(ars)), ar_std=float(np.std(ars)),
                ar_median=float(np.median(ars)), ar_min=float(np.min(ars)),
                errors=failures.get(label, [])[:5],
                **m)
            row["tts_calls"] = (n_ev * row["repetitions_99"]
                                if np.isfinite(row["repetitions_99"]) else float("inf"))
            if save_all_angles:
                row["gamma_all"] = [[float(x) for x in G[k]] for k in idx]
                row["beta_all"] = [[float(x) for x in B[k]] for k in idx]
            rows.append(row)

        # ---- the adaptive sampler, if it is on -------------------------
        # It does not go through the base-set/rule indirection: it draws
        # schedules directly from the enriched family and spends its own budget,
        # so it is charged separately and the 16 rules above stay untouched and
        # comparable with the previous run.
        if adaptive is not None and adaptive.enabled:
            n0 = engine.n_evaluations
            t_ad = time.perf_counter()
            res = sample_adaptive(
                engine, instance, q, adaptive,
                (k_ranges[0] if k_ranges else prior.kappa_gamma_range),
                (k_ranges[1] if k_ranges else prior.kappa_beta_range),
                ctx.anchors.gamma_end, ctx.anchors.beta_end,
                np.random.default_rng([*seed, 0xADA9, int(q)]), progress=progress)
            spent = int(engine.n_evaluations - n0)
            n_ev = spent + cal_amortised
            reps = float(res["tts99"] / res["T_p"]) if res["T_p"] > 0 else float("inf")
            row = dict(
                method="siQAOA", p=int(q), status="ok", family="adaptive",
                citation="this work", config=adaptive.describe(),
                gamma=[float(x) for x in res["gamma"]],
                beta=[float(x) for x in res["beta"]],
                energy=float(res["ar"] * engine.c_max),
                cost=float(-res["ar"] * engine.c_max),
                ar=float(res["ar"]), p_opt=float(res["p_opt"]),
                T_p=float(res["T_p"]),
                T_p_raw=float(np.abs(res["gamma"]).sum() + np.abs(res["beta"]).sum()),
                repetitions_99=reps, tts99=float(res["tts99"]),
                tts_layers=(q / res["p_opt"]) if res["p_opt"] > 0 else float("inf"),
                best_sample=int(res["best_draw"]),
                drawn_anchors=dict(gamma_end=res["gamma_end"], beta_end=res["beta_end"]),
                calibration=cal_note,
                n_samples=int(spent), n_evals=float(n_ev),
                sample_evals=spent, setup_evals=0,
                calibration_evals=int(cal_evals),
                calibration_evals_amortised=float(cal_amortised),
                seconds=float(time.perf_counter() - t_ad),
                ar_samples=[float(v) for v in res["ar_samples"]],
                p_opt_samples=[float(v) for v in res["p_opt_samples"]],
                ar_mean=float(np.mean(res["ar_samples"])),
                ar_std=float(np.std(res["ar_samples"])),
                ar_median=float(np.median(res["ar_samples"])),
                ar_min=float(np.min(res["ar_samples"])),
                # what selecting on another metric would have given, for free
                alt_selection=res["alt"],
                errors=[])
            row["tts_calls"] = n_ev * reps if np.isfinite(reps) else float("inf")
            rows.append(row)
            if progress is not None:
                progress.result(f"p={q}: siQAOA AR {res['ar']:.4f}, p_opt "
                                f"{res['p_opt']:.4f}, {spent} circuits")

        # the drawn base sets and endpoints are the protocol's input, so they
        # are recorded; they differ per depth only in their endpoint scaling
        base_sets_by_depth[int(q)] = [
            dict(draw=s, anchors=anchors_list[s].describe(),
                 sets={int(pp): dict(gamma=[float(x) for x in sets_list[s][pp][0]],
                                     beta=[float(x) for x in sets_list[s][pp][1]])
                       for pp in sorted(sets_list[s])})
            for s in range(len(sets_list))]

        if progress is not None:
            best = max((r for r in rows if r.get("p") == q and r["status"] == "ok"),
                       key=lambda r: r["ar"], default=None)
            if best is not None:
                progress.result(f"p={q}: best {best['method']} AR {best['ar']:.4f} "
                                f"({len(owner)} circuits, {eval_seconds:.1f}s)")

    for r in rows:
        r["total_seconds"] = float(time.perf_counter() - t_start)
    return rows, base_sets_by_depth
