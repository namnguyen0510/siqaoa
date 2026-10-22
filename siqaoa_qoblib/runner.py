"""
runner.py -- the parallel, resumable QOBLIB runner.

Phases, in order
----------------
1. **select**      size every QOBLIB LP file (``catalog.py``); ``coverage.csv``
2. **map**         map, enumerate and verify every candidate (``mapping.py``);
                   ``instances/*.json`` holds each instance's spec, ground truth,
                   Ising terms and the SHA-1 of its energy vector
3. **calibrate**   leave-one-out endpoint scans (``calibration.py``), cached in
                   ``calibration_scans.jsonl`` and summarised in ``calibration.json``
4. **benchmark**   one task per (track, instance), exactly the two protocols of
                   ``run_study.py``: COBYLA along the INTERP ladder, and the 16
                   one-shot rules plus ``siQAOA`` on the Sampling track
5. **report**      siqaoa's tables plus the MIP-level ones (``report.py``)

Workers rebuild their instance from the LP file and refuse to run if its
energies do not hash to the value recorded in phase 2.  Everything else --
the pool, the crash recovery that halves the workers after an OOM kill, the
progress stream, ``records.jsonl`` as the resumption point, the refusal to mix
two configurations in one ``--out`` -- is siqaoa's own machinery, reused.
"""
from __future__ import annotations

import json
import os
import re
import time
import traceback
import zlib

import numpy as np

from .paths import ensure_siqaoa

ensure_siqaoa()

from siqaoa import runner as _runner                               # noqa: E402
from siqaoa.progress import Progress, ProgressPrinter, set_channel  # noqa: E402

from .calibration import (class_cells, load_scans, plan_sources, scan_key,  # noqa: E402
                          scan_task, target_calibration)
from .study import QoblibConfig, enumerate_tasks, study_metadata   # noqa: E402

__all__ = ["run_qoblib_study", "run_task", "prepare_instances", "instance_filename"]

POOL_RESTARTS = _runner.POOL_RESTARTS
_jsonable = _runner._jsonable


def instance_filename(key: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", key) + ".json"


# ============================================================================
#  Phases 1 and 2: select and map
# ============================================================================
def prepare_instances(cfg: QoblibConfig, log=print):
    """``(records, coverage)``: the instances to run, fully mapped and verified."""
    from .bkv import load_bkv
    from .catalog import select_instances
    from .mapping import TooManyQubits
    from .paths import ensure_pylotus5, find_pylotus5, find_pylotus5_summary, find_qoblib
    from .problem import build_problem

    root = find_qoblib(cfg.qoblib_root or None)
    ensure_pylotus5(cfg.pylotus5_path or None)
    try:
        p5_parent = find_pylotus5(cfg.pylotus5_path or None)
    except FileNotFoundError:
        p5_parent = None
    sel = select_instances(root, cfg.policy, cfg.hubo, cfg.penalty_factor, cfg.min_qubits,
                           cfg.max_qubits, cfg.families or None, cfg.models or None,
                           cfg.pattern or None, find_pylotus5_summary(p5_parent),
                           cfg.scan_max_kb, log=log)
    bkv = load_bkv(root)
    records = []
    t0 = time.time()
    for k, spec in enumerate(sel.candidates):
        cov = sel.coverage[spec.key]
        try:
            prob = build_problem(spec, max_qubits=cfg.max_qubits, bkv_table=bkv)
        except TooManyQubits as exc:
            cov.update(status="above-max-qubits", qubits=exc.n, encoding=exc.encoding,
                       note=str(exc))
            continue
        except Exception as exc:                                  # noqa: BLE001
            cov.update(status="error", note=f"{type(exc).__name__}: {exc}")
            continue
        m = prob.meta
        cov.update(qubits=prob.n, encoding=prob.encoding, penalty_exact=m.get("penalty_exact"),
                   n_terms=m.get("n_terms"), max_degree=m.get("max_degree"),
                   mip_opt=m.get("mip_opt"), bkv=m.get("bkv"), bkv_match=m.get("bkv_match"),
                   feasible_fraction=m.get("feasible_fraction"),
                   penalty_share=m.get("penalty_share"))
        if m.get("separable") and not cfg.keep_separable:
            cov.update(status="separable",
                       note="no multi-qubit term: presolve left independent single-qubit "
                            "fields, which any p = 1 schedule solves (--keep-separable)")
            continue
        if not m.get("penalty_exact", True):
            cov["note"] = "penalty NOT exact: a ground state decodes to a non-optimal point"
        cov["status"] = "selected"
        records.append(prob.to_record())
        if log:
            log(f"  map [{k + 1}/{len(sel.candidates)}] {spec.key}: {prob.encoding}, "
                f"{prob.n} qubits, {m.get('n_terms')} terms (degree {m.get('max_degree')}), "
                f"optimum {m.get('mip_opt'):g}"
                + (f", QOBLIB {m.get('bkv'):g} {'ok' if m.get('bkv_match') else 'MISMATCH'}"
                   if m.get("bkv") is not None else "")
                + ("" if m.get("penalty_exact") else ", PENALTY NOT EXACT"))
    records.sort(key=lambda r: (r["class_key"], r["n"], r["name"]))
    counters: dict = {}
    for r in records:
        r["index"] = counters.get(r["class_key"], 0)
        counters[r["class_key"]] = r["index"] + 1
    if log:
        log(f"map: {len(records)} instance(s) selected in {time.time() - t0:.1f}s")
    return records, sel.coverage


# ============================================================================
#  Worker
# ============================================================================
def run_task(payload: dict) -> dict:
    """One (track, instance) task.  Runs in a worker process; never raises."""
    from siqaoa.anchors import anchors_for
    from siqaoa.calibrate import Calibration
    from siqaoa.optimise import optimise_ladder
    from siqaoa.rules import build_rules
    from siqaoa.rules.base import Context
    from siqaoa.sampling import run_sampling

    from .mapping import InstanceSpec
    from .paths import ensure_pylotus5
    from .problem import QoblibEngine, build_problem

    key = payload["key"]
    t0 = time.perf_counter()
    try:
        if _runner._WORKER_QUEUE is not None:
            set_channel(_runner._WORKER_QUEUE, key)
        prog = Progress(key)
        cfg = QoblibConfig.from_dict(payload["config"])
        ensure_pylotus5(cfg.pylotus5_path or None)
        rec = payload["instance"]
        spec = InstanceSpec.from_dict(rec["spec"])
        prog.stage(f"mapping {spec.key}")
        prob = build_problem(spec, max_qubits=cfg.max_qubits,
                             expect_sha1=rec["meta"]["energy_sha1"], spin_terms=False)
        engine = QoblibEngine(prob, backend=cfg.backend, max_batch=cfg.max_batch,
                              shots=cfg.shots)
        anchors = anchors_for(prob, cfg.anchor, cfg.kappa_gamma, cfg.kappa_beta)
        seed = int(payload["task_seed"])
        ctx = Context(anchors=anchors, weighted=True, sigma_E=prob.sigma_E, w_mean=1.0,
                      seed=seed)
        track = payload["track"]

        base_sets = None
        if track == "optimised":
            rng = np.random.default_rng([seed, 0x0F7])
            rows = optimise_ladder(
                engine, depths=cfg.depths, rng=rng, restarts=cfg.opt_restarts, ctx=ctx,
                report=cfg.depths, optimizer=cfg.optimizer, ladder=cfg.ladder,
                budget_scale=cfg.budget_scale, budget_cap=cfg.budget_cap,
                trace_max=cfg.trace_max, progress=prog)
            for r in rows:
                r.update(method=cfg.optimizer, protocol="Optimised", family="optimiser",
                         status="ok")
                reps = r.get("repetitions_99", float("inf"))
                r["tts_calls"] = r["cum_evals"] * reps if np.isfinite(reps) else float("inf")
        else:
            calibration = (Calibration.from_dict(payload["calibration"])
                           if payload.get("calibration") else None)
            rows, base_sets = run_sampling(
                engine, prob, cfg.depths, build_rules(cfg.rule_specs()), cfg.prior_spec(),
                ctx, n_samples=cfg.n_samples, base_seed=[seed, 0x11],
                save_all_angles=cfg.save_all_angles, calibration=calibration,
                calibration_share=max(1, int(payload.get("calibration_share", 1))),
                adaptive=cfg.adaptive_spec(), progress=prog)
            for r in rows:
                r["protocol"] = "Sampling"

        # MIP-level metrics for rows assembled without a distribution (the adaptive
        # sampler's).  One extra evaluation of the *returned* schedule, reported
        # but never charged to the protocol.
        for r in rows:
            if r.get("status") == "ok" and "p_feas" not in r:
                pr = engine.uncounted_probabilities(r["gamma"], r["beta"])
                r.update(engine.mip_metrics(pr))

        meta = rec["meta"]
        common = dict(
            task_key=key, track=track, graph_type=prob.graph_type, n=prob.n,
            instance=int(rec["index"]), instance_name=prob.name, instance_key=prob.key,
            qoblib_family=spec.family, qoblib_model=spec.model, qoblib_subset=spec.subset,
            encoding=prob.encoding, policy=spec.policy, penalty_factor=spec.penalty_factor,
            c_max=prob.c_max, e_min=prob.energy_min, energy_max=prob.energy_max,
            energy_mu=prob.energy_mu, energy_sigma=prob.energy_sigma,
            mip_opt=prob.mip_opt, obj_sense="min" if prob.obj_sense > 0 else "max",
            penalty_exact=meta.get("penalty_exact"), bkv=meta.get("bkv"),
            feasible_fraction=meta.get("feasible_fraction"),
            n_ground_states=meta.get("n_ground_states"), sigma_E=prob.sigma_E,
            weighted=True, anchors=anchors.describe(), seed=seed,
            calibration_sources=payload.get("calibration_sources") or [])
        for r in rows:
            r.update(common)

        ok_rows = [r for r in rows if r.get("status") == "ok"]
        best = max(ok_rows, key=lambda r: r["ar"], default=None)
        summary = (f"{len(rows)} row(s)" if best is None else
                   f"{len(rows)} rows; best AR {best['ar']:.4f} ({best['method']} "
                   f"p={best['p']}, p_opt_mip {best.get('p_opt_mip', float('nan')):.3g}); "
                   f"{engine.n_evaluations} circuits")
        return dict(key=key, ok=True, rows=_jsonable(rows),
                    base_sets=_jsonable(base_sets) if base_sets is not None else None,
                    instance_key=prob.key, n=prob.n, track=track,
                    graph_type=prob.graph_type, instance_index=int(rec["index"]),
                    n_evaluations=int(engine.n_evaluations),
                    seconds=time.perf_counter() - t0, summary=summary)
    except Exception as exc:                                        # noqa: BLE001
        return dict(key=key, ok=False, rows=[], base_sets=None,
                    seconds=time.perf_counter() - t0,
                    summary=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())


# ============================================================================
#  Parent
# ============================================================================
def _check_config(out: str, cfg: QoblibConfig) -> None:
    path = os.path.join(out, "study.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh).get("config", {})
    new = cfg.to_dict()
    # a knob added after the run was planned is the same configuration if it is
    # still at its default
    default = QoblibConfig(workers=1).to_dict()
    diff = [k for k in set(old) | set(new)
            if k not in QoblibConfig.EXECUTION_ONLY and old.get(k) != new.get(k)
            and not (k not in old and new.get(k) == default.get(k))]
    if diff:
        raise SystemExit(
            f"{out} already holds a different configuration (differs in: "
            f"{', '.join(sorted(diff))}).\nUse a new --out for a new configuration, "
            f"or delete {out} to start over.")


def _check_selection(out: str, records: list) -> None:
    """A resumed run must see the same instances with the same energies."""
    path = os.path.join(out, "selection.json")
    now = {r["key"]: r["meta"]["energy_sha1"] for r in records}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
        if old != now:
            changed = sorted(set(old) ^ set(now) | {k for k in set(old) & set(now)
                                                     if old[k] != now[k]})
            raise SystemExit(
                f"{out} was planned on a different instance set or mapping "
                f"({len(changed)} instance(s) differ, e.g. {changed[:3]}). "
                "QOBLIB or pylotus5 changed since; use a new --out.")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(now, fh, indent=1)


def _memory_report(cfg: QoblibConfig, records: list) -> None:
    if not records:
        return
    n = max(int(r["n"]) for r in records)
    from .problem import QoblibEngine
    state = (1 << n) * 16 / 2**20
    arrays = (1 << n) * 34 / 2**20                   # cost, energies, masks, objective
    buf = QoblibEngine.DEFAULT_MAX_BYTES / 2**20
    per_worker = (3 * state + arrays + buf) / 1024
    avail = _runner._available_memory_gib()
    line = (f"memory | n_max {n}: statevector {state:.1f} MiB, instance arrays "
            f"{arrays:.0f} MiB, evaluation buffer <= {buf:.0f} MiB -> about "
            f"{per_worker:.2f} GiB per worker, {per_worker * cfg.workers:.1f} GiB at "
            f"{cfg.workers} workers")
    print(line + (f" | {avail:.1f} GiB available" if avail else ""))
    if avail and per_worker * cfg.workers > 0.8 * avail:
        print(f"  WARNING: above 80% of available memory; use --workers "
              f"{max(1, int(0.8 * avail / per_worker))} or fewer.")


def _task_seed(cfg: QoblibConfig, track: str, key: str) -> int:
    # stable across interpreters: crc32 of the key, never Python's str hash
    ss = np.random.SeedSequence([cfg.seed, {"optimised": 0, "sampling": 1}[track],
                                 zlib.crc32(key.encode("utf-8"))])
    return int(ss.generate_state(1)[0] % (2**31 - 1))


def _pool(fn, payloads, workers, queue, printer, on_result, label, max_n):
    left = payloads
    for attempt in range(POOL_RESTARTS + 1):
        left, crashed = _runner._drain_pool(fn, left, workers, queue, printer, on_result)
        if not crashed:
            break
        print(f"\n  !! a worker in the {label} pool died without raising, {len(left)} "
              f"task(s) unfinished. At n = {max_n} that is almost always the OS "
              f"out-of-memory killer; retrying with fewer workers.")
        if attempt == POOL_RESTARTS or not left:
            break
        workers = max(1, workers // 2)
        print(f"     restart {attempt + 1}/{POOL_RESTARTS} with {workers} worker(s)\n")
    return left


def _calibration_phase(cfg, out, records, pending_sampling, queue_factory):
    """Run the scans the pending sampling tasks need; return per-target calibrations."""
    spec = cfg.calibration_spec()
    plan = plan_sources(records, cfg.cal_window)
    by_key = {r["key"]: r for r in records}
    targets = [k for k in pending_sampling]
    needed = sorted({(s, p) for t in targets for s in plan[t] for p in cfg.depths})
    scans_path = os.path.join(out, "calibration_scans.jsonl")
    scans = load_scans(scans_path)
    todo = [(s, p) for s, p in needed if scan_key(s, p) not in scans]
    n_cal = sum(1 for t in targets if plan[t])
    print(f"calibration: leave-one-out, window {cfg.cal_window}: {n_cal} of {len(targets)} "
          f"target(s) have held-out sources; {len(needed)} scan(s) needed, "
          f"{len(needed) - len(todo)} cached, {len(todo)} to run")
    orphans: dict = {}
    for t in targets:
        if not plan[t]:
            orphans.setdefault(by_key[t]["class_key"], []).append(by_key[t]["name"])
    if orphans:
        print(f"  WARNING: {sum(map(len, orphans.values()))} target(s) have no held-out source "
              f"within --cal-window {cfg.cal_window} and fall back to the global MaxCut ranges "
              f"kappa_gamma {list(cfg.prior_kappa_gamma_range)}, kappa_beta "
              f"{list(cfg.prior_kappa_beta_range)}:")
        for cls, names in sorted(orphans.items()):
            print(f"    {cls}: {', '.join(sorted(names))}")
        if any(c.startswith("02-labs/integer") for c in orphans):
            print("    LABS scans put kappa_beta at 0.10-0.14, below that range; "
                  "--cal-window 2 calibrates each length on N+-1, N+-2 (README_QOBLIB.md)")
    if todo:
        payloads = [dict(key=scan_key(s, p), config=cfg.to_dict(), instance=by_key[s], p=p)
                    for s, p in sorted(todo, key=lambda sp: (-by_key[sp[0]]["n"], -sp[1]))]
        queue = queue_factory()
        printer = ProgressPrinter(queue, total=len(payloads),
                                  log_path=os.path.join(out, "progress.log"),
                                  verbose=cfg.verbose, status_every=cfg.status_every)
        with printer, open(scans_path, "a", encoding="utf-8") as fh, \
                open(os.path.join(out, "errors.jsonl"), "a", encoding="utf-8") as err_fh:
            def _record(res):
                if res["ok"]:
                    fh.write(json.dumps(_jsonable(res["scan"])) + "\n")
                    fh.flush()
                    scans[res["key"]] = res["scan"]
                else:
                    err_fh.write(json.dumps(dict(task_key=res["key"], error=res["summary"],
                                                 traceback=res.get("traceback", ""))) + "\n")
                    err_fh.flush()
                printer.task_finished(res["key"], res["ok"], res["summary"])
            try:
                _pool(scan_task, payloads, cfg.workers, queue, printer, _record,
                      "calibration", max(r["n"] for r in records))
            except KeyboardInterrupt:
                print("\ncalibration interrupted; finished scans are cached.")
                raise
    cal = {}
    path = os.path.join(out, "calibration.json")
    doc = dict(mode="leave-one-out", window=cfg.cal_window, targets={})
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            doc["targets"].update(json.load(fh).get("targets", {}))
    for t in targets:
        c = target_calibration(by_key[t], plan[t], scans, cfg.depths, spec,
                               cfg.prior_kappa_gamma_range, cfg.prior_kappa_beta_range)
        cal[t] = c
        doc["targets"][t] = dict(
            sources=plan[t],
            cells=[] if c is None else [x.to_dict() for x in c.cells.values()],
            note=None if c is not None else "no held-out source: global kappa ranges")
    # class-level cells over every scan: where kappa sits per QOBLIB formulation.
    # siqaoa.figdata reads "cells", so make_plots.py draws them unchanged.
    doc["cells"] = class_cells(scans, spec)
    doc["fallback_gamma"] = list(cfg.prior_kappa_gamma_range)
    doc["fallback_beta"] = list(cfg.prior_kappa_beta_range)
    edges = [c for c in doc["cells"] if c["edge_gamma"] or c["edge_beta"]]
    if edges:
        print(f"calibration: {len(edges)} class cell(s) have a scan optimum on the edge of "
              "the searched span (edge_gamma/edge_beta in calibration.json)")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_jsonable(doc), fh, indent=1)
    return cal, plan


def run_qoblib_study(cfg: QoblibConfig) -> dict:
    """The whole run.  Returns a small dictionary of counts."""
    import multiprocessing as mp

    from .catalog import coverage_text, write_coverage

    out = cfg.out
    os.makedirs(os.path.join(out, "instances"), exist_ok=True)
    _check_config(out, cfg)

    records, coverage = prepare_instances(cfg)
    write_coverage(os.path.join(out, "coverage.csv"), coverage)
    print("\n" + coverage_text(coverage) + "\n")
    if not records:
        print("no instance fits the qubit window; nothing to run "
              f"(--min-qubits {cfg.min_qubits}, --max-qubits {cfg.max_qubits}).")
        return dict(total=0, done=0, ran=0, failed=0)
    _check_selection(out, records)
    for r in records:
        with open(os.path.join(out, "instances", instance_filename(r["key"])), "w",
                  encoding="utf-8") as fh:
            json.dump(_jsonable(r), fh, indent=1)
    counts: dict = {}
    for row in coverage.values():
        counts[row.get("status", "")] = counts.get(row.get("status", ""), 0) + 1
    with open(os.path.join(out, "study.json"), "w", encoding="utf-8") as fh:
        json.dump(_jsonable(study_metadata(cfg, records, counts)), fh, indent=1)

    rec_path = os.path.join(out, "records.jsonl")
    done = _runner._load_done(rec_path)
    tasks = enumerate_tasks(cfg, records)
    pending = [t for t in tasks if t.key not in done]
    print(f"siQAOA-QOBLIB | {len(records)} instances in "
          f"{len({r['class_key'] for r in records})} classes | {len(tasks)} tasks "
          f"({len(done)} already done, {len(pending)} to run) | {cfg.workers} workers | "
          f"backend {cfg.backend} | out {out}")
    _memory_report(cfg, records)
    if not pending:
        print("nothing to do.")
        return dict(total=len(tasks), done=len(done), ran=0, failed=0)

    manager = mp.Manager()
    by_key = {r["key"]: r for r in records}

    cal, plan = {}, {}
    pending_sampling = [t.instance_key for t in pending if t.track == "sampling"]
    if pending_sampling and cfg.calibrate:
        cal, plan = _calibration_phase(cfg, out, records, pending_sampling, manager.Queue)

    payloads = []
    for t in pending:
        pl = dict(key=t.key, track=t.track, config=cfg.to_dict(),
                  instance=by_key[t.instance_key],
                  task_seed=_task_seed(cfg, t.track, t.instance_key))
        if t.track == "sampling":
            c = cal.get(t.instance_key)
            pl.update(calibration=None if c is None else c.to_dict(),
                      calibration_share=max(1, len(plan.get(t.instance_key, []))),
                      calibration_sources=plan.get(t.instance_key, []) if c else [])
        payloads.append(pl)

    queue = manager.Queue()
    printer = ProgressPrinter(queue, total=len(pending),
                              log_path=os.path.join(out, "progress.log"),
                              verbose=cfg.verbose, status_every=cfg.status_every)
    ran = failed = 0
    t_start = time.time()
    with printer, open(rec_path, "a", encoding="utf-8") as rec_fh, \
            open(os.path.join(out, "base_sets.jsonl"), "a", encoding="utf-8") as bs_fh, \
            open(os.path.join(out, "errors.jsonl"), "a", encoding="utf-8") as err_fh:

        def _record(res):
            nonlocal ran, failed
            ran += 1
            if res["ok"]:
                for row in res["rows"]:
                    rec_fh.write(json.dumps(row) + "\n")
                if res.get("base_sets") is not None:
                    # the fields siqaoa.figdata reads, so make_plots.py works as is
                    bs_fh.write(json.dumps(dict(task_key=res["key"],
                                                graph_type=res["graph_type"], n=res["n"],
                                                instance=res["instance_index"],
                                                instance_key=res["instance_key"],
                                                base_sets=res["base_sets"])) + "\n")
                rec_fh.flush()
            else:
                failed += 1
                err_fh.write(json.dumps(dict(task_key=res["key"], error=res["summary"],
                                             traceback=res.get("traceback", ""))) + "\n")
                err_fh.flush()
            printer.task_finished(res["key"], res["ok"], res["summary"])

        try:
            left = _pool(run_task, payloads, cfg.workers, queue, printer, _record,
                         "benchmark", max(r["n"] for r in records))
            if left:
                print(f"\n{len(left)} task(s) never completed. Finished work is in "
                      "records.jsonl; rerun the same command to resume.")
        except KeyboardInterrupt:
            printer.status()
            print("\ninterrupted; finished tasks are in records.jsonl -- rerun to resume.")

    print(f"\n{ran} task(s) in {time.time() - t_start:.1f}s, {failed} failed.")
    return dict(total=len(tasks), done=len(done) + ran - failed, ran=ran, failed=failed)
