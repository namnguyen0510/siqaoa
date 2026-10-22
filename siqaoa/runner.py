"""
runner.py -- the parallel, resumable task runner.

One task is one (track, graph type, n, instance).  Tasks are independent, so
they are handed to a ``ProcessPoolExecutor`` of up to 64 workers.  Each worker
pins its simulator and every numerical library to a single thread, because the
parallelism is across tasks: letting Aer thread as well oversubscribes the
machine and makes a 64-worker run slower than a 16-worker one.

Two phases.  When the Sampling track is in play the run first measures each
cell's endpoint scales on held-out instances (``calibrate.py``), caches them in
``calibration.json`` and hands them to every sampling task.  The benchmark
phase then runs as usual.  A rerun reuses the cache, so calibration is paid once
per ``--out``.

Resumability.  Every finished task appends its rows to ``records.jsonl`` and its
key to the done set.  Rerunning the same command skips whatever is already
there, so an interrupted study continues instead of restarting.  Use a fresh
``--out`` for a different configuration; the runner refuses to mix two
configurations in one directory.

Output files (all under ``--out``)

    study.json            configuration, design, ensembles, versions, metrics
    calibration.json      each cell's measured endpoint scales and search range
    instances/*.json      every instance with its brute-force optimum
    records.jsonl         one row per (task, method, depth), angles included
    base_sets.jsonl       the Sampling track's drawn base sets, per instance
    summary_table.csv     Cell / Method / Protocol / Score
    summary_by_cell.csv   the same, pivoted for reading
    progress.log          the full progress stream
    errors.jsonl          any task that failed, with its traceback
"""
from __future__ import annotations

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from .anchors import anchors_for
from .calibrate import Calibration, CellCalibration, calibrate_cell
from .engine import QAOAEngine
from .instances import MaxCutInstance, save_dataset
from .optimise import optimise_ladder
from .progress import Progress, ProgressPrinter, set_channel
from .rules import build_rules
from .rules.base import Context
from .sampling import run_sampling
from .study import (StudyConfig, Task, build_instances, enumerate_tasks,
                    study_metadata, write_metadata, TAG)

__all__ = ["run_study", "run_task", "run_calibration_task", "run_calibration_phase"]

_WORKER_QUEUE = None

#: how many times the pool may be rebuilt after a worker dies, halving the
#: worker count each time.  A worker that is killed rather than raising takes
#: the whole pool with it, and the parent sees only BrokenProcessPool with no
#: traceback.  The overwhelmingly common cause is the OS out-of-memory killer,
#: so halving the workers is the right first response.
POOL_RESTARTS = 3


def _drain_pool(fn, payloads, workers, queue, printer, on_result):
    """Run ``fn`` over ``payloads``, returning the ones that did not finish.

    Returns ``(unfinished, crashed)``.  On a normal run ``unfinished`` is empty.
    If the pool breaks, every payload whose future never produced a result is
    returned so the caller can retry it in a fresh pool.
    """
    pending = {}
    crashed = False
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(queue,)) as pool:
            for pl in payloads:
                pending[pool.submit(fn, pl)] = pl
                printer.task_started(pl["key"])
            for fut in as_completed(list(pending)):
                try:
                    res = fut.result()
                except BrokenProcessPool:
                    crashed = True
                    break
                pending.pop(fut, None)
                on_result(res)
    except BrokenProcessPool:
        crashed = True
    return [pl for pl in pending.values()], crashed


def _crash_report(stage: str, workers: int, left: int, cfg) -> None:
    """Say what a silent worker death almost certainly was, and what to do."""
    biggest = max(cfg.nodes)
    per_row = (1 << biggest) * 8 / 2**20
    print(f"\n  !! a worker in the {stage} pool died without raising, "
          f"{left} task(s) unfinished.")
    print(f"     A worker that is killed rather than raising is almost always the "
          f"OS out-of-memory killer.")
    print(f"     At n = {biggest} one output distribution is {per_row:.2f} MiB and each "
          f"worker is capped at {QAOAEngine.DEFAULT_MAX_BYTES / 2**20:.0f} MiB of them, "
          f"so {workers} workers need about "
          f"{workers * QAOAEngine.DEFAULT_MAX_BYTES / 2**30:.1f} GiB for evaluation "
          f"buffers alone, on top of the simulator.")
    print(f"     Retrying with fewer workers. To control it directly, lower --workers "
          f"or set SIQAOA_MAX_BYTES (bytes per worker, default "
          f"{QAOAEngine.DEFAULT_MAX_BYTES}).")
    print(f"     Check the kernel log with:  dmesg -T | tail -40   "
          f"(look for 'Out of memory: Killed process').")


# ============================================================================
#  Worker
# ============================================================================
def _init_worker(queue) -> None:
    global _WORKER_QUEUE
    _WORKER_QUEUE = queue
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "RAYON_NUM_THREADS"):
        os.environ.setdefault(var, "1")


def _jsonable(obj):
    if isinstance(obj, np.ndarray):
        return [_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if np.isfinite(v) else ("inf" if v > 0 else "-inf")
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(x) for x in obj]
    return obj


def run_calibration_task(payload: dict) -> dict:
    """Measure one cell's endpoint scales.  Runs in a worker process."""
    key = payload["key"]
    t0 = time.perf_counter()
    try:
        if _WORKER_QUEUE is not None:
            set_channel(_WORKER_QUEUE, key)
        prog = Progress(key)
        cfg = StudyConfig.from_dict(payload["config"])
        cal = calibrate_cell(payload["graph_type"], payload["n"], payload["p"],
                             cfg.calibration_spec(), seed=cfg.seed, er_p=cfg.er_p,
                             backend=cfg.backend, anchor=cfg.anchor,
                             max_batch=cfg.max_batch, progress=prog)
        return dict(key=key, ok=True, cell=cal.to_dict(),
                    seconds=time.perf_counter() - t0,
                    summary=(f"kg {cal.kappa_gamma:.3f} "
                             f"[{cal.kappa_gamma_range[0]:.3f}, {cal.kappa_gamma_range[1]:.3f}], "
                             f"kb {cal.kappa_beta:.3f} "
                             f"[{cal.kappa_beta_range[0]:.3f}, {cal.kappa_beta_range[1]:.3f}], "
                             f"ramp AR {cal.ar_mean:.4f}, {cal.n_evals} circuits"))
    except Exception as exc:
        return dict(key=key, ok=False, cell=None, seconds=time.perf_counter() - t0,
                    summary=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())


def run_task(payload: dict) -> dict:
    """Execute one task.  Runs in a worker process; never raises."""
    key = payload["key"]
    t0 = time.perf_counter()
    try:
        if _WORKER_QUEUE is not None:
            set_channel(_WORKER_QUEUE, key)
        prog = Progress(key)

        cfg = StudyConfig.from_dict(payload["config"])
        inst = MaxCutInstance.from_dict(payload["instance"])
        track = payload["track"]
        calibration = (Calibration.from_dict(payload["calibration"])
                       if payload.get("calibration") else None)

        engine = QAOAEngine(inst, backend=cfg.backend, max_batch=cfg.max_batch)
        anchors = anchors_for(inst, cfg.anchor, cfg.kappa_gamma, cfg.kappa_beta)
        seed = int(payload["task_seed"])
        ctx = Context(anchors=anchors, weighted=inst.weighted, sigma_E=inst.sigma_E,
                      w_mean=inst.w_mean, seed=seed)

        base_sets = None
        if track == "optimised":
            rng = np.random.default_rng([seed, 0x0F7])
            rows = optimise_ladder(
                engine, depths=cfg.depths, rng=rng, restarts=cfg.opt_restarts, ctx=ctx,
                report=cfg.depths, optimizer=cfg.optimizer, ladder=cfg.ladder,
                budget_scale=cfg.budget_scale, budget_cap=cfg.budget_cap,
                trace_max=cfg.trace_max, progress=prog)
            for r in rows:
                r["method"] = cfg.optimizer
                r["protocol"] = "Optimised"
                r["family"] = "optimiser"
                r["status"] = "ok"
                reps = r.get("repetitions_99", float("inf"))
                r["tts_calls"] = r["cum_evals"] * reps if np.isfinite(reps) else float("inf")
        else:
            rules = build_rules(cfg.rule_specs())
            rows, base_sets = run_sampling(
                engine, inst, cfg.depths, rules, cfg.prior_spec(), ctx,
                n_samples=cfg.n_samples, base_seed=[seed, 0x11],
                save_all_angles=cfg.save_all_angles, calibration=calibration,
                calibration_share=cfg.n_instances,
                adaptive=cfg.adaptive_spec(), progress=prog)
            for r in rows:
                r["protocol"] = "Sampling"

        common = dict(task_key=key, track=track, graph_type=inst.graph_type,
                      n=inst.n, instance=payload["instance_index"],
                      instance_name=inst.name, c_max=inst.c_max, e_min=inst.e_min,
                      sigma_E=inst.sigma_E, weighted=inst.weighted,
                      anchors=anchors.describe(), seed=seed)
        for r in rows:
            r.update(common)

        ok_rows = [r for r in rows if r.get("status") == "ok"]
        best = max(ok_rows, key=lambda r: r["ar"], default=None)
        summary = (f"{len(rows)} row(s)" if best is None else
                   f"{len(rows)} rows; best AR {best['ar']:.4f} "
                   f"({best['method']} p={best['p']}); {engine.n_evaluations} circuits")
        return dict(key=key, ok=True, rows=_jsonable(rows),
                    base_sets=_jsonable(base_sets) if base_sets is not None else None,
                    instance_index=payload["instance_index"],
                    graph_type=inst.graph_type, n=inst.n, track=track,
                    n_evaluations=int(engine.n_evaluations),
                    seconds=time.perf_counter() - t0, summary=summary)
    except Exception as exc:
        return dict(key=key, ok=False, rows=[], base_sets=None,
                    seconds=time.perf_counter() - t0,
                    summary=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())


# ============================================================================
#  Parent
# ============================================================================
def _load_done(path: str) -> set:
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                done.add(json.loads(line)["task_key"])
            except Exception:
                continue
    return done


def _available_memory_gib() -> float | None:
    """Physical memory the machine reports, or None if it will not say."""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 2**30
    except Exception:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES") / 2**30
    except Exception:
        return None


def _memory_report(cfg: StudyConfig) -> None:
    """Print the projected peak, and say plainly when it will not fit.

    The failure this prevents is a worker being OOM-killed mid run, which
    reaches the parent only as BrokenProcessPool with no traceback. Printing
    the arithmetic up front is cheaper than diagnosing that afterwards.
    """
    n = max(cfg.nodes)
    state = (1 << n) * 16 / 2**20                      # complex statevector, MiB
    buf = QAOAEngine.DEFAULT_MAX_BYTES / 2**20         # evaluation buffer cap, MiB
    per_worker = (state * 3 + buf) / 1024              # GiB, a generous estimate
    peak = per_worker * cfg.workers
    avail = _available_memory_gib()
    line = (f"memory | n_max {n}: statevector {state:.1f} MiB, evaluation buffer "
            f"<= {buf:.0f} MiB, so about {per_worker:.2f} GiB per worker and "
            f"{peak:.1f} GiB at {cfg.workers} workers")
    print(line + (f" | {avail:.1f} GiB available" if avail else ""))
    if avail and peak > 0.8 * avail:
        fits = max(1, int(0.8 * avail / per_worker))
        print(f"  WARNING: that is above 80% of available memory. A worker killed by "
              f"the OS surfaces as BrokenProcessPool with no traceback.")
        print(f"  Use --workers {fits} or fewer, or lower SIQAOA_MAX_BYTES "
              f"(currently {QAOAEngine.DEFAULT_MAX_BYTES}).")


def _check_config(out: str, cfg: StudyConfig) -> None:
    path = os.path.join(out, "study.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh).get("config", {})
    ignore = {"workers", "verbose", "status_every", "out", "backend", "max_batch"}
    new = cfg.to_dict()
    diff = [k for k in set(old) | set(new)
            if k not in ignore and old.get(k) != new.get(k)]
    if diff:
        raise SystemExit(
            f"{out} already holds a different configuration (differs in: {', '.join(sorted(diff))}).\n"
            f"Use a new --out for a new configuration, or delete {out} to start over.")


def run_calibration_phase(cfg: StudyConfig, out: str) -> Calibration:
    """Measure the endpoint scales of every cell, in parallel, and cache them.

    Runs before the benchmark and only when the Sampling track is in play.  The
    instances it uses are held out (see ``calibrate.calibration_instances``), so
    nothing that is later scored takes part in choosing its own search range.
    Results are cached in ``calibration.json`` and reused on a rerun, so the
    phase is paid once per ``--out``.
    """
    spec = cfg.calibration_spec()
    path = os.path.join(out, "calibration.json")
    fallback = (cfg.prior_kappa_gamma_range, cfg.prior_kappa_beta_range)
    if not spec.enabled or "sampling" not in cfg.tracks:
        return Calibration([], *fallback)

    cached = Calibration([], *fallback)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            cached = Calibration.from_dict(json.load(fh))
        cached.fallback_gamma, cached.fallback_beta = fallback

    wanted = [(g, n, p) for g in cfg.graph_types for n in cfg.nodes for p in cfg.depths]
    todo = [c for c in wanted if cached.get(*c) is None]
    if not todo:
        print(f"calibration: {len(wanted)} cell(s) already measured in {path}")
        return cached

    print(f"calibration: measuring {len(todo)} of {len(wanted)} cell(s) on "
          f"{spec.n_instances} held-out instance(s) each, {cfg.workers} workers")

    payloads = [dict(key=f"calib|{TAG[g]}|n{n}|p{p}", config=cfg.to_dict(),
                     graph_type=g, n=n, p=p) for g, n, p in todo]

    import multiprocessing as mp
    manager = mp.Manager()
    queue = manager.Queue()
    printer = ProgressPrinter(queue, total=len(payloads),
                              log_path=os.path.join(out, "progress.log"),
                              verbose=cfg.verbose, status_every=cfg.status_every)
    failed = 0
    with printer:
        def _record(res):
            nonlocal failed
            if res["ok"]:
                cell = CellCalibration.from_dict(res["cell"])
                cached.cells[cell.key] = cell
            else:
                failed += 1
            printer.task_finished(res["key"], res["ok"], res["summary"])

        left, workers = payloads, cfg.workers
        try:
            for attempt in range(POOL_RESTARTS + 1):
                left, crashed = _drain_pool(run_calibration_task, left, workers,
                                            queue, printer, _record)
                if not crashed:
                    break
                _crash_report("calibration", workers, len(left), cfg)
                if attempt == POOL_RESTARTS or not left:
                    break
                workers = max(1, workers // 2)
                print(f"     restart {attempt + 1}/{POOL_RESTARTS} with {workers} "
                      f"worker(s), {len(left)} cell(s) to go\n")
        except KeyboardInterrupt:
            print("\ncalibration interrupted; measured cells are cached and will be reused.")

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cached.to_dict(), fh, indent=1, default=float)
    total = sum(c.n_evals for c in cached.cells.values())
    print(f"calibration: {len(cached)} cell(s) measured, {failed} failed, "
          f"{total} circuits total -> {path}\n")
    return cached


def run_study(cfg: StudyConfig) -> dict:
    """Run the whole study.  Returns a small dictionary of counts."""
    out = cfg.out
    os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(out, "instances"), exist_ok=True)
    _check_config(out, cfg)

    instances = build_instances(cfg)
    meta = study_metadata(cfg, instances)
    write_metadata(os.path.join(out, "study.json"), meta)
    for (g, n), lst in sorted(instances.items()):
        save_dataset(os.path.join(out, "instances", f"{TAG[g]}_n{n}.json"), lst,
                     extra=dict(graph_type=g, n=n, seed=cfg.seed, er_p=cfg.er_p))

    rec_path = os.path.join(out, "records.jsonl")
    bs_path = os.path.join(out, "base_sets.jsonl")
    err_path = os.path.join(out, "errors.jsonl")
    done = _load_done(rec_path)

    tasks = enumerate_tasks(cfg)
    pending = [t for t in tasks if t.key not in done]
    print(f"siQAOA | {len(cfg.cells())} cells | {len(tasks)} tasks "
          f"({len(done)} already done, {len(pending)} to run) | {cfg.workers} workers "
          f"| backend {cfg.backend} | out {out}")
    _memory_report(cfg)
    if not pending:
        print("nothing to do.")
        return dict(total=len(tasks), done=len(done), ran=0, failed=0)

    # phase 1: measure each cell's endpoint scales on held-out instances
    calibration = run_calibration_phase(cfg, out)
    cal_payload = calibration.to_dict() if len(calibration) else None

    # seeds are derived from stable integers only, never from str hashes, so a
    # rerun in a fresh interpreter reproduces every draw exactly
    track_id = {"optimised": 0, "sampling": 1}
    type_id = {g: i for i, g in enumerate(sorted(TAG))}
    payloads = []
    for t in pending:
        inst = instances[(t.graph_type, t.n)][t.instance]
        payloads.append(dict(
            key=t.key, track=t.track, config=cfg.to_dict(), instance=inst.to_dict(),
            instance_index=t.instance,
            calibration=cal_payload if t.track == "sampling" else None,
            task_seed=int(np.random.SeedSequence(
                [cfg.seed, track_id[t.track], type_id[t.graph_type], t.n, t.instance]
            ).generate_state(1)[0] % (2**31 - 1)),
        ))

    import multiprocessing as mp
    manager = mp.Manager()
    queue = manager.Queue()
    printer = ProgressPrinter(queue, total=len(pending),
                              log_path=os.path.join(out, "progress.log"),
                              verbose=cfg.verbose, status_every=cfg.status_every)

    ran = failed = 0
    t_start = time.time()
    with printer, open(rec_path, "a", encoding="utf-8") as rec_fh, \
            open(bs_path, "a", encoding="utf-8") as bs_fh, \
            open(err_path, "a", encoding="utf-8") as err_fh:

        def _record(res):
            nonlocal ran, failed
            ran += 1
            if res["ok"]:
                for row in res["rows"]:
                    rec_fh.write(json.dumps(row) + "\n")
                if res.get("base_sets") is not None:
                    bs_fh.write(json.dumps(dict(
                        task_key=res["key"], graph_type=res["graph_type"],
                        n=res["n"], instance=res["instance_index"],
                        base_sets=res["base_sets"])) + "\n")
                rec_fh.flush()
            else:
                failed += 1
                err_fh.write(json.dumps(dict(task_key=res["key"], error=res["summary"],
                                             traceback=res.get("traceback", ""))) + "\n")
                err_fh.flush()
            printer.task_finished(res["key"], res["ok"], res["summary"])

        left, workers = payloads, cfg.workers
        try:
            for attempt in range(POOL_RESTARTS + 1):
                left, crashed = _drain_pool(run_task, left, workers, queue, printer, _record)
                if not crashed:
                    break
                _crash_report("benchmark", workers, len(left), cfg)
                if attempt == POOL_RESTARTS or not left:
                    break
                workers = max(1, workers // 2)
                print(f"     restart {attempt + 1}/{POOL_RESTARTS} with {workers} "
                      f"worker(s), {len(left)} task(s) to go\n")
            if left:
                print(f"\n{len(left)} task(s) never completed. Finished work is in "
                      f"records.jsonl; rerun the same command to resume.")
        except KeyboardInterrupt:
            printer.status()
            print("\ninterrupted; finished tasks are in records.jsonl -- rerun to resume.")

    print(f"\n{ran} task(s) in {time.time() - t_start:.1f}s, {failed} failed.")
    return dict(total=len(tasks), done=len(done) + ran - failed, ran=ran, failed=failed)
