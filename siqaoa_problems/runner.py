"""
runner.py -- the resumable process pool that executes a problem study.

Three phases, each resumable on its own:

    prepare       build every instance once, enumerate its 2^n ground truth,
                  verify its penalty weight, and record what it is.  Cheap
                  relative to the QAOA, and it fails a badly configured family
                  before any worker spends an hour on it.
    calibrate     measure the endpoint scales of every (cell, depth) on
                  instances the study never scores.
    benchmark     the tasks themselves, one per (track, cell, instance).

Instances are never serialised: a 2^n energy vector is megabytes and there are
thousands of them.  Each worker rebuilds its instance from the coordinates --
family, ensemble, mixer, size, index, seed and the generator options -- which is
a pure function of those, and checks the result against the SHA-1 the prepare
phase recorded.  A mismatch stops the task rather than silently benchmarking a
different problem than the one the run was planned with.

Progress, the pool draining, the JSON coercion and the resume scan are
``siqaoa.runner``'s, reused rather than reimplemented so the two benchmarks
behave identically when a worker dies.
"""
from __future__ import annotations

import json
import os
import time
import traceback
import zlib

import numpy as np

from .calibration import Calibration, CellCalibration, calibrate_cell, on_edge
from .paths import ensure_siqaoa
from .problem import build_instance
from .study import ProblemConfig, enumerate_tasks, expand_cells, study_metadata

ensure_siqaoa()

from siqaoa import runner as _runner                                # noqa: E402
from siqaoa.anchors import anchors_for                              # noqa: E402
from siqaoa.optimise import optimise_ladder                         # noqa: E402
from siqaoa.progress import Progress, ProgressPrinter, set_channel  # noqa: E402
from siqaoa.rules import build_rules                                # noqa: E402
from siqaoa.rules.base import Context                               # noqa: E402
from siqaoa.sampling import run_sampling                            # noqa: E402

__all__ = ["run_problem_study", "run_task", "prepare_task", "calibration_task"]

POOL_RESTARTS = 2


def _task_seed(cfg: ProblemConfig, track: str, family: str, ensemble: str,
               mixer: str, n: int, index: int) -> int:
    """A seed from stable integers only, so a rerun reproduces every draw.

    ``hash()`` of a string is salted per interpreter, so it can never appear
    here; crc32 is stable across processes and releases.
    """
    def h(s):
        return int(zlib.crc32(s.encode())) & 0x7FFFFFFF
    ss = np.random.SeedSequence([int(cfg.seed), 0 if track == "optimised" else 1,
                                 h(family), h(ensemble), h(mixer), int(n), int(index)])
    return int(ss.generate_state(1)[0] % (2**31 - 1))


# ============================================================================
#  Workers
# ============================================================================
def prepare_task(payload: dict) -> dict:
    """Build one instance and report what it is; no QAOA is run."""
    key = payload["key"]
    t0 = time.perf_counter()
    try:
        cfg = ProblemConfig.from_dict(payload["config"])
        inst = build_instance(payload["family"], payload["ensemble"], payload["n"],
                              payload["index"], cfg.seed, mixer=payload["mixer"],
                              penalty_factor=cfg.penalty_factor,
                              options=cfg.generator_options(), spin_terms=False)
        rec = inst.to_record()
        pen = inst.penalty
        return dict(key=key, ok=True, record=rec, seconds=time.perf_counter() - t0,
                    summary=(f"{inst.n} qubits, {int(inst.feasible.sum())} feasible, "
                             f"opt {inst.reported_opt:.4g}, "
                             f"lambda {pen['lam']:.4g}"
                             f"{'' if pen['verified'] else ' NOT VERIFIED'}"))
    except Exception as exc:
        return dict(key=key, ok=False, record=None, seconds=time.perf_counter() - t0,
                    summary=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())


def calibration_task(payload: dict) -> dict:
    """Measure one cell's endpoint scales.  Runs in a worker process."""
    key = payload["key"]
    t0 = time.perf_counter()
    try:
        if _runner._WORKER_QUEUE is not None:
            set_channel(_runner._WORKER_QUEUE, key)
        prog = Progress(key)
        cfg = ProblemConfig.from_dict(payload["config"])
        cal = calibrate_cell(payload["family"], payload["ensemble"], payload["mixer"],
                             payload["n"], payload["p"], cfg.calibration_spec(),
                             seed=cfg.seed, options=cfg.generator_options(),
                             penalty_factor=cfg.penalty_factor, backend=cfg.backend,
                             anchor=cfg.anchor, max_batch=cfg.max_batch, progress=prog)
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
    """Execute one benchmark task.  Runs in a worker process; never raises."""
    from .engine import ProblemEngine

    key = payload["key"]
    t0 = time.perf_counter()
    try:
        if _runner._WORKER_QUEUE is not None:
            set_channel(_runner._WORKER_QUEUE, key)
        prog = Progress(key)

        cfg = ProblemConfig.from_dict(payload["config"])
        inst = build_instance(payload["family"], payload["ensemble"], payload["n"],
                              payload["index"], cfg.seed, mixer=payload["mixer"],
                              penalty_factor=cfg.penalty_factor,
                              options=cfg.generator_options(),
                              expect_sha1=payload.get("energy_sha1"), spin_terms=False)
        track = payload["track"]
        calibration = (Calibration.from_dict(payload["calibration"])
                       if payload.get("calibration") else None)

        engine = ProblemEngine(inst, backend=cfg.backend, max_batch=cfg.max_batch,
                               shots=cfg.shots)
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
            # the adaptive sampler builds its row by hand from its own summary,
            # so it never passes through metrics_from_probs and arrives without
            # the feasibility columns.  Recompute them from its stored angles;
            # uncounted_probabilities restores the evaluation counter, so the
            # row's circuit accounting is unchanged.
            for r in rows:
                if (r.get("status") == "ok" and "p_feas" not in r
                        and r.get("gamma") and r.get("beta")):
                    pr = engine.uncounted_probabilities(r["gamma"], r["beta"])
                    r.update(engine.feasibility_metrics(pr))

        common = dict(task_key=key, track=track, graph_type=inst.graph_type,
                      class_key=inst.class_key, problem=inst.data.family,
                      ensemble=inst.data.ensemble, mixer=inst.mixer_key,
                      n=inst.n, instance=payload["index"], instance_name=inst.name,
                      c_max=inst.c_max, e_min=inst.e_min, sigma_E=inst.sigma_E,
                      weighted=inst.weighted, anchors=anchors.describe(), seed=seed,
                      reported_opt=inst.reported_opt,
                      penalty_lambda=inst.penalty["lam"],
                      penalty_verified=bool(inst.penalty["verified"]))
        for r in rows:
            r.update(common)

        ok_rows = [r for r in rows if r.get("status") == "ok"]
        best = max(ok_rows, key=lambda r: r["ar"], default=None)
        summary = (f"{len(rows)} row(s)" if best is None else
                   f"{len(rows)} rows; best AR {best['ar']:.4f} "
                   f"({best['method']} p={best['p']}); {engine.n_evaluations} circuits")
        return dict(key=key, ok=True, rows=_runner._jsonable(rows),
                    base_sets=_runner._jsonable(base_sets) if base_sets is not None else None,
                    instance_index=payload["index"], graph_type=inst.graph_type,
                    n=inst.n, track=track, n_evaluations=int(engine.n_evaluations),
                    seconds=time.perf_counter() - t0, summary=summary)
    except Exception as exc:
        return dict(key=key, ok=False, rows=[], base_sets=None,
                    seconds=time.perf_counter() - t0,
                    summary=f"{type(exc).__name__}: {exc}",
                    traceback=traceback.format_exc())


# ============================================================================
#  Parent
# ============================================================================
def _check_config(out: str, cfg: ProblemConfig) -> None:
    """Refuse to append to a run that was started with different settings."""
    path = os.path.join(out, "study.json")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        old = json.load(fh).get("config", {})
    new = cfg.to_dict()
    ignore = {"workers", "verbose", "status_every", "out", "max_batch", "backend"}
    defaults = ProblemConfig(families=cfg.families).to_dict()
    changed = []
    for k, v in new.items():
        if k in ignore:
            continue
        if k not in old:
            # a key added since the run started is fine as long as it is at its
            # default: the run's behaviour is then unchanged
            if v != defaults.get(k):
                changed.append(f"{k}: (absent) -> {v!r}")
            continue
        if old[k] != v:
            changed.append(f"{k}: {old[k]!r} -> {v!r}")
    if changed:
        raise SystemExit(
            f"{out} was created with different settings:\n  " + "\n  ".join(changed) +
            "\n\nFinished tasks in it were computed the old way, so appending would mix "
            "two studies. Use a new --out, or rerun with the original settings.")


def _prepare_phase(cfg: ProblemConfig, out: str, pending_keys: set) -> dict:
    """Build every instance once; returns ``{instance key: record}``."""
    path = os.path.join(out, "instances.jsonl")
    have = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    have[r["key"]] = r
    wanted = []
    for family, ensemble, mixer, n in expand_cells(cfg):
        for i in range(cfg.n_instances):
            key = f"{family}|{ensemble}|n{n}|i{i:03d}"
            full = f"{key}|{mixer}"
            if full in have:
                continue
            wanted.append(dict(key=full, family=family, ensemble=ensemble, mixer=mixer,
                               n=n, index=i, config=cfg.to_dict()))
    if not wanted:
        return have

    print(f"  prepare: building {len(wanted)} instance(s)")
    import multiprocessing as mp
    manager = mp.Manager()
    queue = manager.Queue()
    printer = ProgressPrinter(queue, total=len(wanted),
                              log_path=os.path.join(out, "progress.log"),
                              verbose=cfg.verbose, status_every=cfg.status_every)
    failures = []
    with printer, open(path, "a", encoding="utf-8") as fh:
        def _record(res):
            if res["ok"]:
                rec = dict(res["record"])
                rec["key"] = res["key"]
                have[res["key"]] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
            else:
                failures.append((res["key"], res["summary"]))
            printer.task_finished(res["key"], res["ok"], res["summary"])
        left, _ = _runner._drain_pool(prepare_task, wanted, cfg.workers, queue,
                                      printer, _record)
    if failures:
        raise SystemExit("could not build {} instance(s); the first few:\n  {}".format(
            len(failures), "\n  ".join(f"{k}: {s}" for k, s in failures[:5])))
    unverified = [r for r in have.values()
                  if not r.get("penalty", {}).get("verified", True)]
    if unverified:
        print(f"  ! {len(unverified)} instance(s) have an UNVERIFIED penalty weight: "
              "their penalised optimum is infeasible, so ar can exceed 1.\n"
              "    That is what --penalty-factor below 1 does; raise it to 1 to "
              "restore the guarantee.")
    return have


def _calibration_phase(cfg: ProblemConfig, out: str) -> Calibration:
    if not cfg.calibrate:
        return Calibration(fallback_gamma=tuple(cfg.prior_kappa_gamma_range),
                           fallback_beta=tuple(cfg.prior_kappa_beta_range))
    path = os.path.join(out, "calibration.jsonl")
    cells = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    c = CellCalibration.from_dict(json.loads(line))
                    cells[c.key] = c
    wanted = []
    for family, ensemble, mixer, n in expand_cells(cfg):
        for p in cfg.depths:
            key = f"{family}/{ensemble}[{mixer}]|{n}|{p}"
            if key in cells:
                continue
            wanted.append(dict(key=f"cal|{key}", family=family, ensemble=ensemble,
                               mixer=mixer, n=n, p=p, config=cfg.to_dict()))
    if wanted:
        print(f"  calibrate: {len(wanted)} cell(s) on {cfg.cal_instances} held-out "
              "instance(s) each")
        import multiprocessing as mp
        manager = mp.Manager()
        queue = manager.Queue()
        printer = ProgressPrinter(queue, total=len(wanted),
                                  log_path=os.path.join(out, "progress.log"),
                                  verbose=cfg.verbose, status_every=cfg.status_every)
        with printer, open(path, "a", encoding="utf-8") as fh:
            def _record(res):
                if res["ok"]:
                    c = CellCalibration.from_dict(res["cell"])
                    cells[c.key] = c
                    fh.write(json.dumps(res["cell"]) + "\n")
                    fh.flush()
                printer.task_finished(res["key"], res["ok"], res["summary"])
            _runner._drain_pool(calibration_task, wanted, cfg.workers, queue,
                                printer, _record)

    cal = Calibration(list(cells.values()),
                      fallback_gamma=tuple(cfg.prior_kappa_gamma_range),
                      fallback_beta=tuple(cfg.prior_kappa_beta_range))
    spec = cfg.calibration_spec()
    edges = [c for c in cells.values()
             if on_edge(c.kappa_gamma, spec.gamma_span, spec.grid[0])
             or on_edge(c.kappa_beta, spec.beta_span, spec.grid[1])]
    if edges:
        print(f"  ! {len(edges)} calibrated cell(s) landed on the edge of the scan box; "
              "their endpoint scales are probably outside it.\n"
              "    Widen --cal-gamma-span / --cal-beta-span and rerun into a new --out "
              "before trusting the Sampling track on those cells:")
        for c in sorted(edges, key=lambda c: c.key)[:8]:
            print(f"      {c.key}: kappa_gamma {c.kappa_gamma:.3f} "
                  f"(box {spec.gamma_span[0]}-{spec.gamma_span[1]}), "
                  f"kappa_beta {c.kappa_beta:.3f} "
                  f"(box {spec.beta_span[0]}-{spec.beta_span[1]})")
    with open(os.path.join(out, "calibration.json"), "w", encoding="utf-8") as fh:
        json.dump(cal.to_dict(), fh, indent=1)
    return cal


def _check_environment(cfg: ProblemConfig) -> None:
    """Fail once, clearly, rather than once per worker task.

    The Optimised track's optimiser is SciPy's COBYLA and the numba backend is
    optional.  Both are imported deep inside a worker, where a missing package
    surfaces as one ``ModuleNotFoundError`` per task in ``errors.jsonl`` and
    nothing on the console.
    """
    import importlib.util

    if "optimised" in cfg.tracks and importlib.util.find_spec("scipy") is None:
        raise SystemExit(
            "the Optimised track needs SciPy (its optimiser is scipy.optimize's "
            f"{cfg.optimizer}), which is not installed.\n"
            "Either install it (pip install scipy) or run the Sampling track alone "
            "with --tracks sampling.")
    if cfg.backend == "numba" and importlib.util.find_spec("numba") is None:
        raise SystemExit(
            "--backend numba needs numba, which is not installed. Use "
            "--backend numpy, or pip install numba.")


def run_problem_study(cfg: ProblemConfig) -> dict:
    """Run the whole study.  Returns a small dictionary of counts."""
    out = cfg.out
    os.makedirs(out, exist_ok=True)
    _check_environment(cfg)
    _check_config(out, cfg)

    meta = study_metadata(cfg)
    with open(os.path.join(out, "study.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=1)

    rec_path = os.path.join(out, "records.jsonl")
    bs_path = os.path.join(out, "base_sets.jsonl")
    err_path = os.path.join(out, "errors.jsonl")
    done = _runner._load_done(rec_path)

    tasks = enumerate_tasks(cfg)
    pending = [t for t in tasks if t.key not in done]
    cells = expand_cells(cfg)
    print(f"siQAOA problems | {len(cfg.families)} famil{'y' if len(cfg.families) == 1 else 'ies'} "
          f"| {len(cells)} cells | {len(tasks)} tasks "
          f"({len(done)} already done, {len(pending)} to run) | {cfg.workers} workers "
          f"| backend {cfg.backend} | out {out}")
    if not pending:
        print("nothing to do.")
        return dict(total=len(tasks), done=len(done), ran=0, failed=0)

    records = _prepare_phase(cfg, out, {t.key for t in pending})
    calibration = _calibration_phase(cfg, out)
    cal_payload = calibration.to_dict() if len(calibration) else None

    payloads = []
    for t in pending:
        rec = records.get(f"{t.family}|{t.ensemble}|n{t.n}|i{t.instance:03d}|{t.mixer}")
        payloads.append(dict(
            key=t.key, track=t.track, config=cfg.to_dict(), family=t.family,
            ensemble=t.ensemble, mixer=t.mixer, n=t.n, index=t.instance,
            energy_sha1=(rec or {}).get("energy_sha1"),
            calibration=cal_payload if t.track == "sampling" else None,
            task_seed=_task_seed(cfg, t.track, t.family, t.ensemble, t.mixer,
                                 t.n, t.instance)))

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
                left, crashed = _runner._drain_pool(run_task, left, workers, queue,
                                                    printer, _record)
                if not crashed:
                    break
                if attempt == POOL_RESTARTS or not left:
                    break
                workers = max(1, workers // 2)
                print(f"     restart {attempt + 1}/{POOL_RESTARTS} with {workers} "
                      f"worker(s), {len(left)} task(s) to go\n")
            if left:
                print(f"\n{len(left)} task(s) never completed. Finished work is in "
                      "records.jsonl; rerun the same command to resume.")
        except KeyboardInterrupt:
            printer.status()
            print("\ninterrupted; finished tasks are in records.jsonl -- rerun to resume.")

    print(f"\n{ran} task(s) in {time.time() - t_start:.1f}s, {failed} failed.")
    return dict(total=len(tasks), done=len(done) + ran - failed, ran=ran, failed=failed)
