"""
progress.py -- progress events from the workers to one printer in the parent.

Workers never print.  They push ``(kind, task_key, text, timestamp)`` onto a
multiprocessing queue and a single listener thread in the parent formats the
lines, so nothing interleaves however many workers are running.  The same lines
are written at full detail to ``progress.log``, which can be tailed from another
terminal while a long study runs.

    kind        printed at   meaning
    ----------  -----------  ---------------------------------------------------
    start       verbose>=1   a task has been picked up by a worker
    stage       verbose>=1   a step inside a task (a depth, an optimiser start,
                             an expansion round)
    result      verbose>=1   a finished depth, with its score and its cost
    heartbeat   verbose>=2   a sign of life from inside a long inner loop
    done/fail   always       the task finished, with the running count and an ETA
    status      verbose>=1   a periodic block: counts, ETA, and what every worker
                             is doing right now
"""
from __future__ import annotations

import os
import sys
import threading
import time

__all__ = ["Progress", "ProgressPrinter", "set_channel", "progress"]

_QUEUE = None
_KEY = None
_HEARTBEAT_MIN = 15.0


def set_channel(queue, key: str, heartbeat: float = 15.0) -> None:
    """Called in a worker process to bind the queue and the current task key."""
    global _QUEUE, _KEY, _HEARTBEAT_MIN
    _QUEUE, _KEY, _HEARTBEAT_MIN = queue, key, float(heartbeat)


class Progress:
    """The worker-side handle.  Silent when no channel is bound."""

    def __init__(self, key: str | None = None):
        self.key = key
        self._last_hb = 0.0

    def _emit(self, kind: str, text: str) -> None:
        if _QUEUE is None:
            return
        try:
            _QUEUE.put((kind, self.key or _KEY, str(text), time.time()), block=False)
        except Exception:                                    # a full or closed queue never fails a task
            pass

    def start(self, text: str) -> None:
        self._emit("start", text)

    def stage(self, text: str) -> None:
        self._emit("stage", text)

    def result(self, text: str) -> None:
        self._emit("result", text)

    def heartbeat(self, text: str) -> None:
        now = time.time()
        if now - self._last_hb < _HEARTBEAT_MIN:
            return
        self._last_hb = now
        self._emit("heartbeat", text)


#: a module-level handle for code that has no Progress instance to hand
progress = Progress()


def _hms(seconds: float) -> str:
    if seconds != seconds or seconds in (float("inf"), float("-inf")):
        return "--"
    seconds = int(max(0, seconds))
    h, r = divmod(seconds, 3600)
    m, s = divmod(r, 60)
    if h:
        return f"{h}h{m:02d}m"
    if m:
        return f"{m}m{s:02d}s"
    return f"{s}s"


class ProgressPrinter:
    """The parent-side listener: formats events, tracks workers, writes the log."""

    def __init__(self, queue, total: int, log_path: str | None = None,
                 verbose: int = 1, status_every: float = 60.0):
        self.q = queue
        self.total = int(total)
        self.verbose = int(verbose)
        self.status_every = float(status_every)
        self.t0 = time.time()
        self.done = 0
        self.failed = 0
        self.running: dict[str, dict] = {}
        self.durations: dict[str, list] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._log = None
        if log_path:
            os.makedirs(os.path.dirname(os.path.abspath(log_path)) or ".", exist_ok=True)
            self._log = open(log_path, "a", encoding="utf-8", buffering=1)

    # ------------------------------------------------------------- output
    def _write(self, line: str, level: int = 1) -> None:
        stamp = time.strftime("%H:%M:%S")
        text = f"{stamp} {line}"
        if self._log is not None:
            self._log.write(text + "\n")
        if self.verbose >= level:
            sys.stdout.write(text + "\n")
            sys.stdout.flush()

    # ----------------------------------------------------------- lifecycle
    def start(self) -> "ProgressPrinter":
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
        return False

    # ---------------------------------------------- parent-side task events
    def task_started(self, key: str, text: str = "") -> None:
        with self._lock:
            self.running[key] = dict(t0=time.time(), stage=text, hb="", kind=key.split("|")[0])
        self._write(f"START {key}  {text}".rstrip())

    def task_finished(self, key: str, ok: bool, summary: str = "") -> None:
        with self._lock:
            info = self.running.pop(key, None)
            dt = time.time() - info["t0"] if info else float("nan")
            self.done += 1
            if not ok:
                self.failed += 1
            self.durations.setdefault(self._bucket(key), []).append(dt)
            frac = self.done / max(self.total, 1)
            elapsed = time.time() - self.t0
            eta = elapsed * (1 - frac) / frac if frac > 0 else float("nan")
        tag = "DONE " if ok else "FAIL "
        self._write(f"{tag} [{self.done}/{self.total} {100 * frac:.1f}%] {key} "
                    f"in {_hms(dt)}: {summary} | elapsed {_hms(elapsed)}, ETA {_hms(eta)}", level=0)

    @staticmethod
    def _bucket(key: str) -> str:
        return key.split("|")[0]

    def status(self) -> None:
        with self._lock:
            elapsed = time.time() - self.t0
            frac = self.done / max(self.total, 1)
            eta = elapsed * (1 - frac) / frac if frac > 0 else float("nan")
            lines = [f"--- status | elapsed {_hms(elapsed)} | {self.done}/{self.total} done "
                     f"({100 * frac:.1f}%), {self.failed} failed, {len(self.running)} running "
                     f"| ETA {_hms(eta)}"]
            for key, info in sorted(self.running.items()):
                age = time.time() - info["t0"]
                extra = f" | {info['hb']}" if info["hb"] else ""
                lines.append(f"      {key} [{_hms(age)}]: {info['stage']}{extra}")
        self._write("\n".join(lines))

    # ----------------------------------------------------------- the loop
    def _loop(self) -> None:
        import queue as _q
        last_status = time.time()
        while not self._stop.is_set():
            try:
                kind, key, text, _ = self.q.get(timeout=0.25)
            except (_q.Empty, EOFError, OSError):
                kind = None
            except Exception:
                kind = None
            if kind is not None:
                with self._lock:
                    info = self.running.get(key)
                    if info is not None:
                        if kind == "heartbeat":
                            info["hb"] = text
                        else:
                            info["stage"] = text
                if kind == "result":
                    self._write(f"  => {key}  {text}")
                elif kind == "stage":
                    self._write(f"  .. {key}  {text}")
                elif kind == "heartbeat":
                    self._write(f"  hb {key}  {text}", level=2)
            if self.status_every > 0 and time.time() - last_status >= self.status_every:
                last_status = time.time()
                self.status()
