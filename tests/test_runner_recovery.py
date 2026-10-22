"""
The runner must survive a worker that dies without raising.

A worker killed by the OS, which is what an out-of-memory kill looks like,
takes the whole pool down and reaches the parent as BrokenProcessPool with no
traceback. Before this was handled, one such death threw away every result of
the run. These tests inject a death and check that the pool is rebuilt and the
remaining work completes.
"""
from __future__ import annotations

import os

from siqaoa.runner import _drain_pool


class _Printer:
    """The two methods _drain_pool calls on a progress printer."""

    def __init__(self):
        self.started, self.finished = [], []

    def task_started(self, key):
        self.started.append(key)

    def task_finished(self, key, ok, summary):
        self.finished.append(key)


def _task(payload):
    """Return the key, or die hard if asked to."""
    if payload.get("die"):
        os._exit(1)                     # no exception, no traceback, like SIGKILL
    return dict(key=payload["key"], ok=True, summary="ok")


def test_pool_death_is_reported_and_the_rest_is_retried():
    payloads = [dict(key=f"t{i}", die=(i == 3)) for i in range(8)]
    printer = _Printer()
    got = []

    left, crashed = _drain_pool(_task, payloads, 2, None, printer, got.append)
    assert crashed, "a worker exiting without raising must be reported as a crash"
    assert any(pl["key"] == "t3" for pl in left), "the killing task must be retried"

    # the caller's retry: drop the task that kills, rerun the rest
    retry = [pl for pl in left if not pl["die"]]
    left2, crashed2 = _drain_pool(_task, retry, 1, None, printer, got.append)
    assert not crashed2
    assert left2 == []
    assert {r["key"] for r in got} == {f"t{i}" for i in range(8)} - {"t3"}


def test_clean_pool_returns_nothing_unfinished():
    payloads = [dict(key=f"t{i}", die=False) for i in range(6)]
    printer = _Printer()
    got = []
    left, crashed = _drain_pool(_task, payloads, 3, None, printer, got.append)
    assert not crashed
    assert left == []
    assert len(got) == 6
    assert len(printer.started) == 6
