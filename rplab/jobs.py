"""Helper calls running next to each other in worker threads, under one time budget."""

from __future__ import annotations

import threading
import time

from .client import HelperBudget
from .errors import HelperTimeout, LLMError, PreparedMiss
from .history import WindowShift
from .store import ResultCache


class Background:
    """Run fn in a daemon thread now; result() waits and returns its value or raises its error."""

    def __init__(self, fn, name: str):
        self.started = time.monotonic()
        self.finished: float | None = None
        self._done = threading.Event()
        self._value = None
        self._error: BaseException | None = None

        def run():
            try:
                self._value = fn()
            except BaseException as exc:  # noqa: BLE001 - raised again by result()
                self._error = exc
            finally:
                self.finished = time.monotonic()
                self._done.set()

        try:
            threading.Thread(target=run, name=name, daemon=True).start()
        except RuntimeError:
            self._error = LLMError("no worker thread available")
            self.finished = time.monotonic()
            self._done.set()

    def wait(self, timeout: float) -> bool:
        return self._done.wait(timeout)

    def result(self):
        self._done.wait()
        if self._error is not None:
            raise self._error
        return self._value


class HelperJob(Background):
    """One helper of one request.

    collect() adds to the trace: <role>_wait_ms (from start to the result or cutoff),
    <role>_queue_ms (the part spent waiting for a free slot), <role>_source (ready, joined or
    computed) and <role>_stop (ok, error, timeout). No text goes into the trace.
    """

    def __init__(self, role: str, deadline: float | None, compute, cache: ResultCache | None = None, key: str = "",
                 *, join_key: str = "", shift: WindowShift | None = None,
                 wait_for_slot: threading.Event | None = None, signal_slot: threading.Event | None = None):
        self.role = role
        self.budget = HelperBudget(deadline, shared=cache is not None, wait_for_slot=wait_for_slot,
                                   signal_slot=signal_slot)
        self.source = ""
        self.details: dict = {}

        def invoke():
            self.budget.remaining()
            return compute(self.details)

        def work():
            with self.budget.activate():
                if cache is None:
                    return invoke(), False
                if join_key:
                    # A value found through the chat's lineage is read-only: only the exact
                    # history may own new work.
                    try:
                        value, cached = cache.get_or_compute(join_key, None, self)
                        return (shift.rebase(value) if shift else value), cached
                    except PreparedMiss:
                        if compute is None:
                            raise
                        self.source = ""
                return cache.get_or_compute(key, invoke, self)

        super().__init__(work, name=f"rplab-{role}")
        if self._error is not None and signal_slot is not None:
            signal_slot.set()

    def collect(self, trace: dict) -> tuple[str, bool]:
        """Only a result finished within the budget counts, even if we come for it later."""
        deadline, stop = self.budget.deadline, "error"
        try:
            if deadline is not None and (not self.wait(max(0.0, deadline - time.monotonic()))
                                         or self.finished > deadline):
                raise HelperTimeout()
            value = self.result()
            stop = "ok"
            return value
        except HelperTimeout:
            stop = "timeout"
            raise
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"helper failed: {type(exc).__name__}") from exc
        finally:
            if stop != "timeout":
                trace.update(self.details)
            end = self.finished or time.monotonic()
            if deadline is not None:
                end = min(end, deadline)
            queued_at = self.budget.queued_at
            queued = min(end, self.budget.acquired_at or end) - queued_at if queued_at is not None else 0
            trace[self.role + "_queue_ms"] = max(0, int(queued * 1000))
            trace[self.role + "_wait_ms"] = max(0, int((end - self.started) * 1000))
            trace[self.role + "_stop"] = stop
            if self.source:
                trace[self.role + "_source"] = self.source
