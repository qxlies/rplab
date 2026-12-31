"""In-memory results shared between requests. Nothing here is ever written to disk."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass

from .errors import HelperTimeout, LLMError, PreparedMiss


class _Flight(threading.Event):
    """A computation in progress. Only its outcome is shared, never the owner's exception."""

    failure: type[LLMError] | None = None


class ResultCache:
    """Text per key, computed once even under concurrent callers; the oldest entries go first."""

    def __init__(self, limit: int = 2000):
        self.limit = limit
        self._data: OrderedDict[str, str] = OrderedDict()
        self._inflight: dict[str, _Flight] = {}
        self._lock = threading.Lock()

    def peek(self, key: str) -> bool:
        """Whether a value is cached or being computed."""
        with self._lock:
            return key in self._data or key in self._inflight

    def read(self, key: str) -> str | None:
        """The value if it is ready; never waits or starts a computation."""
        with self._lock:
            return self._data.get(key)

    def _put(self, key: str, value: str) -> None:
        self._data.pop(key, None)
        while len(self._data) >= self.limit:
            self._data.popitem(last=False)
        self._data[key] = value

    def offer(self, key: str, value: str) -> bool:
        """Publish a speculative value unless somebody already has one."""
        with self._lock:
            if not value.strip() or key in self._data or key in self._inflight:
                return False
            self._put(key, value)
            return True

    def get_or_compute(self, key: str, compute, job=None) -> tuple[str, bool]:
        """(value, came from the cache). compute=None only waits for somebody else's work."""
        joined = False
        while True:
            with self._lock:
                if job:
                    job.budget.remaining()
                if key in self._data:
                    if job:
                        job.source = "joined" if joined else "ready"
                    return self._data[key], True
                flight = self._inflight.get(key)
                owner = flight is None
                if owner:
                    if compute is None:
                        raise PreparedMiss("prepared result unavailable")
                    flight = self._inflight[key] = _Flight()
                if job:
                    job.source = "computed" if owner else "joined"
            if owner:
                return self._compute(key, flight, compute), False
            joined = True
            if not flight.wait(timeout=job.budget.remaining() if job else None):
                raise HelperTimeout()
            if flight.failure is HelperTimeout:
                raise HelperTimeout()
            if flight.failure:
                if compute is None:
                    raise PreparedMiss("prepared result unavailable")
                raise LLMError("shared helper failed")

    def precompute(self, key: str, compute, submit, name: str) -> bool:
        """Announce the computation before its worker starts, so a quick next request waits for it."""
        with self._lock:
            if key in self._data or key in self._inflight:
                return True
            flight = self._inflight[key] = _Flight()
        started = False
        try:
            started = submit(lambda: self._compute(key, flight, compute), name)
            return started
        finally:
            if not started:
                flight.failure = LLMError
                self._release(key, flight)

    def _compute(self, key: str, flight: _Flight, compute) -> str:
        try:
            value = compute()
            with self._lock:
                self._put(key, value)
            return value
        except HelperTimeout:
            flight.failure = HelperTimeout
            raise
        except BaseException:
            flight.failure = LLMError
            raise
        finally:
            self._release(key, flight)

    def _release(self, key: str, flight: _Flight) -> None:
        with self._lock:
            self._inflight.pop(key, None)
        flight.set()


class Hints:
    """Short-lived marks by digest: no text, no output."""

    def __init__(self, limit: int = 512, ttl: float = 600):
        self.limit, self.ttl = limit, ttl
        self._expires: OrderedDict[bytes, float] = OrderedDict()
        self._lock = threading.Lock()

    def _expire(self, now: float) -> None:
        while self._expires and next(iter(self._expires.values())) <= now:
            self._expires.popitem(last=False)

    def seen(self, key: bytes) -> bool:
        with self._lock:
            self._expire(time.monotonic())
            return key in self._expires

    def remember(self, key: bytes) -> None:
        with self._lock:
            now = time.monotonic()
            self._expire(now)
            if key and key not in self._expires:
                self._expires[key] = now + self.ttl
                if len(self._expires) > self.limit:
                    self._expires.popitem(last=False)


class RerollWindow:
    """Speculate on rerolls only after a second answer to the same request, one at a time."""

    def __init__(self, limit: int = 512, ttl: float = 900):
        self.limit, self.ttl = limit, ttl
        self._seen: OrderedDict[tuple, tuple[float, bool]] = OrderedDict()
        self._lock = threading.Lock()
        self._slot = threading.BoundedSemaphore(1)

    def schedule(self, key: tuple, submit, work) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._seen and next(iter(self._seen.values()))[0] <= now:
                self._seen.popitem(last=False)
            if key not in self._seen:
                if len(self._seen) >= self.limit:
                    self._seen.popitem(last=False)
                self._seen[key] = (now + self.ttl, False)
                return False
            expires, attempted = self._seen[key]
            if attempted or not self._slot.acquire(blocking=False):
                return False
            self._seen[key] = (expires, True)

        def run():
            try:
                work()
            finally:
                self._slot.release()

        if submit(run, "reroll"):
            return True
        self._slot.release()
        with self._lock:
            if self._seen.get(key) == (expires, True):
                self._seen[key] = (expires, False)
        return False


@dataclass(repr=False)
class _Plan:
    key: bytes
    state: bytes
    text: str
    expires: float = 0


class _Retry:
    """One request's exclusive claim. A late worker cannot revive a closed claim."""

    def __init__(self, owner: RetryPlans, previous: _Plan | None):
        self.owner = owner
        self.previous = previous
        self.offered: _Plan | None = None
        self.active = 1
        self.enabled = True
        self.published = False

    def _discard(self):
        self.enabled = False
        self.previous = self.offered = None

    @property
    def has_candidate(self) -> bool:
        with self.owner._changed:
            return self.previous is not None and time.monotonic() < self.previous.expires

    @property
    def offer_ttl(self) -> int:
        """A hint for the failing response, never a reservation or a commit."""
        with self.owner._changed:
            return int(self.owner.ttl) if self.enabled and self.offered and not self.published else 0

    def matches(self, key: bytes) -> bool:
        with self.owner._changed:
            return (self.previous is not None and self.previous.key == key
                    and time.monotonic() < self.previous.expires)

    def take(self, key: bytes, state: bytes) -> str:
        with self.owner._changed:
            previous, self.previous = self.previous, None
            if previous is None:
                return ""
            self.owner._changed.notify()
            if previous.key != key or previous.state != state or time.monotonic() >= previous.expires:
                return ""
            # A retry cannot seed a third request with the same sampled plan.
            self._discard()
            return previous.text

    def offer(self, key: bytes, state: bytes, plan: str):
        # Only digests and one record of bounded size fit here.
        if not (isinstance(key, bytes) and 0 < len(key) <= 64
                and isinstance(state, bytes) and len(state) <= 64
                and isinstance(plan, str) and len(plan) <= 60_000 and plan.strip()):
            return
        with self.owner._changed:
            if self.enabled and not self.published and self.offered is None:
                self.previous = None
                self.offered = _Plan(key, state, plan)
                self.owner._changed.notify()

    def publish(self):
        """Mark the current offer. Only a clean context exit can commit it."""
        with self.owner._changed:
            if self.enabled and not self.published:
                self.previous = None
                self.published = True
                if self.offered is not None:
                    self.offered.expires = time.monotonic() + self.owner.ttl


class RetryPlans:
    """At most one saved plan per user and model id, held only in this process."""

    def __init__(self, limit=128, ttl=90):
        self.limit, self.ttl = limit, ttl
        self._changed = threading.Condition()
        self._ready = OrderedDict()
        self._active = {}
        self._overflow = 0
        self._cleaning = False

    @contextmanager
    def request(self, user: str, model: str):
        """One request's claim on the saved plan, or None when it may not use one."""
        if not user or not model or self.limit <= 0 or self.ttl <= 0:
            yield None
            return

        scope = user, model
        with self._changed:
            claim = self._active.get(scope)
            if claim is not None:
                # Keep the conflict until every overlapping request has exited.
                claim.active += 1
                claim._discard()
                retry = None
            elif self._overflow or len(self._active) >= self.limit:
                # Bound active keys too. While untracked calls are in flight a
                # fresh claim might overlap one of them, so bypass the cache.
                self._overflow += 1
                self._ready.pop(scope, None)
                retry = None
            else:
                claim = retry = _Retry(self, self._ready.pop(scope, None))
                self._active[scope] = claim

        clean = False
        try:
            yield retry
            clean = True
        finally:
            with self._changed:
                if claim is None:
                    self._overflow -= 1
                else:
                    claim.active -= 1
                    if not claim.active:
                        del self._active[scope]
                    if clean and claim.published and claim.offered and claim.offered.expires > time.monotonic():
                        self._save(scope, claim.offered)
                    claim._discard()
                self._changed.notify()

    def _save(self, scope, plan):
        if not self._cleaning:
            try:
                threading.Thread(target=self._cleanup, name="rplab-retry-expiry", daemon=True).start()
            except RuntimeError:
                # A missing maintenance thread must never break a response.
                return
            self._cleaning = True
        self._ready[scope] = plan
        if len(self._ready) > self.limit:
            self._ready.popitem(last=False)

    def _cleanup(self):
        # One worker while any saved plans exist, including claims still
        # waiting for state. Drop their text on expiry even if traffic stops.
        with self._changed:
            while True:
                now = time.monotonic()
                for scope in list(self._ready):
                    if self._ready[scope].expires <= now:
                        del self._ready[scope]
                for claim in self._active.values():
                    if claim.previous and claim.previous.expires <= now:
                        claim.previous = None
                deadlines = [plan.expires for plan in self._ready.values()]
                deadlines.extend(c.previous.expires for c in self._active.values() if c.previous)
                if not deadlines:
                    self._cleaning = False
                    return
                self._changed.wait(min(deadlines) - now)
