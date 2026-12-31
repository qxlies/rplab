"""Calls to OpenAI-compatible chat completion APIs, streamed, with retries and fallback models."""

from __future__ import annotations

import http.client
import json
import logging
import re
import threading
import time
import urllib.error
import urllib.request
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

from . import __version__
from . import textutil as T
from .config import Config, ModelRef, Provider, Role
from .errors import HelperTimeout, LLMError, RateLimited, Refused, Stalled, error_kind, retryable

log = logging.getLogger("rplab.client")

HELPER_ATTEMPTS = 3
BACKGROUND_ATTEMPTS = 5
_REFUSAL_TEXT = re.compile(
    r"^\s*(i\s*(?:am|'m)\s*sorry|sorry,|i\s*can(?:'|no)t\s*(?:help|assist|comply|provide|do that)|"
    r"i\s*(?:won't|will not)\s*(?:help|assist|provide)|as an ai)", re.I)


@dataclass
class HelperBudget:
    """How long one helper may take. Set per worker thread, never for the writer."""

    deadline: float | None
    shared: bool = False  # others may wait for this result: do not cut its connection at our deadline
    wait_for_slot: threading.Event | None = None
    signal_slot: threading.Event | None = None
    queued_at: float | None = None
    acquired_at: float | None = None
    dispatched: bool = False

    def remaining(self, delay: float = 0) -> float | None:
        if self.deadline is None:
            return None
        left = self.deadline - time.monotonic()
        if left <= delay:
            raise HelperTimeout()
        return left

    @contextmanager
    def activate(self):
        token = _budget.set(self)
        try:
            yield
        finally:
            if self.signal_slot is not None:
                self.signal_slot.set()  # an early failure must not leave the sibling waiting
            _budget.reset(token)


_budget: ContextVar[HelperBudget | None] = ContextVar("budget", default=None)


def _connection_left() -> float | None:
    budget = _budget.get()
    return budget.remaining() if budget is not None and not budget.shared else None


@dataclass
class Result:
    text: str
    reasoning: str = ""
    finish_reason: str = ""
    model: str = ""
    fallback: bool = False
    usage: dict = field(default_factory=dict)
    latency_ms: int = 0


# ------------------------------------------------------------------ response parsing

def delta_text(content) -> str:
    """Visible text of message or delta content, which may be a string, one part or a list of parts."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    if not isinstance(content, list):
        return ""
    # A thought may have the same shape as public text.
    visible = [p for p in content if not (isinstance(p, dict) and p.get("thought") is True)]
    return T.content_text(visible, image_placeholder=False)


def _finish(value) -> str:
    return value.strip().lower() if isinstance(value, str) else ""


def _merge_finish(previous: str, reason: str) -> str:
    """A trailing generic stop cannot undo a truncation or a content filter."""
    if reason == "content_filter" or previous in ("", "stop"):
        return reason or previous
    return previous


def upstream_error(error) -> str:
    """The error object of a response body as "HTTP nnn: message" when a status can be told."""
    if not isinstance(error, dict):
        return str(error)[:500]
    message = str(error.get("message") or "")[:500]
    code = error.get("code")
    status = code if isinstance(code, int) and 400 <= code <= 599 else error.get("status")
    if isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599:
        return f"HTTP {status}: {message}"
    kind = str(error.get("type") or "")
    label = f"{kind} {code or ''}".strip()
    if kind in ("rate_limit_error", "server_error", "overloaded_error", "api_error"):
        return f"unavailable: {label}: {message}"
    if kind in ("permission_error", "authentication_error", "not_found_error"):
        return f"HTTP 404: {label}: {message}"
    if kind == "invalid_request_error":
        return f"HTTP 400: {label}: {message}"
    return f"{label}: {message}".strip(": ")


def _retry_after(headers) -> float:
    value = (headers.get("Retry-After") or "").strip() if headers else ""
    if value.isascii() and value.isdecimal():
        return float(value[:9])
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError, IndexError):
        return 0.0
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def _set_read_timeout(resp, seconds: float) -> None:
    try:
        resp.fp.raw._sock.settimeout(seconds)
    except AttributeError:
        pass


def _sse_events(resp, start: tuple[float, float] | None, timeout: float):
    """JSON objects of an event stream. `start` = (seconds, deadline) for the first one."""
    pending: list[str] = []
    lines = iter(resp)

    def decode(data: str):
        value = json.loads(data)
        if not isinstance(value, dict):
            raise LLMError("response stream interrupted: invalid event")
        return value

    while True:
        limits = [timeout]
        left = _connection_left()
        if left is not None:
            limits.append(left)
        if start:
            waiting = start[1] - time.monotonic()
            if waiting <= 0:
                raise Stalled(start[0])
            limits.append(waiting)
        _set_read_timeout(resp, min(limits))
        try:
            raw = next(lines, None)
        except TimeoutError:
            _connection_left()
            if start:
                raise Stalled(start[0]) from None
            raise
        if raw is None:
            break
        line = raw.decode("utf-8", "replace").strip()
        if line.startswith("data:"):
            data = line[5:].strip()
            if data == "[DONE]":
                yield data
                return
            pending.append(data)
            try:
                event = decode("\n".join(pending))
            except ValueError:
                continue  # an object may span several data lines
            pending.clear()
        elif not line and pending:
            raise LLMError("response stream interrupted: invalid JSON")
        else:
            continue
        start = None
        yield event
    if pending:
        raise LLMError("response stream interrupted: invalid JSON")


def _chunks(events):
    """Pass on well-formed chunks and insist on a terminal marker: a cut stream is not a reply."""
    finished = False
    try:
        for event in events:
            if event == "[DONE]":
                return
            if event.get("error"):
                raise LLMError(upstream_error(event["error"]))
            choices = event.get("choices") or []
            if not isinstance(choices, list) or not all(isinstance(c, dict) for c in choices):
                raise LLMError("response stream interrupted: invalid choices")
            finished = finished or any(_finish(c.get("finish_reason")) for c in choices)
            yield event
    except (OSError, http.client.HTTPException) as exc:
        if finished:
            return  # only the optional usage was lost
        raise LLMError("response stream ended unexpectedly") from exc
    if not finished:
        raise LLMError("response stream ended unexpectedly")


def _events(chunks):
    """("reasoning" | "content", text) deltas, then ("done", {finish_reason, usage})."""
    finish, usage, refused = "", {}, False
    for chunk in chunks:
        if isinstance(chunk.get("usage"), dict):
            usage = chunk["usage"]
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, dict):
                raise LLMError("response stream interrupted: invalid delta")
            refused = refused or bool(delta.get("refusal"))
            reasoning = delta.get("reasoning_content") or delta.get("reasoning")
            if isinstance(reasoning, str) and reasoning:
                yield "reasoning", reasoning
            text = delta_text(delta.get("content"))
            if text:
                yield "content", text
            finish = _merge_finish(finish, _finish(choice.get("finish_reason")))
    yield "done", {"finish_reason": "content_filter" if refused else finish or "stop", "usage": usage}


# ------------------------------------------------------------------ parameter adaptation

def adapt(body: dict, error: str, fallback_caps: dict | None = None) -> dict | None:
    """The body adjusted after a 400 that rejects one of its settings, or None.

    Providers differ in what they accept. A value is replaced by the closest accepted one
    first, then dropped. fallback_caps holds the client's own token caps, used when the
    extended cap is above the model's limit.
    """
    if not error.startswith(("HTTP 400", "HTTP 422")) or error_kind(error) == "content":
        return None
    text = error.lower()
    if re.search(r"context.?(?:length|window)|too many (?:input )?tokens", text):
        return None
    for key in ("max_completion_tokens", "max_tokens"):
        if key in body and re.search(rf"\b{key}\b|output tokens", text):
            other = "max_completion_tokens" if key == "max_tokens" else "max_tokens"
            if key == "max_tokens" and other in text and other not in body:
                changed = {k: v for k, v in body.items() if k != key}
                return {**changed, other: body[key]}
            cap = (fallback_caps or {}).get(key)
            if cap is not None and cap < body[key]:
                return {**body, key: cap}
            return {k: v for k, v in body.items() if k != key} if fallback_caps is None else None
    if "reasoning_effort" in body and re.search(r"reasoning|effort", text):
        if body["reasoning_effort"] == "minimal":
            return {**body, "reasoning_effort": "low"}
        if body["reasoning_effort"] in ("xhigh", "max"):
            return {**body, "reasoning_effort": "high"}
        return {k: v for k, v in body.items() if k != "reasoning_effort"}
    if not re.search(r"support|unknown|unrecogni[sz]ed|unexpected|extra|not permitted|invalid param", text):
        return None  # an unsuitable value is the user's to fix
    for key in ("response_format", "verbosity", "reasoning", "include_reasoning", "thinking",
                "top_a", "min_p", "top_k", "typical_p", "tfs", "repetition_penalty", "logit_bias", "seed",
                "frequency_penalty", "presence_penalty", "top_p", "temperature"):
        if key in body and re.search(rf"\b{key}\b", text):
            return {k: v for k, v in body.items() if k != key}
    return None


class Client:
    """One instance per process. It owns the concurrency limits."""

    def __init__(self, config: Config):
        self.config = config
        total = config.server.max_concurrency
        self._slots = threading.BoundedSemaphore(total)
        # Helpers can never take the last slot: a writer always finds one.
        self._helper_slots = threading.BoundedSemaphore(total - 1)
        # Work for a future turn leaves room for the helpers of current requests.
        self.precompute_slots = threading.BoundedSemaphore(max(1, total // 2))
        self._background = threading.BoundedSemaphore(max(1, total // 4))
        # Settings a model has rejected before. The second key tells the helpers' own settings
        # from what applies to every call: a client's setting is never dropped for good.
        self._dropped: dict[tuple[ModelRef, bool], set[str]] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- writer

    def stream(self, ref: ModelRef, messages: list[dict], params: dict):
        """One attempt at a streamed reply: deltas, then "done". The caller owns the retries."""
        with self._slots:
            yield from self._request(ref, {**params, "messages": messages})

    # ---------------------------------------------------------------- helpers

    def complete(self, role: Role, messages: list[dict], *, background: bool = False,
                 json_mode: bool = False) -> Result:
        """Run a helper call: its model first, then its fallbacks."""
        refs = [role.ref, *role.fallbacks]
        last: LLMError | None = None
        with self._helper_slot(background):
            for i, ref in enumerate(refs):
                try:
                    res = self._helper_call(ref, role, messages, background, json_mode)
                    res.fallback = i > 0
                    return res
                except HelperTimeout:
                    raise
                except LLMError as exc:
                    last = exc
                    log.info("%s: %s failed (%s)", role.name, ref.model, error_kind(str(exc)))
        raise last or LLMError("no model available")

    def complete_json(self, role: Role, messages: list[dict], *, required: tuple[str, ...] = (),
                      background: bool = False) -> dict:
        """A completion that must be a JSON object, with one round to correct it."""
        res = self.complete(role, messages, background=background, json_mode=True)
        try:
            return _validated(res.text, required)
        except ValueError as exc:
            repair = messages + [
                {"role": "assistant", "content": res.text[:20000]},
                {"role": "user", "content": f"Your previous output was not valid for the required format ({exc}). "
                                            "Return ONLY the corrected JSON object, no prose, no code fences."}]
            res = self.complete(role, repair, background=background, json_mode=True)
            return _validated(res.text, required)

    @contextmanager
    def _helper_slot(self, background: bool):
        budget = _budget.get()
        if budget is not None:
            budget.queued_at = time.monotonic()
            if budget.wait_for_slot is not None and not budget.wait_for_slot.wait(budget.remaining()):
                raise HelperTimeout()
        with ExitStack() as held:
            for slot in ((self._background,) if background else (self._helper_slots, self._slots)):
                left = budget.remaining() if budget else None
                if not slot.acquire(timeout=left):
                    raise HelperTimeout()
                held.callback(slot.release)
            if budget is not None:
                budget.acquired_at = time.monotonic()
                if budget.signal_slot is not None:
                    budget.signal_slot.set()
            yield

    def _helper_call(self, ref: ModelRef, role: Role, messages: list[dict], background: bool,
                     json_mode: bool) -> Result:
        body = {"messages": messages, "max_tokens": role.max_tokens}
        if role.effort and "reasoning" not in role.params:
            body["reasoning_effort"] = role.effort
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        body.update(role.params)
        started = time.monotonic()
        attempts = BACKGROUND_ATTEMPTS if background else HELPER_ATTEMPTS
        attempt, lowered = 0, False
        while True:
            budget = _budget.get()
            if budget is not None:
                budget.remaining()
                budget.dispatched = True
            try:
                res = self._collect(ref, body)
            except RateLimited:
                raise
            except LLMError as exc:
                if isinstance(exc, HelperTimeout):
                    raise
                error = str(exc)
                changed = adapt(body, error)
                if changed is not None:
                    self._remember_dropped(ref, body, changed)
                    body = changed
                    continue
                if error_kind(error) == "content":
                    raise Refused("content_filter") from None
                attempt += 1
                if attempt >= attempts or not retryable(error):
                    raise
                self._pause(min(3 * attempt, 10) if not background else min(10 * attempt, 60))
                continue
            res.model, res.latency_ms = ref.model, int((time.monotonic() - started) * 1000)
            visible = T.has_visible_text(res.text)
            if (res.finish_reason == "length" and not visible and not lowered
                    and body.get("reasoning_effort") in ("medium", "high", "xhigh", "max")):
                # It thought until the cap and never answered. Ask once more with less thinking.
                body, lowered = {**body, "reasoning_effort": "low"}, True
                continue
            if res.finish_reason == "content_filter":
                raise Refused("content_filter")
            if not visible and res.finish_reason == "stop":
                raise Refused("empty reply", empty=True)
            if len(res.text) < 600 and _REFUSAL_TEXT.search(res.text) and "{" not in res.text:
                raise Refused("refusal text")
            return res

    @staticmethod
    def _pause(seconds: float) -> None:
        budget = _budget.get()
        if budget is not None:
            budget.remaining(seconds)
        time.sleep(seconds)

    def _remember_dropped(self, ref: ModelRef, before: dict, after: dict) -> None:
        with self._lock:
            self._dropped.setdefault((ref, True), set()).update(set(before) - set(after))

    def _collect(self, ref: ModelRef, body: dict) -> Result:
        text, reasoning, end = [], [], {}
        for kind, value in self._request(ref, body, helper=True):
            if kind == "content":
                text.append(value)
            elif kind == "reasoning":
                reasoning.append(value)
            else:
                end = value
        return Result(text="".join(text), reasoning="".join(reasoning), finish_reason=end.get("finish_reason", ""),
                      usage=end.get("usage") or {})

    # ---------------------------------------------------------------- transport

    def _request(self, ref: ModelRef, fields: dict, *, helper: bool = False):
        provider: Provider = self.config.providers[ref.provider]
        unary = ref.model in provider.unary_models
        with self._lock:
            dropped = set(self._dropped.get((ref, False), ()))
            if helper:
                dropped |= self._dropped.get((ref, True), set())
        body = {k: v for k, v in fields.items() if k not in dropped}
        body.update(model=ref.model, stream=not unary)
        if not unary and provider.stream_usage and "stream_options" not in dropped:
            body["stream_options"] = {"include_usage": True}
        headers = {"Content-Type": "application/json", "User-Agent": f"rplab/{__version__}",
                   "Accept": "application/json" if unary else "text/event-stream", **provider.headers}
        if provider.api_key:
            headers.setdefault("Authorization", f"Bearer {provider.api_key}")
        request = urllib.request.Request(provider.base_url + "/chat/completions", method="POST", headers=headers,
                                         data=json.dumps(body).encode("utf-8", "surrogatepass"))
        left = _connection_left()
        timeout = provider.timeout_s if left is None else min(provider.timeout_s, left)
        start = None
        if not unary and 0 < provider.first_byte_s < timeout:
            start = (provider.first_byte_s, time.monotonic() + provider.first_byte_s)
        try:
            resp = urllib.request.urlopen(request, timeout=start[0] if start else timeout)
        except urllib.error.HTTPError as exc:
            raise self._http_error(ref, exc) from None
        except (OSError, http.client.HTTPException) as exc:
            if isinstance(getattr(exc, "reason", exc), TimeoutError):
                _connection_left()
                if start:
                    raise Stalled(start[0]) from None
            raise LLMError("connection to the provider failed") from exc
        with resp:
            if unary or "application/json" in (resp.headers.get("Content-Type") or ""):
                yield from _events(iter([self._read_json(resp)]))
            else:
                yield from _events(_chunks(_sse_events(resp, start, timeout)))

    def _http_error(self, ref: ModelRef, exc: urllib.error.HTTPError) -> LLMError:
        with exc:
            wait = _retry_after(exc.headers) if exc.code == 429 else 0
            try:
                text = exc.read(8000).decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                text = ""
        if wait > 10:
            return RateLimited()
        try:
            data = json.loads(text)
            error = data.get("error", data) if isinstance(data, dict) else data
            detail = str(error.get("message") or error) if isinstance(error, dict) else str(error)
        except (ValueError, RecursionError):
            detail = text
        error = f"HTTP {exc.code}: {detail[:500]}"
        if exc.code in (400, 422) and "stream_options" in error:
            with self._lock:
                # The next attempt goes out without it.
                self._dropped.setdefault((ref, False), set()).add("stream_options")
            return LLMError("unavailable: try again without stream_options")
        return LLMError(error)

    @staticmethod
    def _read_json(resp) -> dict:
        try:
            data = json.loads(resp.read().decode("utf-8"))
        except (OSError, ValueError, http.client.HTTPException, RecursionError):
            raise LLMError("response interrupted: invalid JSON") from None
        if isinstance(data, dict) and data.get("error"):
            raise LLMError(upstream_error(data["error"]))
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not all(isinstance(c, dict) for c in choices):
            raise LLMError("response interrupted: invalid completion")
        return data

    # ---------------------------------------------------------------- diagnostics

    def ping(self, ref: ModelRef) -> str:
        """Ask for one word. Returns "" when the model answered, else what went wrong."""
        try:
            self._collect(ref, {"messages": [{"role": "user", "content": "Reply with the word OK."}],
                                "max_tokens": 2000})
        except LLMError as exc:
            return str(exc)
        return ""


def _validated(text: str, required: tuple[str, ...]) -> dict:
    value = T.parse_json_object(text)
    missing = [k for k in required if k not in value]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    return value
