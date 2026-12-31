"""The OpenAI-compatible HTTP endpoint in front of the pipeline."""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import queue
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .config import Config, ConfigError, ModelRef, Profile, apply_profile
from .errors import LLMError, error_kind, status_of
from .messages import parse_request
from .pipeline import Pipeline
from .store import RetryPlans

log = logging.getLogger("rplab.server")

PRESET_HEADER = "X-RPLab-Preset"
MAX_PRESET_BYTES = 16 * 1024
# What a client may change per request. Providers, prompts and server limits stay with the operator.
REQUEST_KEYS = {"writer", "defaults", "set", "roles", "plan_note", "wishes", "reserve", "pipeline"}
REQUEST_PIPELINE = {"planner", "scene_summary", "cold_planner", "helper_budget_s", "checks", "concise_over_chars",
                    "opening_exchanges", "ledger"}
REQUEST_ROLE = {"model", "effort", "params", "style"}


class BadRequest(ValueError):
    def __init__(self, message: str, code: int = 400):
        super().__init__(message)
        self.code = code


# ------------------------------------------------------------------ which model and settings

def request_preset(header: str | None, body: dict) -> dict | None:
    """Per-request settings: a base64url JSON header, or an "rplab" object in the body."""
    value = body.pop("rplab", None)
    if header:
        text = header.strip().rstrip("=")
        try:
            raw = base64.b64decode(text + "=" * (-len(text) % 4), altchars=b"-_", validate=True)
            if len(raw) > MAX_PRESET_BYTES:
                raise BadRequest(f"{PRESET_HEADER} is too large")
            value = json.loads(raw)
        except (binascii.Error, ValueError) as exc:
            if isinstance(exc, BadRequest):
                raise
            raise BadRequest(f"{PRESET_HEADER} must be base64url-encoded JSON") from None
    if value is None:
        return None
    if not isinstance(value, dict):
        raise BadRequest("the rplab settings must be an object")
    if len(json.dumps(value)) > MAX_PRESET_BYTES:
        raise BadRequest("the rplab settings are too large")
    return value


def _limit(path: str, table, allowed: set[str]) -> None:
    if not isinstance(table, dict):
        raise BadRequest(f"{path} must be an object")
    for key in table:
        if key not in allowed:
            raise BadRequest(f"{path}: {str(key)[:60]!r} cannot be set per request")


def resolve_profile(config: Config, model: str, preset: dict | None) -> Profile:
    """The configured model, or "<prefix><writer>" for any writer, with the request's own settings on top."""
    server = config.server
    profile = config.profiles.get(model)
    if profile is None:
        prefix = server.model_prefix
        writer = model.removeprefix(prefix)
        if not server.dynamic_models or not writer or (prefix and not model.startswith(prefix)):
            raise BadRequest(f"unknown model {model[:200]!r}", 404)
        profile = _apply(config, "model", {"writer": writer}, config.base, model)
    if preset is not None:
        if not server.allow_request_presets:
            raise BadRequest("per-request rplab settings are turned off on this server")
        _limit("rplab", preset, REQUEST_KEYS)
        if "pipeline" in preset:
            _limit("rplab.pipeline", preset["pipeline"], REQUEST_PIPELINE)
        for name, role in (preset["roles"].items() if isinstance(preset.get("roles"), dict) else ()):
            _limit(f"rplab.roles.{name}", role, REQUEST_ROLE)
            if role.get("model") and not server.dynamic_models:
                raise BadRequest("this server only offers its configured helper models")
        if not isinstance(preset.get("writer", ""), str):
            raise BadRequest("rplab.writer must be a model id")
        if preset.get("writer") and not server.dynamic_models:
            raise BadRequest("this server only offers its configured writers")
        budget = profile.pipeline.helper_budget_s
        profile = _apply(config, "rplab", preset, profile, model)
        wanted = profile.pipeline.helper_budget_s
        if budget and (not wanted or wanted > budget):
            raise BadRequest(f"rplab.pipeline.helper_budget_s must be between 1 and {budget:g}")
    return profile


def _apply(config: Config, path: str, raw: dict, base: Profile, pid: str) -> Profile:
    try:
        return apply_profile(path, raw, base, config.providers, pid=pid)
    except ConfigError as exc:
        raise BadRequest(str(exc)) from None


# ------------------------------------------------------------------ errors for people

def user_error(writer: ModelRef, error: str, retry_s: int = 0) -> tuple[int, str]:
    """(HTTP status, message): what happened and what to try. A provider's own text stays in the log."""
    kind = error_kind(error)
    name = f"The writer model {writer.model}"
    if error.startswith("output limit"):
        return 400, (f"{name} used up its output limit before it wrote a reply. Raise max_tokens or lower the "
                     "reasoning effort.")
    if kind == "stalled":
        message = f"{name} did not start answering in time. Try again in a minute."
    elif kind == "empty":
        message = f"{name} returned an empty reply. Try again."
    elif kind == "content":
        message = f"{name} refused this request on content grounds."
    elif kind == "route":
        message = f"{name} is not available. Check the model id, the API key and the balance at the provider."
    elif kind == "rejected":
        status = status_of(error)
        return 400, f"{name} rejected the request (HTTP {status}). Check the generation settings and the prompt size."
    elif kind == "unavailable":
        message = f"{name} is temporarily unavailable. Try again in a minute."
    else:
        message = "The reply could not be prepared. The server log has the reason."
    if retry_s:
        message += f" The same request within {retry_s} seconds reuses the plan that is already made."
    return 502, message


# ------------------------------------------------------------------ plumbing

class InFlight:
    """Admission and draining share one lock, so zero stays zero once closed."""

    def __init__(self):
        self._n, self._closed = 0, False
        self._changed = threading.Condition()

    @contextmanager
    def admit(self):
        with self._changed:
            accepted = not self._closed
            self._n += accepted
        try:
            yield accepted
        finally:
            if accepted:
                with self._changed:
                    self._n -= 1
                    self._changed.notify_all()

    def close(self) -> None:
        with self._changed:
            self._closed = True

    def wait(self, timeout_s: float) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: not self._n, timeout_s)


def with_keepalive(gen, keepalive, interval: float):
    """Iterate a blocking generator in a worker thread and call keepalive() while it is silent."""
    items: queue.Queue = queue.Queue()
    stop = threading.Event()

    def pump():
        try:
            for item in gen:
                if stop.is_set():
                    break
                items.put(("item", item))
            items.put(("done", None))
        except BaseException as exc:  # noqa: BLE001 - raised again in the consumer
            items.put(("error", exc))
        finally:
            gen.close()

    threading.Thread(target=pump, name="rplab-pump", daemon=True).start()
    last = time.monotonic()
    try:
        while True:
            try:
                kind, item = items.get(timeout=interval)
            except queue.Empty:
                kind, item = "silent", None
            if kind == "item" and item != ("tick", ""):
                yield item
                last = time.monotonic()
            elif kind == "error":
                raise item
            elif kind == "done":
                return
            elif time.monotonic() - last >= interval:
                keepalive()
                last = time.monotonic()
    finally:
        stop.set()


def _log_line(trace: dict) -> str:
    """Outcomes and timings only. Texts live under keys that start with an underscore."""
    return " ".join(f"{k}={v}" for k, v in trace.items()
                    if not k.startswith("_") and k != "writer_usage" and v not in ("", None))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "rplab"
    sys_version = ""
    timeout = 120  # an idle or half-sent request does not hold a thread forever
    pipeline: Pipeline
    config: Config
    retries: RetryPlans
    in_flight: InFlight

    def log_message(self, fmt, *args):
        log.debug("%s %s", self.address_string(), fmt % args)

    # -------------------------------------------------------------- responses

    def _cors(self) -> None:
        origins, origin = self.config.server.cors_origins, self.headers.get("Origin")
        if origin and ("*" in origins or origin in origins):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")

    def _json(self, code: int, obj: dict) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8", "surrogatepass")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self._cors()
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code: int, message: str) -> None:
        self._json(code, {"error": {"message": message, "code": code,
                                    "type": "invalid_request_error" if code < 500 else "server_error"}})

    # -------------------------------------------------------------- requests

    def _user(self) -> str | None:
        """Whose request this is, or None without a valid token."""
        server = self.config.server
        sent = self.headers.get("Authorization", "").removeprefix("Bearer ").strip().encode()
        user = None if server.tokens else "local"
        for name, token in server.tokens.items():
            if hmac.compare_digest(sent, token.encode()):
                user = name
        if user is not None and server.trust_user_header:
            # Without the header the request is served, but shares nothing prepared through its replies.
            behind = (self.headers.get(server.user_header) or "").strip()[:200]
            return f"{user}/{behind}" if behind else ""
        return user

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", f"Authorization, Content-Type, {PRESET_HEADER}")
        self.send_header("Access-Control-Max-Age", "600")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/")
        if path == "/health":
            return self._json(200, {"ok": True})
        if self._user() is None:
            return self._error(401, "a valid bearer token is required")
        if path in ("/v1/models", "/models"):
            return self._json(200, {"object": "list", "data": [
                {"id": pid, "object": "model", "created": 0, "owned_by": "rplab"} for pid in self.config.profiles]})
        return self._error(404, "not found")

    def do_POST(self):
        self.close_connection = True
        with self.in_flight.admit() as accepted:
            if not accepted:
                return self._error(503, "the server is shutting down")
            try:
                self._post()
            except BadRequest as exc:
                self._error(exc.code, str(exc))
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                log.info("the client went away")

    def _body(self) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or self.headers.get("Transfer-Encoding"):
            raise BadRequest("a Content-Length header is required", 411)
        if length > self.config.server.max_body_mb * 2**20:
            raise BadRequest(f"the request is larger than {self.config.server.max_body_mb} MB", 413)
        try:
            body = json.loads(self.rfile.read(length))
        except (ValueError, RecursionError):
            raise BadRequest("the request is not valid JSON") from None
        if not isinstance(body, dict):
            raise BadRequest("the request must be a JSON object")
        return body

    def _post(self) -> None:
        user = self._user()
        if user is None:
            raise BadRequest("a valid bearer token is required", 401)
        if self.path.split("?", 1)[0].rstrip("/") not in ("/v1/chat/completions", "/chat/completions"):
            raise BadRequest("not found", 404)
        body = self._body()
        preset = request_preset(self.headers.get(PRESET_HEADER), body)
        profile = resolve_profile(self.config, str(body.get("model") or ""), preset)
        for key in ("tools", "functions"):
            if body.get(key):
                raise BadRequest(f"{key} are not supported: these models only write roleplay replies")
        if body.get("n") not in (None, 1):
            raise BadRequest("n must be 1")
        try:
            conversation, messages = parse_request(body, user)
        except ValueError as exc:
            raise BadRequest(str(exc)) from None
        # A client may retry as soon as it has read the error, so the claim on a saved plan ends at
        # delivery. An exception or an overlapping request cancels it.
        with ExitStack() as claim:
            retry = None
            if profile.pipeline.reuse_plan_after_failure:
                retry = claim.enter_context(self.retries.request(user, profile.id))
            _Reply(self, conversation, messages, profile, retry, claim.close).run(bool(body.get("stream")))


class _Reply:
    """One chat completion, streamed or not."""

    def __init__(self, handler: Handler, conversation, messages, profile: Profile, retry, delivered):
        self.h, self.c, self.messages, self.profile = handler, conversation, messages, profile
        self.retry, self.delivered = retry, delivered
        self.pipe = handler.pipeline
        self.id, self.created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        self.trace: dict = {}
        self.prepared = None
        self.started = time.monotonic()

    def _events(self):
        """The whole request as one generator: preparation, then the writer."""
        prepared = self.prepared = self.pipe.prepare(self.c, self.messages, self.profile, self.retry)
        self.trace = prepared.trace
        if self.profile.pipeline.checks != "repair":
            yield from self.pipe.write(self.c, prepared, self.profile)
            return
        # A rewrite needs the finished reply, so nothing is shown before it.
        parts, finish = [], "stop"
        for kind, value in self.pipe.write(self.c, prepared, self.profile):
            if kind == "text":
                parts.append(value)
                yield "tick", ""
            elif kind == "done":
                finish = value
            else:
                yield kind, value
        text = "".join(parts)
        yield "text", self.pipe.check(self.c, prepared, self.profile, text) if finish == "stop" else text
        yield "done", finish

    def run(self, stream: bool) -> None:
        text, finish, status = "", "", "ok"
        try:
            text, finish = self._stream() if stream else self._whole()
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            status = "client_gone"
        except _Failed as exc:
            status = exc.kind
        self.delivered()
        if status == "ok":
            try:
                self.pipe.precompute_next(self.c, text, self.profile)
            except Exception as exc:  # noqa: BLE001 - the reply is already complete
                log.warning("preparing the next turn failed (%s)", type(exc).__name__)
            if self.profile.pipeline.checks == "check" and finish == "stop":
                self.pipe.check(self.c, self.prepared, self.profile, text)
        log.info("model=%s writer=%s status=%s finish=%s chars=%d total_ms=%d %s", self.profile.id,
                 self.profile.writer.model, status, finish, len(text), int((time.monotonic() - self.started) * 1000),
                 _log_line(self.trace))

    def _failure(self, exc: Exception) -> tuple[int, str, bool]:
        """(status, message, offer the saved plan) for a failed request."""
        if not isinstance(exc, LLMError):
            log.error("request failed", exc_info=exc)
            return 500, "The reply could not be prepared. The server log has the reason.", False
        error = str(exc)
        log.warning("the writer %s failed: %s", self.profile.writer.model, error[:300])
        reusable = (self.retry is not None and error_kind(error) in ("stalled", "empty", "unavailable")
                    and not self.trace.get("writer_adapted") and not self.trace.get("note_dropped"))
        window = self.retry.offer_ttl if reusable else 0
        code, message = user_error(self.profile.writer, error, window)
        return code, message, bool(window)

    def _whole(self) -> tuple[str, str]:
        parts, finish = [], "stop"
        try:
            for kind, value in self._events():
                if kind == "text":
                    parts.append(value)
                elif kind == "done":
                    finish = value
        except Exception as exc:
            code, message, offer = self._failure(exc)
            self.h._error(code, message)
            if offer:
                self.retry.publish()
            raise _Failed(exc) from None
        text = "".join(parts)
        self.h._json(200, {
            "id": self.id, "object": "chat.completion", "created": self.created, "model": self.profile.id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": finish}],
            "usage": self._usage()})
        return text, finish

    def _usage(self) -> dict:
        """The writer's own usage. The helpers are separate calls and are not part of it."""
        raw = self.trace.get("writer_usage") or {}

        def count(key):
            value = raw.get(key)
            return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0

        prompt, completion = count("prompt_tokens"), count("completion_tokens")
        return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}

    def _send(self, data: str) -> None:
        self.h.wfile.write(data.encode("utf-8", "surrogatepass"))
        self.h.wfile.flush()

    def _chunk(self, delta: dict, finish=None, **extra) -> None:
        self._send("data: " + json.dumps({
            "id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.profile.id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **extra}, ensure_ascii=False) + "\n\n")

    def _stream(self) -> tuple[str, str]:
        h = self.h
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream; charset=utf-8")
        h.send_header("Cache-Control", "no-cache")
        h.send_header("X-Accel-Buffering", "no")
        h.send_header("Connection", "close")
        h._cors()
        h.end_headers()
        self._chunk({"role": "assistant", "content": ""})
        parts, finish = [], "stop"
        try:
            for kind, value in with_keepalive(self._events(), lambda: self._send(": keep-alive\n\n"),
                                              self.h.config.server.keepalive_s):
                if kind == "text":
                    if not parts:
                        self.trace["first_text_ms"] = int((time.monotonic() - self.started) * 1000)
                    self._chunk({"content": value})
                    parts.append(value)
                elif kind == "done":
                    finish = value
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            raise
        except Exception as exc:
            code, message, offer = self._failure(exc)
            self._send("data: " + json.dumps({"error": {
                "message": message, "code": code,
                "type": "invalid_request_error" if code < 500 else "server_error"}}, ensure_ascii=False) + "\n\n")
            self._send("data: [DONE]\n\n")
            if offer:
                self.retry.publish()
            raise _Failed(exc) from None
        self._chunk({}, finish, usage=self._usage())
        self._send("data: [DONE]\n\n")
        return "".join(parts), finish


class _Failed(Exception):
    """The client already has the error message."""

    def __init__(self, exc: Exception):
        super().__init__()
        self.kind = "error:" + (error_kind(str(exc)) if isinstance(exc, LLMError) else "internal")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 64

    def __init__(self, config: Config, pipeline: Pipeline | None = None):
        self.config = config
        self.pipeline = pipeline or Pipeline(config)
        self.in_flight = InFlight()
        handler = type("BoundHandler", (Handler,), {
            "config": config, "pipeline": self.pipeline, "in_flight": self.in_flight,
            "retries": RetryPlans(ttl=config.base.pipeline.retry_reuse_s)})
        super().__init__((config.server.host, config.server.port), handler)

    def drain(self) -> bool:
        """Stop accepting requests and let the running ones finish. Call outside serve_forever."""
        self.in_flight.close()
        self.shutdown()
        self.server_close()
        return self.in_flight.wait(self.config.server.drain_s)
