"""A scripted OpenAI-compatible provider on a local port, and helpers around it."""

from __future__ import annotations

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rplab import config as configuration
from rplab.messages import parse_request
from rplab.pipeline import Pipeline
from rplab.server import Server

HEADINGS = ("ACTIVE CONTRACT", "BRANCH STATE", "LATEST-TURN COVERAGE", "PERMISSIBLE REPLY DECISIONS", "CHECK STATUS")
CARD = {"block_type": "character_card", "title": "Mira", "directives": [
    {"text": "Write two paragraphs", "category": "length", "strength": "must", "scope": "every_reply",
     "checkable_by": "regex", "unit": "paragraphs", "count_scope": "whole_reply"}],
    "facts": [{"subject": "Mira", "fact": "keeps the lighthouse", "kind": "identity"}]}


def record(body: str = "Answer the question [#1].") -> str:
    return "\n".join(["RP_RECORD", *(f"{'ABCDE'[i]}. {h}\n{body}" for i, h in enumerate(HEADINGS)), "END_RP_RECORD"])


def kind_of(body: dict) -> str:
    """Which helper is calling, told by its prompt."""
    text = body["messages"][0]["content"] if isinstance(body["messages"][0]["content"], str) else ""
    last = body["messages"][-1]["content"]
    if isinstance(last, str) and last.startswith("A checker flagged"):
        return "repair"
    for start, kind in (("You are preparing, ahead", "ahead"), ("You are planning the next", "cold"),
                        ("Below is a private decision", "delta"), ("You maintain the story state", "state"),
                        ("Maintain a short memory", "state"), ("You prepare the prompts", "card"),
                        ("You convert a roleplay", "checks")):
        if text.startswith(start) or (kind == "checks" and "deterministic checks" in text[:200]):
            return kind
    if any(isinstance(m["content"], str) and "Do not write the reply yet" in m["content"] for m in body["messages"]):
        return "self"
    return "writer"


class Reply:
    """What the provider answers: text or parts, an HTTP error, a cut or slow stream."""

    def __init__(self, text="", *, status=200, finish="stop", error=None, reasoning="", cut=False, delay=0.0,
                 headers=None, usage=None, wait_for=None, parts=None, message=None):
        self.text, self.status, self.finish, self.error = text, status, finish, error
        self.reasoning, self.cut, self.delay, self.headers = reasoning, cut, delay, headers or {}
        self.usage = usage or {"prompt_tokens": 10, "completion_tokens": 5}
        self.wait_for, self.parts, self.message = wait_for, parts, message


DEFAULTS = {
    "ahead": lambda n, b: record("PENDING\nKnown so far [#1]."),
    "cold": lambda n, b: record(),
    "delta": lambda n, b: "KEEP_AHEAD\nAnswer the newest line.\nEND_DELTA",
    "state": lambda n, b: "[#1] Mira stands at the window.",
    "card": lambda n, b: json.dumps(CARD),
    "checks": lambda n, b: json.dumps({"checks": [{"directive": "D1", "kind": "paragraph_count", "min": 2, "max": 2}]}),
    "self": lambda n, b: "<analysis>\n" + record() + "\n</analysis>",
    "repair": lambda n, b: "One.\n\nTwo.",
    "writer": lambda n, b: f"Reply number {n}.",
}


class Provider:
    def __init__(self):
        self.requests: list[tuple[str, dict]] = []
        self.headers: list[dict] = []
        self.answers: dict[str, object] = {}
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_POST(self):
                self.close_connection = True
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                kind = kind_of(body)
                with outer._lock:
                    outer.requests.append((kind, body))
                    outer.headers.append(dict(self.headers))
                    n = sum(1 for k, _ in outer.requests if k == kind)
                make = outer.answers.get(kind) or DEFAULTS[kind]
                reply = make(n, body)
                try:
                    self._send(reply if isinstance(reply, Reply) else Reply(reply), body)
                except (BrokenPipeError, ConnectionResetError):
                    pass

            def _send(self, r: Reply, body: dict):
                if r.wait_for is not None:
                    r.wait_for.wait(10)
                time.sleep(r.delay)
                if r.status != 200:
                    data = json.dumps({"error": r.error or {"message": r.text}}).encode()
                    self.send_response(r.status)
                    for k, v in r.headers.items():
                        self.send_header(k, v)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                if not body.get("stream"):
                    data = json.dumps({"choices": [{"message": {"role": "assistant", "content": r.text},
                                                    "finish_reason": r.finish}], "usage": r.usage}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def event(obj):
                    self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n")
                    self.wfile.flush()

                if r.error:
                    return event({"error": r.error})
                if r.reasoning:
                    event({"choices": [{"delta": {"reasoning_content": r.reasoning}}]})
                for part in r.parts or ([r.text] if r.text else []):
                    if isinstance(part, float):
                        time.sleep(part)
                    else:
                        event({"choices": [{"delta": {"content": part}}]})
                if r.cut:
                    return None
                event({"choices": [{"delta": {}, "finish_reason": r.finish}]})
                event({"choices": [], "usage": r.usage})
                self.wfile.write(b"data: [DONE]\n\n")
                return None

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}/v1"

    def of(self, kind: str) -> list[dict]:
        with self._lock:
            return [b for k, b in self.requests if k == kind]

    def kinds(self) -> list[str]:
        with self._lock:
            return [k for k, _ in self.requests]

    def forget(self) -> None:
        with self._lock:
            self.requests.clear()
            self.headers.clear()

    def close(self) -> None:
        self.http.shutdown()
        self.http.server_close()


def make_config(url: str, *, model: dict | None = None, pipeline: dict | None = None, writer: dict | None = None,
                server: dict | None = None, provider: dict | None = None, roles: dict | None = None, **top):
    return configuration.from_dict({
        "server": {"port": 0, "keepalive_s": 0.1, **(server or {})},
        "providers": {"main": {"base_url": url, "api_key": "sk-upstream", **(provider or {})}},
        "defaults": {"pipeline": pipeline or {}, "writer_options": writer or {},
                     "roles": {n: {"model": "helper"} for n in configuration.ROLES} | (roles or {})},
        "models": [{"id": "rp", "writer": "writer", **(model or {})}], **top}, {})


def until(condition, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = condition()
        if value:
            return value
        time.sleep(0.005)
    raise AssertionError("timed out waiting")


def chat(*turns: str, system: str = "You are Mira.", start: str = "user") -> list[dict]:
    """A conversation from alternating turns."""
    roles = ("user", "assistant") if start == "user" else ("assistant", "user")
    out = [{"role": "system", "content": system}] if system else []
    return out + [{"role": roles[i % 2], "content": t} for i, t in enumerate(turns)]


class Session:
    """A pipeline driven directly, without HTTP on the client's side."""

    def __init__(self, provider: Provider, config=None, **options):
        self.provider = provider
        self.config = config or make_config(provider.url, **options)
        self.pipe = Pipeline(self.config)
        self.profile = self.config.profiles["rp"]

    def ask(self, messages: list[dict], user: str = "ann", retry=None, after: bool = True, **params):
        c, out = parse_request({"messages": messages, **params}, user)
        prepared = self.pipe.prepare(c, out, self.profile, retry)
        parts = [v for k, v in self.pipe.write(c, prepared, self.profile) if k == "text"]
        reply = "".join(parts)
        if after:
            self.pipe.precompute_next(c, reply, self.profile)
        return reply, prepared

    def settle(self) -> None:
        """Wait for the background preparation."""
        slots = self.pipe.client.precompute_slots
        until(lambda: slots._value == slots._initial_value)


class Endpoint:
    def __init__(self, provider: Provider, config=None, **options):
        self.server = Server(config or make_config(provider.url, **options))
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        self.port = self.server.server_address[1]

    def request(self, method: str, path: str, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=15)
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        conn.request(method, path, data, headers or {})
        resp = conn.getresponse()
        raw = resp.read()
        conn.close()
        return resp, raw.decode()

    def chat(self, messages, headers=None, **fields):
        resp, raw = self.request("POST", "/v1/chat/completions",
                                 {"model": "rp", "messages": messages, **fields}, headers)
        return resp.status, json.loads(raw)

    def stream(self, messages, headers=None, **fields):
        """(text, events, raw)"""
        _, raw = self.request("POST", "/v1/chat/completions",
                              {"model": "rp", "messages": messages, "stream": True, **fields}, headers)
        events = [json.loads(x[6:]) for x in raw.split("\n\n") if x.startswith("data: {")]
        text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events if e.get("choices"))
        return text, events, raw

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
