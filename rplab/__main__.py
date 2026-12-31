"""Command line: serve, check, prepare, init."""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import threading
from importlib import resources
from pathlib import Path

from . import __version__
from . import config as configuration
from .config import ConfigError
from .messages import parse_request
from .pipeline import Pipeline
from .server import BadRequest, Server, request_preset, resolve_profile


def _serve(args) -> int:
    config = configuration.load(args.config)
    logging.basicConfig(level=config.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    server = Server(config)
    stop = threading.Event()
    for name in (signal.SIGTERM, signal.SIGINT):
        signal.signal(name, lambda *_: stop.set())
    threading.Thread(target=server.serve_forever, args=(0.2,), name="rplab-http", daemon=True).start()
    log = logging.getLogger("rplab")
    log.info("listening on http://%s:%s/v1", *server.server_address[:2])
    log.info("models: %s", ", ".join(config.profiles) or "none configured")
    if config.server.dynamic_models:
        log.info("any other writer: %s<model id>", config.server.model_prefix)
    stop.wait()
    log.info("stopping; waiting for running replies")
    return 0 if server.drain() else 1


def _check(args) -> int:
    config = configuration.load(args.config)
    pipeline = Pipeline(config)
    print(f"configuration: ok ({len(config.profiles)} models, {len(config.providers)} providers)")
    refs: dict = {}
    for pid, profile in config.profiles.items():
        refs.setdefault(profile.writer, []).append(f"{pid} writer")
        for name, role in profile.roles.items():
            for ref in (role.ref, *role.fallbacks):
                refs.setdefault(ref, []).append(f"{pid} {name}")
    if args.offline:
        return 0
    if not refs:
        print("no [[models]] configured: nothing to call")
    failed = 0
    for ref, used in refs.items():
        error = pipeline.client.ping(ref)
        failed += bool(error)
        print(f"{'FAIL' if error else 'ok  '} {ref.provider}: {ref.model} ({', '.join(used)})"
              + (f"\n     {error[:300]}" if error else ""))
    return 1 if failed else 0


def _prepare(args) -> int:
    config = configuration.load(args.config)
    logging.basicConfig(level="WARNING")
    body = json.loads(sys.stdin.read() if args.request == "-" else Path(args.request).read_text(encoding="utf-8"))
    if not isinstance(body, dict):
        raise BadRequest("the request must be a JSON object")
    model = args.model or body.get("model") or next(iter(config.profiles), "")
    profile = resolve_profile(config, str(model), request_preset(None, body))
    conversation, messages = parse_request(body, "local")
    prepared = Pipeline(config).prepare(conversation, messages, profile)
    print(prepared.note)
    print("\n--- " + json.dumps({k: v for k, v in prepared.trace.items() if not k.startswith("_")}), file=sys.stderr)
    return 0


def _init(args) -> int:
    target = Path(args.path)
    if target.exists():
        raise ConfigError(f"{target} already exists")
    target.write_text(resources.files("rplab").joinpath("example.toml").read_text(encoding="utf-8"), encoding="utf-8")
    print(f"wrote {target}: set base_url, the API key and the models, then run: rplab check")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rplab", description="A planning layer for roleplay chats.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {"serve": (_serve, "run the endpoint"),
                "check": (_check, "validate the configuration and call every configured model once"),
                "prepare": (_prepare, "print the private note for a chat completion request, without a reply")}
    for name, (fn, text) in commands.items():
        p = sub.add_parser(name, help=text)
        p.add_argument("-c", "--config", help="TOML file (default: $RPLAB_CONFIG, then ./rplab.toml)")
        p.set_defaults(fn=fn)
        if name == "check":
            p.add_argument("--offline", action="store_true", help="do not call any model")
        if name == "prepare":
            p.add_argument("request", help="a JSON file with messages, or - for standard input")
            p.add_argument("-m", "--model", help="model id to use instead of the one in the request")
    p = sub.add_parser("init", help="write an example configuration")
    p.add_argument("path", nargs="?", default="rplab.toml")
    p.set_defaults(fn=_init)
    args = parser.parse_args(argv)
    try:
        return args.fn(args)
    except (ConfigError, BadRequest, ValueError, OSError) as exc:
        print(f"rplab: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
