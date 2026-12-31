"""Configuration: a TOML file, environment variables, and safe defaults for everything else."""

from __future__ import annotations

import ipaddress
import json
import os
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

from .messages import SAFE_PARAMS

ROLES = ("planner", "delta", "cold", "state", "cards", "checks")
PLANNERS = ("split", "direct", "self", "inline", "steer", "none")
EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")
COLD_STYLES = ("full", "framed", "concise", "compact")
DELTA_STYLES = ("standard", "plain", "compact")
CHECK_MODES = ("off", "check", "repair")
WISHES = ("scene", "voice", "plot")
CONTROLS = ("actions", "dialogue", "thoughts")
# Fields a role call sets itself.
RESERVED_PARAMS = frozenset({"model", "messages", "stream", "stream_options"})


class ConfigError(ValueError):
    """The configuration is invalid; the message names the setting."""


@dataclass(frozen=True)
class Server:
    host: str = "127.0.0.1"
    port: int = 8090
    tokens: dict = field(default_factory=dict)  # user name -> bearer token
    trust_user_header: bool = False
    user_header: str = "X-RPLab-User"
    allow_request_presets: bool = True
    dynamic_models: bool = True
    model_prefix: str = "rplab/"
    cors_origins: tuple = ()
    max_concurrency: int = 16
    max_body_mb: int = 64
    keepalive_s: float = 5.0
    drain_s: float = 120.0


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    api_key: str = field(default="", repr=False)
    headers: dict = field(default_factory=dict, repr=False)
    stream_usage: bool = True
    unary_models: tuple = ()
    timeout_s: float = 900.0
    first_byte_s: float = 90.0


@dataclass(frozen=True)
class ModelRef:
    provider: str
    model: str

    def __str__(self) -> str:
        return self.model


@dataclass(frozen=True)
class Role:
    """One helper: which model does the work and how it is asked."""

    name: str
    ref: ModelRef
    effort: str = ""
    params: dict = field(default_factory=dict)
    fallbacks: tuple[ModelRef, ...] = ()
    max_tokens: int = 16000
    style: str = ""
    follows_writer: bool = True  # no model of its own: the writer does this job too

    def identity(self) -> list:
        """Everything that changes this role's output (part of the cache keys)."""
        return [self.ref.provider, self.ref.model, self.effort, self.params, self.style,
                [[r.provider, r.model] for r in self.fallbacks]]


@dataclass(frozen=True)
class Pipeline:
    planner: str = "split"
    ledger: bool = True
    scene_summary: bool = True
    cold_planner: bool = True
    prepare_next: bool = True
    prepare_rerolls: bool = True
    reuse_plan_after_failure: bool = True
    retry_reuse_s: float = 90.0
    helper_budget_s: float = 90.0
    cards_wait_s: float = 0.0
    concise_over_chars: int = 0
    opening_exchanges: int = 0
    max_context_chars: int = 420_000
    max_record_chars: int = 8000
    max_delta_chars: int = 6000
    max_state_chars: int = 4000
    min_block_chars: int = 300
    max_block_chars: int = 180_000
    checks: str = "off"
    cache_entries: int = 2000
    cards_cache_mb: int = 32


@dataclass(frozen=True)
class Writer:
    attempts: int = 3
    retry_budget_s: float = 360.0
    reasoning_allowance: int = 6000
    chars_per_token: float = 4.0
    note_role: str = "system"
    voice_note: bool = True
    notes: tuple = ()
    drop_note_on_refusal: bool = True


@dataclass(frozen=True)
class Profile:
    """One model id clients can choose: a writer and how its replies are prepared."""

    id: str
    writer: ModelRef
    defaults: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    roles: dict = field(default_factory=dict)
    plan_note: str = ""
    wishes: tuple = ()
    reserve: tuple = ()
    pipeline: Pipeline = field(default_factory=Pipeline)
    writer_options: Writer = field(default_factory=Writer)
    prefer_fast: bool = False


@dataclass(frozen=True)
class Config:
    server: Server
    providers: dict
    default_provider: str
    profiles: dict
    base: Profile  # what dynamic models and request presets start from; its writer may be empty
    prompts_dir: Path | None = None
    log_level: str = "INFO"


# ------------------------------------------------------------------ typed reading

def _type_error(path: str, expected: str):
    raise ConfigError(f"{path} must be {expected}")


def _convert(path: str, value, default):
    """Check a value against the type of the default it replaces."""
    if isinstance(default, bool):
        return value if isinstance(value, bool) else _type_error(path, "true or false")
    if isinstance(default, (int, float)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            _type_error(path, "a number")
        if value < 0:
            _type_error(path, "zero or more")
        if isinstance(default, int) and int(value) != value:
            _type_error(path, "a whole number")
        return type(default)(value)
    if isinstance(default, str):
        return value if isinstance(value, str) else _type_error(path, "a string")
    if isinstance(default, tuple):
        if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
            _type_error(path, "a list of strings")
        return tuple(value)
    if isinstance(default, dict):
        return dict(value) if isinstance(value, dict) else _type_error(path, "a table")
    return value


def _section(path: str, raw, base):
    """Apply a table to a dataclass instance. Unknown keys are errors, so typos never pass silently."""
    if raw is None:
        return base
    if not isinstance(raw, dict):
        _type_error(path, "a table")
    known = {f.name for f in fields(base)}
    out = {}
    for key, value in raw.items():
        if key not in known:
            raise ConfigError(f"{path}: unknown setting {str(key)[:60]!r}")
        out[key] = _convert(f"{path}.{key}", value, getattr(base, key))
    return replace(base, **out)


def _choice(path: str, value, allowed):
    if value not in allowed:
        raise ConfigError(f"{path} must be one of: {', '.join(x or '(empty)' for x in allowed)}")
    return value


def _choices(path: str, value, allowed) -> tuple:
    if not isinstance(value, (list, tuple)) or any(x not in allowed for x in value):
        raise ConfigError(f"{path} may contain: {', '.join(allowed)}")
    return tuple(x for x in allowed if x in value)


def _ref(path: str, value, provider: str, providers) -> ModelRef:
    """A model as "name", or {provider = "...", model = "..."}."""
    if isinstance(value, dict):
        extra = set(value) - {"provider", "model"}
        if extra:
            raise ConfigError(f"{path}: unknown setting {sorted(extra)[0]!r}")
        provider, value = value.get("provider") or provider, value.get("model")
    if not isinstance(value, str) or not value.strip() or len(value) > 200 or any(ord(c) < 33 for c in value):
        raise ConfigError(f"{path} must be a model id")
    if provider not in providers:
        raise ConfigError(f"{path}: unknown provider {str(provider)[:60]!r}")
    return ModelRef(provider, value)


def _writer_params(path: str, value) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        _type_error(path, "a table")
    for key in value:
        if key not in SAFE_PARAMS:
            raise ConfigError(f"{path}: unknown parameter {str(key)[:60]!r}")
    return dict(value)


def _role(path: str, raw, base: Role, providers) -> Role:
    if not isinstance(raw, dict):
        _type_error(path, "a table")
    known = {"provider", "model", "effort", "params", "fallbacks", "max_tokens", "style"}
    for key in raw:
        if key not in known:
            raise ConfigError(f"{path}: unknown setting {str(key)[:60]!r}")
    provider = raw.get("provider") or base.ref.provider
    out = base
    if raw.get("model"):
        out = replace(out, ref=_ref(path + ".model", raw["model"], provider, providers), follows_writer=False)
    elif raw.get("provider"):
        raise ConfigError(f"{path}.provider needs a model next to it")
    if "effort" in raw:
        out = replace(out, effort=_choice(path + ".effort", raw["effort"], ("",) + EFFORTS))
    if "params" in raw:
        params = _convert(path + ".params", raw["params"], {})
        for key in params:
            if key in RESERVED_PARAMS:
                raise ConfigError(f"{path}.params may not set {key!r}")
        out = replace(out, params=params)
    if "fallbacks" in raw:
        if not isinstance(raw["fallbacks"], list):
            _type_error(path + ".fallbacks", "a list of models")
        out = replace(out, fallbacks=tuple(_ref(f"{path}.fallbacks[{i}]", x, provider, providers)
                                           for i, x in enumerate(raw["fallbacks"])))
    if "max_tokens" in raw:
        out = replace(out, max_tokens=max(1, _convert(path + ".max_tokens", raw["max_tokens"], 1)))
    if "style" in raw:
        allowed = {"cold": COLD_STYLES, "delta": DELTA_STYLES}.get(base.name)
        if not allowed:
            raise ConfigError(f"{path}.style is only available for the cold and delta roles")
        out = replace(out, style=_choice(path + ".style", raw["style"], allowed))
    return out


_ROLE_DEFAULTS = {
    "planner": {"effort": "low", "max_tokens": 32000},
    "delta": {"effort": "low", "max_tokens": 16000, "style": "plain"},
    "cold": {"effort": "low", "max_tokens": 32000, "style": "framed"},
    "state": {"effort": "low", "max_tokens": 16000},
    "cards": {"effort": "low", "max_tokens": 48000},
    "checks": {"effort": "low", "max_tokens": 16000},
}

PROFILE_KEYS = {"id", "writer", "provider", "defaults", "set", "roles", "plan_note", "wishes", "reserve",
                "pipeline", "writer_options"}


def apply_profile(path: str, raw: dict, base: Profile, providers, *, pid: str | None = None) -> Profile:
    """A profile table on top of another profile."""
    if not isinstance(raw, dict):
        _type_error(path, "a table")
    for key in raw:
        if key not in PROFILE_KEYS:
            raise ConfigError(f"{path}: unknown setting {str(key)[:60]!r}")
    provider = raw.get("provider") or base.writer.provider
    out = replace(base, id=pid or base.id)
    if raw.get("writer"):
        out = replace(out, writer=_ref(path + ".writer", raw["writer"], provider, providers))
        # Roles without a model of their own follow the writer.
        out = replace(out, roles={n: (replace(r, ref=out.writer) if r.follows_writer else r)
                                  for n, r in out.roles.items()})
    roles = raw.get("roles", {})
    if not isinstance(roles, dict):
        _type_error(path + ".roles", "a table")
    merged = dict(out.roles)
    for name, value in roles.items():
        if name not in ROLES:
            raise ConfigError(f"{path}.roles: unknown role {str(name)[:60]!r} (use {', '.join(ROLES)})")
        merged[name] = _role(f"{path}.roles.{name}", value, merged[name], providers)
    pipeline = _section(path + ".pipeline", raw.get("pipeline"), out.pipeline)
    writer_options = _section(path + ".writer_options", raw.get("writer_options"), out.writer_options)
    note = raw.get("plan_note", out.plan_note)
    if not isinstance(note, str) or len(note) > 4000:
        raise ConfigError(f"{path}.plan_note must be a string of at most 4000 characters")
    return replace(
        out, roles=merged, pipeline=_check_pipeline(path + ".pipeline", pipeline),
        writer_options=_check_writer(path + ".writer_options", writer_options), plan_note=note.strip(),
        defaults={**out.defaults, **_writer_params(path + ".defaults", raw.get("defaults"))},
        overrides={**out.overrides, **_writer_params(path + ".set", raw.get("set"))},
        wishes=_choices(path + ".wishes", raw.get("wishes", out.wishes), WISHES),
        reserve=_choices(path + ".reserve", raw.get("reserve", out.reserve), CONTROLS),
        prefer_fast=0 < pipeline.helper_budget_s <= 15)


def _check_pipeline(path: str, p: Pipeline) -> Pipeline:
    _choice(path + ".planner", p.planner, PLANNERS)
    _choice(path + ".checks", p.checks, CHECK_MODES)
    if p.max_context_chars < 4000:
        raise ConfigError(f"{path}.max_context_chars must be at least 4000")
    if min(p.max_record_chars, p.max_delta_chars, p.max_state_chars) < 500:
        raise ConfigError(f"{path}: record, delta and state limits must be at least 500 characters")
    if p.cache_entries < 1:
        raise ConfigError(f"{path}.cache_entries must be at least 1")
    return p


def _check_writer(path: str, w: Writer) -> Writer:
    _choice(path + ".note_role", w.note_role, ("system", "user", "append"))
    if w.attempts < 1:
        raise ConfigError(f"{path}.attempts must be at least 1")
    if w.chars_per_token <= 0:
        raise ConfigError(f"{path}.chars_per_token must be above 0")
    return w


def _secret(path: str, raw: dict, key: str, env) -> str:
    """A secret given directly (`key`) or as the name of an environment variable (`key_env`)."""
    if raw.get(key + "_env"):
        name = raw[key + "_env"]
        if not isinstance(name, str):
            _type_error(f"{path}.{key}_env", "the name of an environment variable")
        value = env.get(name, "").strip()
        if not value:
            raise ConfigError(f"{path}.{key}_env: the environment variable {name} is not set")
        return value
    value = raw.get(key, "")
    if not isinstance(value, str):
        _type_error(f"{path}.{key}", "a string")
    return value.strip()


def _providers(raw, env) -> dict:
    if not isinstance(raw, dict) or not raw:
        raise ConfigError("at least one [providers.<name>] with a base_url is required (or set RPLAB_BASE_URL)")
    out = {}
    for name, table in raw.items():
        path = f"providers.{name}"
        if not isinstance(table, dict):
            _type_error(path, "a table")
        table = dict(table)
        key = _secret(path, table, "api_key", env)
        table.pop("api_key", None), table.pop("api_key_env", None)
        provider = _section(path, table, Provider(name=name, base_url=""))
        url = provider.base_url.rstrip("/")
        if not url.startswith(("http://", "https://")):
            raise ConfigError(f"{path}.base_url must start with http:// or https://")
        if not all(isinstance(v, str) for v in provider.headers.values()):
            raise ConfigError(f"{path}.headers must contain strings")
        if provider.timeout_s <= 0:
            raise ConfigError(f"{path}.timeout_s must be above 0")
        out[name] = replace(provider, name=name, base_url=url, api_key=key)
    return out


def _server(raw, env) -> Server:
    raw = dict(raw or {})
    token = _secret("server", raw, "token", env)
    raw.pop("token", None), raw.pop("token_env", None)
    tokens = raw.pop("tokens", {})
    if not isinstance(tokens, dict):
        _type_error("server.tokens", "a table of user = token")
    server = _section("server", raw, Server())
    users = {}
    for user, value in tokens.items():
        users[user] = _secret(f"server.tokens.{user}", value if isinstance(value, dict) else {"token": value},
                              "token", env)
        if not users[user]:
            raise ConfigError(f"server.tokens.{user} is empty")
    if token:
        users.setdefault("default", token)
    if len(set(users.values())) != len(users):
        raise ConfigError("server.tokens: every user needs a different token")
    if not users and not is_loopback(server.host):
        raise ConfigError(f"server.host is {server.host}, so other machines can connect: set server.token "
                          "(or RPLAB_TOKEN) first")
    if server.port > 65535:
        raise ConfigError("server.port must be at most 65535")
    if server.max_concurrency < 2:
        raise ConfigError("server.max_concurrency must be at least 2 (one slot is kept for the writer)")
    return replace(server, tokens=users)


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def from_dict(raw: dict, env=None) -> Config:
    """Build a configuration from a parsed TOML document."""
    env = os.environ if env is None else env
    known = {"server", "providers", "default_provider", "models", "defaults", "prompts_dir", "log_level"}
    for key in raw:
        if key not in known:
            raise ConfigError(f"unknown section or setting {str(key)[:60]!r}")
    providers = _providers(raw.get("providers"), env)
    default = raw.get("default_provider") or next(iter(providers))
    if default not in providers:
        raise ConfigError(f"default_provider: unknown provider {str(default)[:60]!r}")
    nothing = ModelRef(default, "")
    base = Profile(id="", writer=nothing,
                   roles={n: Role(name=n, ref=nothing, **_ROLE_DEFAULTS[n]) for n in ROLES})
    base = apply_profile("defaults", raw.get("defaults") or {}, base, providers)
    profiles = {}
    models = raw.get("models") or []
    if not isinstance(models, list):
        _type_error("models", "a list of [[models]] tables")
    for i, table in enumerate(models):
        path = f"models[{i}]"
        if not isinstance(table, dict):
            _type_error(path, "a table")
        pid = table.get("id")
        if not isinstance(pid, str) or not pid.strip() or len(pid) > 200:
            raise ConfigError(f"{path}.id must be a non-empty string")
        if pid in profiles:
            raise ConfigError(f"{path}.id: {pid!r} is used twice")
        profile = apply_profile(path, table, base, providers, pid=pid)
        if not profile.writer.model:
            raise ConfigError(f"{path}.writer must be a model id")
        profiles[pid] = profile
    server = _server(raw.get("server"), env)
    if not profiles and not server.dynamic_models:
        raise ConfigError("no [[models]] are configured and server.dynamic_models is off")
    prompts = raw.get("prompts_dir")
    if prompts is not None and not isinstance(prompts, str):
        _type_error("prompts_dir", "a path")
    level = str(raw.get("log_level", "INFO")).upper()
    _choice("log_level", level, ("DEBUG", "INFO", "WARNING", "ERROR"))
    return Config(server=server, providers=providers, default_provider=default, profiles=profiles, base=base,
                  prompts_dir=Path(prompts).expanduser() if prompts else None, log_level=level)


def _with_env(raw: dict, env) -> dict:
    """RPLAB_* variables: enough to start without a file, and they win over the file."""
    raw = json.loads(json.dumps(raw))  # a private deep copy
    server = raw.setdefault("server", {})
    for name, key, cast in (("RPLAB_HOST", "host", str), ("RPLAB_PORT", "port", int)):
        if env.get(name):
            try:
                server[key] = cast(env[name])
            except ValueError:
                raise ConfigError(f"{name} must be a number") from None
    if env.get("RPLAB_TOKEN"):
        server.pop("token_env", None)
        server["token"] = env["RPLAB_TOKEN"]
    url, key = env.get("RPLAB_BASE_URL"), env.get("RPLAB_API_KEY")
    if url or key:
        providers = raw.setdefault("providers", {})
        name = raw.get("default_provider") or next(iter(providers), "default")
        table = providers.setdefault(name, {})
        if url:
            table["base_url"] = url
        if key:
            table.pop("api_key_env", None)
            table["api_key"] = key
    writer, helper = env.get("RPLAB_WRITER"), env.get("RPLAB_HELPER")
    if helper:
        defaults = raw.setdefault("defaults", {}).setdefault("roles", {})
        for role in ROLES:
            defaults.setdefault(role, {}).setdefault("model", helper)
    if writer and not raw.get("models"):
        raw["models"] = [{"id": "rplab", "writer": writer}]
    if env.get("RPLAB_PROMPTS_DIR"):
        raw["prompts_dir"] = env["RPLAB_PROMPTS_DIR"]
    if env.get("RPLAB_LOG_LEVEL"):
        raw["log_level"] = env["RPLAB_LOG_LEVEL"]
    return raw


def load(path: str | None = None, env=None) -> Config:
    """Read `path`, else $RPLAB_CONFIG, else ./rplab.toml when it exists, else the environment alone."""
    env = os.environ if env is None else env
    chosen = path or env.get("RPLAB_CONFIG")
    file = Path(chosen).expanduser() if chosen else Path("rplab.toml")
    raw: dict = {}
    if file.is_file():
        try:
            raw = tomllib.loads(file.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, UnicodeDecodeError) as exc:
            raise ConfigError(f"{file}: {exc}") from None
    elif chosen:
        raise ConfigError(f"{file} does not exist")
    raw = _with_env(raw, env)
    prompts = raw.get("prompts_dir")
    if isinstance(prompts, str) and prompts and not Path(prompts).expanduser().is_absolute() and file.is_file():
        raw["prompts_dir"] = str(file.parent / prompts)
    return from_dict(raw, env)
