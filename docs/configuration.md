# Configuration

RP Lab reads the file given with `-c`, else `$RPLAB_CONFIG`, else `rplab.toml` in the current directory.
[examples/full.toml](../examples/full.toml) shows every setting with a comment. A misspelled setting is an error, so
nothing is ignored silently. Check a file without calling any model:

```bash
rplab check --offline -c rplab.toml
```

## Models and roles

Each `[[models]]` entry is a model id that clients see. It has a `writer` and may override anything from `[defaults]`.

```toml
[[models]]
id = "story"
writer = "vendor/writer-model"
reserve = ["dialogue", "thoughts"]
```

Six roles do the preparation. A role without a `model` is done by the writer.

| Role | Job | Suits it |
| --- | --- | --- |
| `planner` | the record, after each reply (`split`) or before it (`direct`) | a careful model; under `split` it works while the user reads |
| `delta` | the update for the newest message | a fast model: the reply waits for it |
| `cold` | a whole record when nothing was prepared | a fast model: the reply waits for it |
| `state` | the scene summary | a fast model that is good with facts |
| `cards` | one reading of each prompt block | any model with reliable JSON |
| `checks` | turns rules into measurements, when `checks` is on | the same |

A role accepts:

- `model` and `provider`;
- `effort`: `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or `""` to send none;
- `params`: any extra fields for its requests;
- `fallbacks`: models to try in order when the first one fails;
- `max_tokens`, which also has to cover the model's reasoning;
- `style`, for `cold` and `delta` only.

The styles of `cold` are `full` (the plain form), `framed` (with guidance on filling it in), `concise` (300 to 500
words) and `compact` (a stricter short format). `framed` switches to `concise` by itself after a record that came out
too long, and when `helper_budget_s` is 15 or less. The styles of `delta` are `standard`, `plain` and `compact`.

Clients can also use a writer that is not in the file, as `rplab/<model id>`, with the settings from `[defaults]`. Turn
that off with `dynamic_models = false`.

## Wishes

| Setting | Effect |
| --- | --- |
| `plan_note` | your own words for the planner: pace, tone, what to watch for |
| `wishes` | ready-made emphasis: `scene` (positions and knowledge), `voice` (manner of speech), `plot` (consequences and pace) |
| `reserve` | choices the writer leaves to the user's character: `actions`, `dialogue`, `thoughts` |

The models are told that the chat's own prompt wins over all three.

## Generation settings

The client's settings are passed on. `defaults` fills in those the client did not send, `set` replaces them.
`reasoning_effort`, `reasoning` and `thinking` count as one setting, and so do `max_tokens` and
`max_completion_tokens`: a value in `set` removes the client's other spelling.

```toml
[[models]]
id = "story"
writer = "vendor/writer-model"
defaults = { temperature = 0.9 }
set = { reasoning_effort = "low" }
```

## Providers

```toml
default_provider = "main"

[providers.main]
base_url = "https://openrouter.ai/api/v1"
api_key_env = "RPLAB_API_KEY"

[providers.local]
base_url = "http://127.0.0.1:11434/v1"
```

Refer to a model of another provider as `{ provider = "local", model = "my-model" }`. A secret can be given as a value
(`api_key`, `token`) or as the name of an environment variable (`api_key_env`, `token_env`).

## Access

By default the server listens on this computer only and needs no token. With any other `host` it refuses to start
without one.

```toml
[server]
host = "0.0.0.0"

[server.tokens]
ann = { token_env = "ANN_TOKEN" }
bob = { token_env = "BOB_TOKEN" }
```

RP Lab speaks plain HTTP. Put it behind a reverse proxy with TLS before you open it to the internet, and let the proxy
stream (`proxy_buffering off` in nginx).

If your own application stands in front, give it one token, set `trust_user_header = true` and send the user's id in
`X-RPLab-User`. Requests without the header are served, but do not reuse anything prepared.

Every client with a token spends your provider's money. For people you do not know, turn off `dynamic_models` and
`allow_request_presets` so that they can use only the models you chose.

## Environment variables

They win over the file, except for the two that only fill gaps.

| Variable | Meaning |
| --- | --- |
| `RPLAB_CONFIG` | path to the file |
| `RPLAB_BASE_URL`, `RPLAB_API_KEY` | the default provider |
| `RPLAB_WRITER` | creates one model, `rplab`, if the file has none |
| `RPLAB_HELPER` | the model for every role that has none in `[defaults.roles]` |
| `RPLAB_HOST`, `RPLAB_PORT`, `RPLAB_TOKEN` | the server |
| `RPLAB_PROMPTS_DIR`, `RPLAB_LOG_LEVEL` | prompt files, log level |

## Recipes

**No extra calls.** One model that reasons well:

```toml
[defaults.pipeline]
planner = "steer"
scene_summary = false
ledger = false
```

**A reply that never waits long.** Twelve seconds at most for the preparation:

```toml
[defaults.pipeline]
helper_budget_s = 12
```

**No work in the background.** The plan and the summary are made when a message arrives:

```toml
[defaults.pipeline]
prepare_next = false
```

**One careful plan for every reply**, without the two steps:

```toml
[defaults.pipeline]
planner = "direct"
```

**A provider that wants the system message first.** Some models reject or ignore a system message after the history:

```toml
[defaults.writer_options]
note_role = "append"
```
