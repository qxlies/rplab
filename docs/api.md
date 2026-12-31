# HTTP API

| Method and path | What it does |
| --- | --- |
| `POST /v1/chat/completions` | a reply, whole or streamed |
| `GET /v1/models` | the configured model ids |
| `GET /health` | `{"ok": true}`; needs no token |

When tokens are configured, send one as `Authorization: Bearer <token>`.

## Requests

The body is that of OpenAI's chat completions: `model`, `messages`, `stream` and the usual generation settings,
including `top_k`, `min_p`, `repetition_penalty` and `reasoning_effort`. Unknown fields are ignored. Images and other
parts go to the writer; helpers only see that there was an attachment. `tools`, `functions` and `n` above 1 are refused.

A final assistant message is text to continue. Add `"prefix": true` to it to tell the planner that it is an unfinished
draft.

## Settings for one request

Unless `allow_request_presets` is off, a request can carry its own settings in an `rplab` object:

```json
{
  "model": "story",
  "messages": [{"role": "user", "content": "..."}],
  "rplab": {
    "plan_note": "Slow burn. Leave room to react.",
    "reserve": ["dialogue", "thoughts"],
    "roles": {"cold": {"model": "vendor/fast-model", "effort": "low"}},
    "pipeline": {"helper_budget_s": 20}
  }
}
```

The same JSON can be sent base64url-encoded in the `X-RPLab-Preset` header, for apps that can add headers but not body
fields. The header wins over the body.

| Key | What it may contain |
| --- | --- |
| `writer` | a model id; needs `dynamic_models` |
| `defaults`, `set` | generation settings |
| `plan_note`, `wishes`, `reserve` | as in the configuration |
| `roles` | `model` (needs `dynamic_models`), `effort`, `params`, `style` for each role |
| `pipeline` | `planner`, `ledger`, `scene_summary`, `cold_planner`, `helper_budget_s` (can only be lowered), `checks`, `concise_over_chars`, `opening_exchanges` |

## Responses

Both forms follow OpenAI's. `usage` is the writer's own, including the note. Helper calls are not part of it.

A stream starts at once with an empty delta. `: keep-alive` comments follow while the reply is being prepared. Reasoning
is not passed on. If the reply fails, the stream ends with an event that has an `error` object, then `[DONE]`.

| Status | Meaning |
| --- | --- |
| 400 | the request or a setting is wrong, or the writer's provider rejected it |
| 401 | the token is missing or wrong |
| 404 | unknown model or path |
| 411, 413 | no `Content-Length`; the body is too large |
| 500 | an unexpected error; see the server's log |
| 502 | the writer failed; the message says what to try |
| 503 | the server is stopping |
