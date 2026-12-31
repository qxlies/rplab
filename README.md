# RP Lab

RP Lab sits between your roleplay chat and the model that writes the replies. Before each reply it reads the
prompt and the conversation, works out what this reply has to respect, and hands the writer a short private note.
Your chat app sees an ordinary OpenAI-compatible API.

The note answers questions a model tends to lose track of in a long chat:

- which of the prompt's rules apply to this reply, and which have expired or been corrected;
- where everyone is, what they hold, what has only been attempted and what has really happened;
- who knows what, and who should not know it yet;
- what the last message asks for, where the reply should stop, and what belongs to the user's character.

Your messages go to the writer as your app sent them. The note is added next to them.

```
 chat app ──► RP Lab ──► helper models: rules, scene, plan
                 │
                 └─────► writer model: your messages + the note ──► reply
                                                                     │
              the next turn is prepared while you read the reply ◄───┘
```

It works with any provider that has a `/chat/completions` endpoint, hosted or local, and you choose a model for
every job. It needs Python 3.11 or newer and nothing else.

## Quick start

```bash
pip install .
rplab init
```

Open `rplab.toml`, set the provider's address and your model ids, and put the key in the `RPLAB_API_KEY`
environment variable. Then:

```bash
rplab check
rplab serve
```

`rplab check` calls every configured model once and tells you which ones do not answer. Without installing, use
`python3 -m rplab` in place of `rplab`.

A file is optional. These four variables are enough to start; clients then see one model called `rplab`:

```bash
export RPLAB_BASE_URL=https://openrouter.ai/api/v1
export RPLAB_API_KEY=...
export RPLAB_WRITER=vendor/writer-model
export RPLAB_HELPER=vendor/fast-model
rplab serve
```

With Docker, copy `.env.example` to `.env`, fill it in, and run `docker compose up -d`.

## Connect a client

| Setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8090/v1` |
| API key | the server's token, or anything when no token is set |
| Model | an `id` from your configuration, or `rplab/<any model id of your provider>` |

[docs/clients.md](docs/clients.md) has the steps for SillyTavern and other apps.

To see the note itself, without writing a reply:

```bash
rplab prepare examples/request.json
```

## What it costs

The preparation is made of separate model calls that your provider bills like any others. With the default settings:

| When | Calls besides the reply |
| --- | --- |
| Before the first reply | one plan |
| Before the usual next reply | one short update of the plan |
| Before a reply after older messages were edited | one plan and one scene summary |
| After each reply, in the background | one plan and one scene summary for the next turn |
| Once per long prompt block | one reading of the block |

Each of these calls reads much of the conversation, so use a small, fast model for the helpers. The reply waits for the
preparation for at most `helper_budget_s` seconds, 90 by default, and is then written with whatever is ready.
[The recipes](docs/configuration.md#recipes) have cheaper and faster setups, down to one that makes no extra calls.

## Privacy

RP Lab keeps plans, summaries and rule cards in memory and forgets them when it stops. It writes no conversation to
disk and sends nothing anywhere except to the providers you configure. The log has timings, sizes and outcomes. It
also has the text of errors returned by the writer's provider, and some providers quote the request in those.

## Documentation

- [How it works](docs/how-it-works.md)
- [Configuration](docs/configuration.md), with every setting in [examples/full.toml](examples/full.toml)
- [Clients](docs/clients.md)
- [HTTP API](docs/api.md)
- [Changing the prompts](docs/prompts.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Contributing](CONTRIBUTING.md)
- [Кратко по-русски](README.ru.md)

## License

[MIT](LICENSE)
