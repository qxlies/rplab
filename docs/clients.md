# Clients

Any app that lets you enter the address of an OpenAI-compatible API can use RP Lab.

## SillyTavern

1. Start RP Lab on the same computer: `rplab serve`.
2. In SillyTavern open **API Connections** and choose **Chat Completion** as the API.
3. As the source choose **Custom (OpenAI-compatible)**.
4. Set the endpoint to `http://127.0.0.1:8090/v1`. Enter the server's token as the API key, if you set one.
5. Connect and choose a model from the list, or type `rplab/<model id>`.

Menu names may differ a little between versions.

If SillyTavern runs in Docker, `127.0.0.1` is its own container. Use `http://host.docker.internal:8090/v1`, and give
RP Lab `host = "0.0.0.0"` with a token.

Keep streaming on. A plan can take a while, and RP Lab keeps the connection open with SSE comments meanwhile. Without
streaming the app has to wait silently and may give up first.

If a preset already makes the model plan inside the reply (a "thinking" block with a checklist), consider turning that
part off: the two plans repeat each other.

To try settings without editing the server's file, use **Additional Parameters → Include Body Parameters**:

```yaml
rplab:
  pipeline:
    planner: direct
  reserve:
    - dialogue
    - thoughts
```

## Web apps

A page that calls the API from the browser needs permission for its address:

```toml
[server]
cors_origins = ["https://chat.example"]
```

## Python

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8090/v1", api_key="unused")
stream = client.chat.completions.create(
    model="my-roleplay",
    messages=[{"role": "system", "content": "You play Mira, a lighthouse keeper."},
              {"role": "user", "content": "I knock on the door."}],
    stream=True,
)
for chunk in stream:
    if chunk.choices:
        print(chunk.choices[0].delta.content or "", end="")
```

Send the whole history each time and keep the replies as they came. That is how RP Lab recognises the chat and finds
what it has prepared.
