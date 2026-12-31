# Contributing

The package has no dependencies, on purpose. The tests start a scripted provider on a local port, so they need no key
and no network.

```bash
python3 -m unittest discover -s tests -t .
```

```bash
uvx ruff check .
```

For a change of a prompt, show the output of `rplab prepare` before and after for a conversation you wrote yourself.
Please never attach other people's chats to an issue or a pull request, and remove keys from logs and configurations.

Report a security problem privately to the maintainers and not in a public issue.
