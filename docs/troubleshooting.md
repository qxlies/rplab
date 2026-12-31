# Troubleshooting

Start with `rplab check`. It calls each configured model and shows the provider's error.

Each reply leaves one line in the log, for example:

```
model=story writer=vendor/writer-model status=ok finish=stop chars=1240 total_ms=9120 planner=split cards_pending=0 plan_match=exact ...
```

| In the log | Meaning |
| --- | --- |
| `plan_match=exact` | the plan prepared after the last reply was used |
| `plan_match=lineage` | the same, although the app had dropped old messages |
| no `plan_match` | nothing suitable was prepared, so a whole plan was made |
| `planner_failed=cold: timeout` | the helper needed longer than `helper_budget_s`; the reply had no plan |
| `planner_failed=` with `oversize`, `order_or_empty` or `bad_tail` | the helper's record was too long or incomplete |
| `cards_pending=2` | two prompt blocks have no card yet |
| `note_dropped=True` | the provider refused the request with the note and got it without |
| `writer_retries=1` | the first attempt failed before any text |

**Replies start slowly.** Look at `prepare_ms`. Choose faster models for `delta`, `cold` and `state`, lower their
`effort`, or lower `helper_budget_s`. If `plan_match` is missing on ordinary turns, the app changes something in the
history each time, such as a clock or a random macro in the prompt. Remove it, or move it into a system message after
the chat: the scene summary can then be reused, though the plan is still made anew.

**The plan fails every time.** Small models may not keep to the form. Try a stronger model for `planner` and `cold`, or
`planner = "steer"`. Reasoning models can spend all of `max_tokens` on thinking: raise it for that role or lower
`effort`.

**The reply is empty or cut.** The writer used its limit on reasoning. Raise `max_tokens` in the app, raise
`reasoning_allowance`, or lower the reasoning effort.

**The provider rejects the messages.** Some models take a system message only at the beginning. Set
`note_role = "append"`.

**The writer mentions the note or a plan.** Try `note_role = "append"` or `voice_note = false`, and check that the
chat's own preset does not ask the model to show its thinking.

**The server stops with "set server.token".** It was told to accept connections from other machines. See
[Access](configuration.md#access).
