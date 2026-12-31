# Changing the prompts

The instructions for the helpers and the writer are text files in [rplab/prompts](../rplab/prompts). To change some,
copy only those files into a directory of your own, keep their names, and point RP Lab at it:

```toml
prompts_dir = "prompts"
```

A relative path starts from the configuration file. Files you did not copy come from the package. A file with an
unknown name is an error. Restart the server after an edit.

| File | Used for |
| --- | --- |
| `record.txt` | the form of the record |
| `turn_checks.md` | the checklist shared by the planning prompts |
| `plan.md`, `plan_continuation.md` | a whole record, for an answer or for a continuation |
| `plan_ahead.md`, `record_ahead.md` | the part prepared before the user's message |
| `delta.md`, `delta_plain.md`, `delta_compact.md` | the update and its styles |
| `record_framed.md`, `record_concise.md`, `record_compact.md` | the styles of the `cold` role |
| `plan_self.md`, `plan_steer.md`, `plan_inline.md` | the planners of the same names |
| `state_ahead.md`, `state_opening.md` | the scene summary; the second one for the first `opening_exchanges` |
| `note_header.md`, `note_voice.md`, `note_speech.md`, `note_draft.md` | what the writer reads around the plan |
| `turn_answered.md`, `turn_no_user.md` | turns without a new user message |
| `block_card.md` | reading a prompt block |
| `compile_checks.md`, `repair.md` | measurable rules and the rewrite |

RP Lab fills in the placeholders in double braces and capitals. Keep the ones a file has. `{{user}}` and `{{char}}` are
left alone.

## Your own form

`record.txt` can be any text. If it follows this pattern, RP Lab can tell a complete record from a cut one:

```
MY_PLAN
A. GOAL
what this reply has to achieve
B. VOICE
how each speaker sounds now
END_MY_PLAN
```

The first and last lines are names in capitals with an underscore. A heading is a letter, a dot and a title in
capitals. Use the letters in order. `record_ahead.md` refers to sections A to E by letter, so adapt it too.

Without the pattern, RP Lab cannot check that a record is complete.

To see the result of a change, compare the note before and after:

```bash
rplab prepare examples/request.json -c rplab.toml
```
