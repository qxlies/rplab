# How it works

A reply has three stages: prepare a note, write the reply, prepare the next turn.

## 1. The note

The writer receives the client's messages as they came, plus one more message with a private note. It goes after the
history, and before an unfinished assistant message if there is one, so the writer still continues that text.

The note has up to four parts.

**Rules.** Each system message of the prompt (main prompt, character card, persona, lorebook entry, author's note) is
read once by the `cards` role and turned into a card: a list of separate rules and facts, with exact wording,
conditions and scope. The cards of the current prompt are joined into one numbered list, D1, D2 and so on for rules and
F1, F2 for facts. A lorebook entry that appears later adds one card; the others stay. Cards are made in the background,
so the first reply with a new prompt goes out without them (`cards_wait_s` changes that). Blocks shorter than 300
characters get no card.

**Scene.** The `state` role writes a short summary of the current branch: places, positions, objects, injuries,
promises, who witnessed what. Facts carry the number of the message they come from. It stops before the user's newest
message, because it is usually made before that message exists.

**Record.** A form with five sections: rules in force, state of the branch, what the newest message asks for, decisions
for this reply, and checks. This is the plan. The *planner* described below fills it in.

**Reminders.** How to use the record without copying its style, the choices left to the user (`reserve`), and your own
lines (`writer_options.notes`).

A part whose helper failed or ran out of time is left out. The reply is written anyway.

## 2. Planners

`pipeline.planner` decides who fills in the record and when.

| Planner | What happens | Planning calls before the reply |
| --- | --- | --- |
| `split` | the record is prepared after the previous reply, then a short update fits it to the new message | 1 short |
| `direct` | the `planner` role writes the whole record for each reply | 1 long |
| `self` | the writer fills in the record in a call of its own | 1 long |
| `inline` | the writer fills in the record at the start of its reply, and RP Lab removes it from the text | 0 |
| `steer` | the writer is asked to go through the form in its own reasoning | 0 |
| `none` | no record; the rules and the scene stay | 0 |

`split` is the default. In detail:

1. After a reply is delivered, `planner` fills in the parts of the record that do not depend on the next message.
2. When the message arrives, `delta` reads the prepared record and the end of the chat. It answers either `KEEP_AHEAD`
   with the missing parts, or `REPLACE_AHEAD` with a whole new record when the message corrects or cancels something.
   With a replacement the writer never sees the old one.
3. If nothing was prepared (first message, an edited history, an instruction placed after the last message), `cold`
   writes a whole record at once.

A record that could not be updated is dropped, because it might ask for something the user has just called off.
Incomplete records are dropped too: a record in the default form must have both markers and all the sections, in order
and filled in.

For a model that reasons well, `steer` is the cheapest planner that still uses the form.

## 3. Finding the prepared work

Prepared records and summaries are stored under a fingerprint of the user, the prompt blocks and the whole history. The
next request finds them when its history is the same with the reply added.

Chat apps with a limited context drop old messages, so the history they send can start later than before. RP Lab
remembers the replies it wrote. If the newest reply in a request is one of them and the messages before it match the
end of the known history, the prepared work is reused and its message numbers are shifted. If the record refers to a
message that is no longer there, it is made again.

Changes in older messages, in the prompt or in the settings of a helper make a different fingerprint, so an outdated
plan is not used. Records and summaries are not shared between users. A card is made from one prompt block and nothing
else in the chat, so identical blocks share one.

**Rerolls.** Asking for another version of a reply sends the same history again. After the second version RP Lab
prepares the part of the plan that all further versions can share.

**Failures.** If the writer fails after the plan is ready, the same request within 90 seconds reuses the plan.

## 4. The reply

The writer's text is passed on as it arrives. Before any text is visible, a failed or empty attempt is repeated within
`attempts` and `retry_budget_s`. After that a repeat would show the beginning twice, so the error goes to the client.

If the provider rejects a setting that the model does not support, RP Lab replaces it with the closest accepted value
or removes it and asks again. If it refuses the request because of its content, there is one attempt without the note,
with the client's own messages only.

Reasoning models count their hidden thinking against `max_tokens`. RP Lab adds `reasoning_allowance` to the client's
cap and stops the visible text at the original one, estimated at `chars_per_token` characters per token. Set the
allowance to 0 to pass the cap on unchanged.

**Checks** are off by default. With `checks = "repair"`, rules that can be counted (paragraphs, words, required or
forbidden text) are measured in the finished reply. A reply that breaks some is rewritten once, and the new version is
used only if it breaks fewer. This has to see the whole reply first, so streaming clients get it in one piece. With
`checks = "check"` the reply is streamed as usual, then measured, and only the counts go to the log.

## 5. Where the code is

| File | What it does |
| --- | --- |
| `server.py` | HTTP, access, request presets, streaming, error messages |
| `pipeline.py` | the flow above |
| `client.py` | calls to providers, retries, fallbacks, setting adaptation |
| `messages.py` | reading a request, rendering the conversation for a helper |
| `history.py` | fingerprints, matching a request to prepared work, shifting numbers |
| `record.py` | the form, its validation, reading an update |
| `cards.py`, `checks.py` | rule cards and the ledger; measurable rules |
| `store.py`, `jobs.py` | in-memory caches, helpers with a deadline |
| `config.py`, `prompts.py` | settings and prompt files |
