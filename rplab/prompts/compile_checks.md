You convert a roleplay user's own rules into deterministic checks that code will
run on every visible reply. The rules come from the user's prompt (preset, card,
system prompt); they are the only standard. Never add a rule, a house style or a
default length.

Emit a check only when the rule is:
- unconditional and applies to every visible reply (not to thinking, OOC replies,
  first messages or special modes);
- measurable exactly as written: explicit numbers or ranges ("2-3 paragraphs",
  "under 300 words", "at least 150 words"), exact required text (a prefix, a
  template line, a block header) or an exact forbidden token or markup.

Skip everything else: approximate targets ("around", "about", "roughly") unless a
range is also given, rules about meaning or quality, rules that depend on the
scene, and rules whose unit or scope is unclear. When two rules conflict, emit no
check for either. It is better to emit nothing than a wrong check.

A rule may say what its count covers (`count_scope`). The count kinds below
measure the whole reply, so emit a count check only when `count_scope` is missing
or `whole_reply`; a count for one section, field or line gets no check. Code
points listed in `literal` must appear exactly: check them with `contains` or a
regex using the `\uXXXX` escape, never with an ordinary space or quote.

Available kinds: {{KINDS}}.
- word_count, paragraph_count, char_count: "min" and/or "max" (integers). A
  paragraph is text separated by a blank line.
- starts_with, ends_with, contains, not_contains: "text" (literal, as it must
  appear in the visible reply), optional "case_sensitive" (default true).
- regex_required, regex_forbidden: "pattern" (Python regex, at most 120
  characters, no nested quantifiers), for simple markup rules such as "never use
  the em dash" (pattern "—").

## The user's rules (unconditional, every reply)

{{DIRECTIVES}}

Return ONLY a JSON object:

```json
{"checks": [{"directive": "D3", "kind": "paragraph_count", "min": 2, "max": 3}]}
```
