"""Prepare a reply, write it, and get ready for the next turn.

The client's messages and settings are never rewritten. The writer receives them as they came, plus one
private note: the prompt's own rules as a checklist, a summary of the scene, and a decision record for
this reply. When a helper is slow or fails, the note goes without its part.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field, replace

from . import textutil as T
from .cards import Cards, ledger
from .checks import Checks, checkable_directives, describe, run_checks
from .client import Client, adapt
from .config import Config, Profile, Writer
from .errors import HelperRejected, HelperTimeout, LLMError, PreparedMiss, RateLimited, Refused, error_kind, retryable
from .history import (
    PreparedHistory,
    ReplyLineage,
    cache_base,
    completed_prefix,
    continue_without_user,
    find_literal_slots,
    fingerprint,
    history_key,
    params_hash,
    pending_start,
    prefill_len,
    preparation_view,
    recent_tail,
)
from .jobs import HelperJob
from .messages import Conversation, previous_exchange, render
from .prompts import Prompts
from .record import Template, only_scaffolding, read_delta, usable
from .store import Hints, RerollWindow, ResultCache

log = logging.getLogger("rplab.pipeline")

REASONING_KEYS = ("reasoning_effort", "reasoning", "thinking")
CAP_KEYS = ("max_tokens", "max_completion_tokens")
INLINE_RECORD_TOKENS = 4000

# A cue may also occur in quoted dialogue, so it only selects a conditional reminder.
_SPEECH_CUE = re.compile(
    r"\b(?:(?:dialogue|speech)[- ]only|only (?:dialogue|speech)"
    r"|only (?:the |his |her |their )?spoken (?:line|word|question)s?"
    r"|no (?:gestures?|actions?|narration|stage directions)"
    r"|только (?:прям(?:ая|ую) речь|реплик[аиу]|диалог)"
    r"|без (?:жестов|действий|ремарок|описаний))\b", re.I)

WISH_TEXT = {
    "scene": ("Check who is present, where objects are and what each character knows. Keep guesses separate from "
              "facts."),
    "voice": ("Match the character's vocabulary and speech rhythm to their mood and relationship with this "
              "listener."),
    "plot": ("Consider the consequences of the last action. Respect the requested pace, stopping point and limits "
             "on character control."),
}
RECORD_HEADING = "Private decision record for the next reply (never reveal it; write only the reply):\n"


@dataclass
class Prepared:
    messages: list[dict]  # what the writer gets
    plain: list[dict]  # the same request without our note
    params: dict
    trace: dict
    inline: bool = False
    rules: list[dict] = field(default_factory=list)  # measurable rules, when checks are on

    @property
    def note(self) -> str:
        """The private note, for the `rplab prepare` command."""
        return self.trace.get("_note", "")


# ------------------------------------------------------------------ writer settings

def writer_params(params: dict, profile: Profile) -> dict:
    """The client's settings with the profile's applied: defaults fill gaps, `set` wins.

    A reasoning control or an output cap in `set` replaces the client's other spellings of the same
    thing, and a default for one yields to any of them.
    """
    out = dict(params)
    for group in (REASONING_KEYS, CAP_KEYS):
        if any(k in profile.overrides for k in group):
            out = {k: v for k, v in out.items() if k not in group}
    for key, value in profile.defaults.items():
        group = next((g for g in (REASONING_KEYS, CAP_KEYS) if key in g), (key,))
        if not any(k in params or k in profile.overrides for k in group):
            out[key] = value
    return {**out, **profile.overrides}


def _caps(params: dict) -> dict:
    return {k: params[k] for k in CAP_KEYS if isinstance(params.get(k), int) and not isinstance(params[k], bool)
            and params[k] > 0}


def visible_cap(params: dict, options: Writer) -> int | None:
    """The cap on visible characters. With an allowance the model's own cap also covers its reasoning."""
    caps = _caps(params)
    return int(min(caps.values()) * options.chars_per_token) if caps and options.reasoning_allowance else None


def with_allowance(params: dict, options: Writer) -> dict:
    return {**params, **{k: v + options.reasoning_allowance for k, v in _caps(params).items()}}


# ------------------------------------------------------------------ text filter

class AnalysisFilter:
    """Drops a leading <analysis>…</analysis> record from a text stream (the inline planner only)."""

    OPEN = "<analysis>"
    CLOSE = re.compile("</analysis>", re.I)

    def __init__(self, passthrough: bool = False):
        self.buf = ""
        self.mode = "pass" if passthrough else "undecided"

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        if self.mode == "undecided":
            start = T.visible_start(self.buf)
            if start.lower().startswith(self.OPEN):
                self.mode, self.buf = "analysis", start[len(self.OPEN):]
            elif len(start) >= len(self.OPEN) or not self.OPEN.startswith(start.lower()):
                self.mode = "pass"
        if self.mode == "analysis":
            close = self.CLOSE.search(self.buf)
            if not close:
                self.buf = self.buf[-len("</analysis>"):]
                return ""
            self.mode, self.buf = "separator", self.buf[close.end():]
        if self.mode == "separator":
            self.buf = T.after_record(self.buf)
            if self.buf.strip():
                self.mode = "pass"
        if self.mode == "pass":
            out, self.buf = self.buf, ""
            return out
        return ""

    def tail(self) -> str:
        """What is left when the text ended before it could be told apart."""
        return self.buf if self.mode == "undecided" else ""


class Pipeline:
    def __init__(self, config: Config, client: Client | None = None):
        self.config = config
        self.client = client or Client(config)
        self.prompts = Prompts(config.prompts_dir)
        self.template = Template.parse(self.prompts.raw("record.txt"))
        limit = config.base.pipeline.cache_entries
        self.cards = Cards(self.client, self.prompts, config.base.pipeline.cards_cache_mb * 2**20)
        self.checks = Checks(self.client, self.prompts, limit)
        self.states = ResultCache(limit)
        self.plans = ResultCache(limit)
        self.lineage = ReplyLineage(limit)
        self.rerolls = RerollWindow()
        self.oversized = Hints()

    def _prompt(self, name: str, profile: Profile, **values) -> str:
        o = profile.pipeline
        return self.prompts.get(name, MAX_RECORD_CHARS=o.max_record_chars, MAX_DELTA_CHARS=o.max_delta_chars,
                                **self.template.placeholders(), **values)

    # ---------------------------------------------------------------- cache keys

    def _plan_key(self, profile: Profile, view: Conversation, base: str) -> str:
        """A record depends on the form, the planner, the wishes, the prompt's blocks and the history."""
        return "plan:" + params_hash([self.template.id, profile.roles["planner"].identity(), record_note(profile),
                                      profile.pipeline.max_record_chars, profile.pipeline.max_context_chars,
                                      [m.hash for m in view.system_blocks]]) + ":" + base

    def _state_key(self, profile: Profile, opening: bool, base: str) -> str:
        return "state:" + params_hash([profile.roles["state"].identity(), opening, profile.pipeline.max_state_chars,
                                       profile.pipeline.max_context_chars]) + ":" + base

    # ---------------------------------------------------------------- before the reply

    def prepare(self, c: Conversation, messages: list[dict], profile: Profile, retry=None) -> Prepared:
        """Build the writer's request."""
        o, w = profile.pipeline, profile.writer_options
        started = time.monotonic()
        deadline = started + o.helper_budget_s if o.helper_budget_s > 0 else None
        c = replace(c, params=writer_params(c.params, profile))
        trace: dict = {"planner": o.planner}
        blocks = c.system_blocks
        cards: dict[str, dict] = {}
        if o.ledger or o.checks != "off":
            wait = o.cards_wait_s if deadline is None else min(o.cards_wait_s, o.helper_budget_s)
            trace["cards_pending"] = self.cards.request(blocks, profile, wait)
            cards = self.cards.read(blocks, profile)
        rules, facts, labels = _ledger(c, cards)
        view = preparation_view(c)
        explicit_draft = c.messages[-1].prefix
        latest = c.last_user
        has_history = bool(view.messages and view.messages[-1].role == "assistant")
        answered = has_history and (latest is None or view.messages[-1].idx > latest.idx)
        turn_note = ""
        if latest is None:
            turn_note = "\n\n" + self.prompts.get("turn_no_user.md")
        elif answered:
            turn_note = "\n\n" + self.prompts.get("turn_answered.md")
        rendered = render(c, o.max_context_chars, labels, include_last_user_marker=not turn_note,
                          preserve_from=pending_start(c), restore_clipped=True)

        note = [self.prompts.get("note_header.md")]
        if o.ledger:
            note.append("Rules from the user's prompt. Check which apply now. Do not repeat a one-time step already "
                        "completed on this branch. Check exact wording against the original.\n" + rules)

        plan = _PlanRun(self, c, messages, profile, deadline, trace, view=view, rendered=rendered, rules=rules,
                        facts=facts, labels=labels, turn_note=turn_note, cards=cards, retry=retry)
        planner = o.planner
        if planner == "inline" and prefill_len(messages):
            # The writer continues the user's own text; a leading private record would break it.
            planner = "none"
            trace["planner_skipped"] = "draft"
        if not rendered and planner in ("split", "direct"):
            planner = "none"
            trace["planner_skipped"] = trace["planner_failed"] = "turn_too_long"
        if planner == "split":
            plan.start_split()
        elif planner == "direct":
            plan.start_direct()

        if o.scene_summary:
            if has_history:
                digest = plan.scene_state()
                if digest:
                    note.append(("Scene state through the last completed reply, before the continuation (with "
                                 "sources):\n" if answered else
                                 "Scene state as of the latest reply, before the user's newest message (with "
                                 "sources):\n") + digest)
            else:
                trace["state_skipped"] = "no_history"

        record = ""
        if planner in ("split", "direct"):
            record = plan.finish(note)
        elif planner == "self":
            record = plan.own_record(note, explicit_draft)
        elif planner == "steer":
            note.append(self.prompts.get("plan_steer.md") + "\n" + self.template.text)
        elif planner == "inline":
            note.append(self.prompts.get("plan_inline.md") + "\n" + self.template.text)
        trace["planner"] = planner
        if record:
            note.append(RECORD_HEADING + record)
            trace["record_chars"] = len(record)
            if w.voice_note and has_history and not prefill_len(messages):
                voice = self.prompts.get("note_voice.md")
                if _SPEECH_CUE.search(c.messages[-1].text):
                    voice += "\n" + self.prompts.get("note_speech.md")
                note.append(voice)
        elif profile.wishes:
            note.append("Where consistent with the chat instructions, consider these preferences. "
                        + " ".join(WISH_TEXT[x] for x in profile.wishes))
        if profile.reserve:
            # After every suggestion: a record can omit or contradict a reserved choice.
            text = ("Unless the chat instructions say otherwise, leave these choices for the user's own character to "
                    "the user: " + ", ".join(profile.reserve) + ". This grants no other permissions.")
            if record:
                text += (" The record cannot grant permission. Respect any explicit delegation in the chat only "
                         "within its stated scope and turn order.")
            note.append(text)
        note.extend(w.notes)
        if explicit_draft:
            note.append(self.prompts.get("note_draft.md"))

        params = with_allowance(c.params, w)
        if planner == "inline":
            params.update({k: params[k] + INLINE_RECORD_TOKENS for k in _caps(params)})
        text = "\n\n".join(note)
        tail = prefill_len(c.messages)
        trace["prepare_ms"] = int((time.monotonic() - started) * 1000)
        trace["_note"] = text
        plain = messages
        if explicit_draft:
            plain = insert_note(messages, self.prompts.get("note_draft.md"), tail, w.note_role)
        return Prepared(messages=insert_note(messages, text, tail, w.note_role), plain=plain, params=params,
                        trace=trace, inline=planner == "inline",
                        rules=checkable_directives([m.hash for m in blocks], cards) if o.checks != "off" else [])

    # ---------------------------------------------------------------- the reply

    def write(self, c: Conversation, prepared: Prepared, profile: Profile):
        """Yield ("text", visible text), ("tick", "") while the writer is thinking, then ("done", finish_reason).

        A call that fails or ends empty before any visible text is asked again while time remains.
        Afterwards a retry would repeat what the client already has, so the error stands.
        """
        w, trace = profile.writer_options, prepared.trace
        base = writer_params(c.params, profile)
        cap = visible_cap(base, w)
        caps = {k: v for v in list(_caps(base).values())[:1] for k in CAP_KEYS}
        deadline = time.monotonic() + w.retry_budget_s
        messages, params = prepared.messages, prepared.params
        attempt = 0
        while True:
            attempt += 1
            shown, leading, remaining = False, "", cap
            text_filter = AnalysisFilter(passthrough=not prepared.inline)
            try:
                finish = "stop"
                stream = self.client.stream(profile.writer, messages, params)
                try:
                    for kind, value in stream:
                        if kind == "done":
                            finish = value["finish_reason"]
                            trace["writer_usage"] = value["usage"]
                            break
                        visible = text_filter.feed(value) if kind == "content" else ""
                        if not shown:
                            # Hold back blank lines: an empty attempt must stay invisible.
                            leading += visible
                            visible = leading if T.has_visible_text(leading) else ""
                        if not visible:
                            yield "tick", ""
                            continue
                        if remaining is not None and len(visible) >= remaining:
                            shown = True
                            yield "text", visible[:remaining]
                            finish = "length"
                            break
                        if remaining is not None:
                            remaining -= len(visible)
                        shown = True
                        yield "text", visible
                finally:
                    stream.close()
                tail = text_filter.tail() if finish == "stop" else ""
                if not shown and T.has_visible_text(tail):
                    shown = True
                    yield "text", tail[:cap]
                if not shown:
                    if finish == "content_filter":
                        raise LLMError("content_filter")
                    if finish == "length":
                        raise LLMError("output limit: the reply was empty")
                    raise LLMError("the writer returned an empty reply")
                yield "done", finish
                return
            except LLMError as exc:
                error = str(exc)
                if shown or attempt >= w.attempts or time.monotonic() >= deadline or isinstance(exc, RateLimited):
                    raise
                changed = adapt(params, error, caps)
                if changed is not None:
                    params = changed
                    trace["writer_adapted"] = True
                elif (w.drop_note_on_refusal and messages is not prepared.plain and error_kind(error) == "content"):
                    messages = prepared.plain
                    trace["note_dropped"] = True
                elif not retryable(error):
                    raise
                else:
                    time.sleep(min(attempt, 3))
                trace["writer_retries"] = attempt
                log.info("writer attempt %d failed before any text (%s)", attempt, error_kind(error))
                yield "tick", ""

    def check(self, c: Conversation, prepared: Prepared, profile: Profile, reply: str) -> str:
        """Measure a finished reply; in repair mode, one rewrite, kept only if it breaks fewer rules."""
        mode, trace = profile.pipeline.checks, prepared.trace
        if mode == "off" or not T.has_visible_text(reply):
            return reply
        checks = self.checks.compile(prepared.rules, profile.roles["checks"])
        broken = run_checks(reply, checks)
        trace.update(checks=len(checks), checks_broken=len(broken))
        if not broken or mode != "repair":
            return reply
        problems = "\n".join(f"- {x}" for x in describe(broken))
        request = prepared.messages + [
            {"role": "assistant", "content": reply},
            {"role": "user", "content": self.prompts.get("repair.md", PROBLEMS=problems)}]
        parts, finish = [], ""
        try:
            for kind, value in self.client.stream(profile.writer, request, prepared.params):
                if kind == "content":
                    parts.append(value)
                elif kind == "done":
                    finish = value["finish_reason"]
        except LLMError as exc:
            log.info("the repair failed (%s)", error_kind(str(exc)))
            return reply
        text_filter = AnalysisFilter(passthrough=not prepared.inline)
        repaired = text_filter.feed("".join(parts)) + text_filter.tail()
        if (finish == "stop" and T.has_visible_text(repaired) and not prefill_len(c.messages)
                and len(run_checks(repaired, checks)) < len(broken)):
            trace["repaired"] = True
            return repaired
        return reply

    # ---------------------------------------------------------------- after the reply

    def precompute_next(self, c: Conversation, reply: str, profile: Profile) -> bool:
        """Prepare the next turn in the background, right after a reply was delivered."""
        o = profile.pipeline
        split = o.planner == "split"
        if not o.prepare_next or not T.has_visible_text(reply) or not (split or o.scene_summary):
            return False
        if not completed_prefix(c).messages and not continue_without_user(c):
            # A single message with a single answer is usually a one-off request, not a chat.
            if len(c.messages) < 2:
                return False
        c = replace(c, params=writer_params(c.params, profile))
        view = preparation_view(c, reply)
        opening = self._opening(view, profile)
        base = cache_base(view)
        # Registered before the work starts, so that a quick next turn waits for it.
        self.lineage.add(view.user, view.messages[-1].text, base, view)
        lock, snapshot = threading.Lock(), []

        def inputs():
            # Both workers need the same cards. Build the text once, in a worker.
            with lock:
                if not snapshot:
                    cards = self.cards.read(view.system_blocks, profile) if o.ledger else {}
                    rules, facts, labels = _ledger(view, cards)
                    snapshot.append((self._completed(view, labels, profile), rules, facts))
                return snapshot[0]

        planned = summarized = False
        if split:
            planned = self.plans.precompute(self._plan_key(profile, view, base),
                                            lambda: self._plan_ahead(*inputs(), profile), self._submit, "plan")
        if o.scene_summary:
            summarized = self.states.precompute(self._state_key(profile, opening, base),
                                                lambda: self._scene_state(inputs()[0], profile, opening),
                                                self._submit, "state")
        # The ordinary next turn always has the first claim on capacity.
        if planned and o.cold_planner and o.prepare_rerolls and c.user:
            self._prepare_reroll(c, profile)
        return planned or summarized

    def _submit(self, fn, name: str) -> bool:
        """Run speculative work if a slot is free. What is skipped is made on demand instead."""
        slots = self.client.precompute_slots
        if not slots.acquire(blocking=False):
            return False

        def run():
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 - the next turn can prepare on demand
                log.info("preparing the next turn (%s) failed: %s", name, _label(exc))
            finally:
                slots.release()

        try:
            threading.Thread(target=run, name=f"rplab-next-{name}", daemon=True).start()
        except RuntimeError:
            slots.release()
            return False
        return True

    def _prepare_reroll(self, c: Conversation, profile: Profile) -> None:
        """After a second answer to the same request, prepare the prefix its rerolls share."""
        prefix = preparation_view(c)
        if not prefix.messages or prefix.messages[-1].role != "assistant" or (
                c.last_user is None and not c.messages[-1].prefix):
            return
        blocks = [m.hash for m in prefix.system_blocks]
        if blocks != [m.hash for m in c.system_blocks]:
            return  # a trailing instruction belongs to this turn only
        key = self._plan_key(profile, prefix, cache_base(prefix))
        if self.plans.peek(key):
            return

        def work():
            if self.plans.peek(key):
                return
            cards = self.cards.read(prefix.system_blocks, profile) if profile.pipeline.ledger else {}
            rules, facts, labels = _ledger(prefix, cards)
            self.plans.offer(key, self._plan_ahead(self._completed(prefix, labels, profile), rules, facts, profile))

        self.rerolls.schedule((key, c.user, history_key(c)), self._submit, work)

    # ---------------------------------------------------------------- helper calls

    def _opening(self, view: Conversation, profile: Profile) -> bool:
        chat = [m.role for m in view.messages if m.role != "system"]
        return 0 < len(chat) <= 2 * profile.pipeline.opening_exchanges

    def _completed(self, view: Conversation, labels: dict, profile: Profile) -> str:
        text = render(view, profile.pipeline.max_context_chars, labels, include_last_user_marker=False,
                      preserve_from=pending_start(view), restore_clipped=True)
        if not text:
            raise HelperRejected("context")
        return text

    def _ask(self, role: str, prompt: str, profile: Profile):
        return self.client.complete(profile.roles[role], [{"role": "user", "content": prompt}])

    def _scene_state(self, history: str, profile: Profile, opening: bool) -> str:
        prompt = self._prompt("state_opening.md" if opening else "state_ahead.md", profile)
        text = usable(self._ask("state", prompt + "\n\n" + history, profile), profile.pipeline.max_state_chars)
        if only_scaffolding(text):
            raise HelperRejected("empty")  # a list of sources alone is not a summary
        return text

    def _plan_ahead(self, history: str, rules: str, facts: str, profile: Profile) -> str:
        """The parts of the record that do not depend on the user's next message."""
        guidance = "\n\n" + self._prompt("record_ahead.md", profile) if self.template.framed else ""
        prompt = (f"{self._prompt('plan_ahead.md', profile)}{record_note(profile)}\n\n{self.template.text}{guidance}"
                  f"\n\nThe user's rules (ledger):\n{rules}\n\nCanon facts:\n{facts}\n\n{history}")
        limit = profile.pipeline.max_record_chars
        text = usable(self._ask("planner", prompt, profile), limit)
        if problem := self.template.problem(text, limit):
            raise HelperRejected(problem)
        return text


class _PlanRun:
    """The helpers of one request."""

    def __init__(self, pipe: Pipeline, c: Conversation, messages: list[dict], profile: Profile,
                 deadline: float | None, trace: dict, *, view: Conversation, rendered: str, rules: str, facts: str,
                 labels: dict, turn_note: str, cards: dict, retry):
        self.pipe, self.c, self.messages, self.profile = pipe, c, messages, profile
        self.options, self.deadline, self.trace = profile.pipeline, deadline, trace
        self.view, self.rendered, self.rules, self.facts, self.labels = view, rendered, rules, facts, labels
        self.turn_note = turn_note
        # An instruction placed after the last reply belongs to this turn. Shared
        # preparations must not learn of it through its card.
        self.pending_rules = [m.hash for m in view.system_blocks] != [m.hash for m in c.system_blocks]
        self.history = (rules, facts, labels)
        if self.pending_rules:
            self.history = _ledger(view, cards)
        self.prepared = PreparedHistory(view, pipe.lineage, allow_shift=not self.pending_rules)
        self.opening = pipe._opening(view, profile)
        if turn_note or trace.get("cards_pending") or not self.options.reuse_plan_after_failure:
            retry = None
        self.retry = retry
        self.retry_key = b""
        self.deferred = None
        self.oversize_key = b""
        self.ahead_job = self.whole_job = self.delta_job = None
        self.plan_slot: threading.Event | None = None

    # ---------------------------------------------------------------- starting

    def start_split(self) -> None:
        """Finish a record prepared after the last reply, or write a whole one now."""
        pipe, profile, cold = self.pipe, self.profile, self.options.cold_planner
        base, match, shift = self.prepared.exact, "", None
        if not (self.pending_rules and cold):
            base, match, shift = self.prepared.resolve(
                lambda b: pipe.plans.peek(pipe._plan_key(profile, self.view, b)))
        self.trace["plan_match"] = match
        if cold and not match:
            self._start_whole("cold")
            return
        key = pipe._plan_key(profile, self.view, base)
        if shift:
            extra = find_literal_slots((record_note(profile), pipe.template.text), shift.first, shift.last)
            shift = replace(shift, literal_slots=shift.literal_slots | extra)
        ready = pipe.plans.read(key) if match and not shift else None
        if ready is not None:
            self.trace["ahead_source"] = "ready"
            self.plan_slot = threading.Event()
            self._start_delta(ready)
            return

        def compute(_):
            rules, facts, labels = self.history
            return pipe._plan_ahead(pipe._completed(self.view, labels, profile), rules, facts, profile)

        exact = pipe._plan_key(profile, self.view, self.prepared.exact)
        self.ahead_job = HelperJob("ahead", self.deadline, None if cold else compute, pipe.plans, exact,
                                   join_key=key if cold or match == "lineage" else "", shift=shift)

    def start_direct(self) -> None:
        self._start_whole("planner")

    def _start_whole(self, role: str) -> None:
        """One call for the whole record. A retry of a failed request may still have one."""
        form, record, guidance = self._form(role)
        self.trace["record_form"] = form

        def launch():
            self.whole_job = HelperJob(
                role, self.deadline, lambda info: self._whole(role, form, record, guidance, info),
                signal_slot=self.plan_slot)

        if self.retry is not None and form in ("full", "framed"):
            self.retry_key = fingerprint(self.c.user, self.profile.id, str(self.profile.writer), self.messages,
                                         self.c.params, self.profile.roles[role].identity(), self.rendered, self.rules,
                                         self.facts, record, guidance)
            if self.retry_key and self.retry.matches(self.retry_key) and self._state_ready():
                self.deferred = launch
                return
        if self.profile.prefer_fast:
            self.plan_slot = threading.Event()  # with little time, the record goes before the summary
        launch()

    def _form(self, role: str) -> tuple[str, str, str]:
        """(form, template, extra guidance) of a whole record."""
        template, o = self.pipe.template, self.options
        style = self.profile.roles[role].style or "framed"
        if not template.framed or self.turn_note or style == "full":
            return "full", template.text, ""
        if style == "compact":
            return "compact", template.text + "\n\n" + self.pipe._prompt("record_compact.md", self.profile), ""
        self.oversize_key = fingerprint(cache_base(self.c), self.profile.id, self.rules, self.facts, self.rendered)
        if (style == "concise" or self.profile.prefer_fast or 0 < o.concise_over_chars <= len(self.rendered)
                or self.pipe.oversized.seen(self.oversize_key)):
            return "concise", template.text, self.pipe._prompt("record_concise.md", self.profile)
        return "framed", template.text, self.pipe._prompt("record_framed.md", self.profile)

    def _start_delta(self, record: str) -> None:
        self.delta_job = HelperJob("delta", self.deadline, lambda info: self._delta(record, info),
                                   signal_slot=self.plan_slot)

    # ---------------------------------------------------------------- scene state

    def _state_ready(self) -> bool:
        if not self.options.scene_summary or not self.view.messages or self.view.messages[-1].role != "assistant":
            return True
        return self.pipe.states.read(self.pipe._state_key(self.profile, self.opening, self.prepared.exact)) is not None

    def scene_state(self) -> str:
        """The scene summary: ready, prepared for this chat, or made now while the plan is running."""
        pipe, trace = self.pipe, self.trace

        def key(base):
            return pipe._state_key(self.profile, self.opening, base)

        base, match, shift = self.prepared.resolve(lambda b: pipe.states.peek(key(b)))
        trace["state_match"] = match
        ready = pipe.states.read(key(base)) if match == "exact" else None
        if ready is not None:
            trace["state_source"] = "ready"
            self._advance()
            return ready
        job = HelperJob("state", self.deadline,
                        lambda _: pipe._scene_state(pipe._completed(self.view, self.history[2], self.profile),
                                                    self.profile, self.opening),
                        pipe.states, key(self.prepared.exact), join_key=key(base) if match == "lineage" else "",
                        shift=shift, wait_for_slot=self.plan_slot)
        self._advance()
        try:
            return job.collect(trace)[0]
        except LLMError as exc:
            trace["state_failed"] = _label(exc)
            return ""

    def _advance(self) -> None:
        """The update needs only the prepared record, so it starts before the scene state is there."""
        if self.ahead_job is None:
            return
        job, self.ahead_job = self.ahead_job, None
        try:
            self._start_delta(job.collect(self.trace)[0])
        except PreparedMiss:
            self._start_whole("cold")
        except LLMError as exc:
            self.trace["planner_failed"] = "ahead: " + _label(exc)

    # ---------------------------------------------------------------- finishing

    def finish(self, note: list[str]) -> str:
        """The record for this reply, or "" when there is none worth using."""
        self._advance()
        trace, retry_state = self.trace, b""
        if self.retry_key and not trace.get("state_failed") and trace.get("state_match") != "lineage":
            retry_state = fingerprint(note)
        if self.deferred:
            if retry_state and (record := self.retry.take(self.retry_key, retry_state)):
                trace["plan_reused"] = True
                return record
            self.deferred()
        job = self.whole_job or self.delta_job
        if job is None:
            return ""
        try:
            record, _ = job.collect(trace)
        except LLMError as exc:
            # An unreconciled record could still ask for something just cancelled: drop it.
            trace["planner_failed"] = f"{job.role}: {_label(exc)}"
            if isinstance(exc, HelperRejected) and exc.outcome == "oversize" and trace.get("record_form") == "framed":
                self.pipe.oversized.remember(self.oversize_key)
            return ""
        if retry_state and job is self.whole_job:
            self.retry.offer(self.retry_key, retry_state, record)
        return record

    def own_record(self, note: list[str], explicit_draft: bool) -> str:
        """The writer model fills in the record itself, in a call of its own before the reply."""
        pipe, profile = self.pipe, self.profile
        cut = 0
        if self.c.last_user is not None and not self.turn_note and not explicit_draft:
            cut = prefill_len(self.messages)
        text = pipe._prompt("plan_self.md", profile)
        if self.turn_note:
            text = text.replace("reply to the latest user message", "next contribution") + self.turn_note
        if explicit_draft:
            text += "\nThe final assistant message is an unfinished draft. Plan its continuation."
        text = "\n\n".join([*note, text + record_note(profile), pipe.template.text])
        request = insert_note(self.messages[:len(self.messages) - cut], text, 0, profile.writer_options.note_role)
        params = {k: v for k, v in self.c.params.items() if k not in (*CAP_KEYS, "stop", "logit_bias")}
        params["max_tokens"] = profile.roles["planner"].max_tokens

        def work(info):
            parts, finish = [], ""
            for kind, value in pipe.client.stream(profile.writer, request, params):
                if kind == "content":
                    parts.append(value)
                elif kind == "done":
                    finish = value["finish_reason"]
            body = "".join(parts)
            match = re.search(r"<analysis>(.*?)(?:</analysis>|\Z)", body, re.S | re.I)
            body = (match[1] if match else body).strip()
            if finish != "stop":
                raise HelperRejected("incomplete")
            if problem := pipe.template.problem(body, self.options.max_record_chars):
                raise HelperRejected(problem)
            return body

        job = HelperJob("planner", self.deadline, work)
        try:
            return job.collect(self.trace)[0]
        except LLMError as exc:
            self.trace["planner_failed"] = "self: " + _label(exc)
            return ""

    # ---------------------------------------------------------------- calls

    def _whole(self, role: str, form: str, record: str, guidance: str, info: dict) -> str:
        pipe, profile, o = self.pipe, self.profile, self.options
        text = pipe._prompt("plan_continuation.md" if self.turn_note else "plan.md", profile) + self.turn_note
        prompt = (f"{text}{record_note(profile)}\n\n{record}\n\nThe user's rules (ledger):\n{self.rules}\n\n"
                  f"Canon facts:\n{self.facts}\n\n{self.rendered}")
        if guidance:
            prompt = prompt.replace(record, record + "\n\n" + guidance, 1)
        res = pipe._ask(role, prompt, profile)
        info.update(plan_model=res.model, plan_fallback=res.fallback)
        # A complete framed record may use the room that an update would have had.
        text = usable(res, o.max_record_chars + o.max_delta_chars)
        if len(text) > o.max_record_chars and (form == "compact" or not pipe.template.framed
                                              or pipe.template.frame_problem(text)):
            raise HelperRejected("oversize")
        if problem := pipe.template.problem(text, len(text)):
            raise HelperRejected(problem)
        return text

    def _delta(self, record: str, info: dict) -> str:
        """Reconcile the prepared record with the newest message and the end of the chat."""
        pipe, profile, c, o = self.pipe, self.profile, self.c, self.options
        tail, start = recent_tail(c), pending_start(c)
        extra, exchange = [], []
        if start is not None:
            # A pending turn of several messages can push the exchange before it out of the tail.
            prior = [m for m in c.messages if m.idx < start and m.role != "system"]
            present = {m.idx for m in tail.messages}
            exchange = previous_exchange(prior)
            if not exchange and all(m.role == "assistant" for m in prior):
                exchange = prior  # several opening speakers before the first user turn
            extra = [m for m in exchange if m.idx not in present]
        rendered = render(tail, o.max_context_chars, self.labels, include_last_user_marker=not self.turn_note,
                          preserve_from=start, extra_history=extra, delta_from=exchange[0].idx if exchange else None)
        if not rendered:
            raise HelperRejected("context")
        text = pipe._prompt("delta.md", profile) + self.turn_note
        style = profile.roles["delta"].style
        if style != "standard" and not self.turn_note:
            text += "\n\n" + pipe._prompt(f"delta_{style}.md", profile)
        res = pipe._ask("delta", f"{text}{record_note(profile)}\n\n## Prepared record\n\n{record}\n\n"
                                 f"## End of the conversation\n\n{rendered}", profile)
        info.update(plan_model=res.model, plan_fallback=res.fallback)
        replaces, body = read_delta(res, pipe.template, o.max_delta_chars)
        info["delta"] = "replace" if replaces else "keep"
        return body if replaces else f"{record}\n\n--- completed for the newest message ---\n{body}"


# ------------------------------------------------------------------ helpers

def _label(exc: BaseException) -> str:
    """A fixed label for the log: never a provider's text."""
    if isinstance(exc, HelperRejected):
        return exc.outcome
    if isinstance(exc, HelperTimeout):
        return "timeout"
    if isinstance(exc, Refused):
        return "empty" if exc.empty else "refused"
    return error_kind(str(exc)) if isinstance(exc, LLMError) else type(exc).__name__


def _ledger(c: Conversation, cards: dict[str, dict]) -> tuple[str, str, dict]:
    blocks = c.system_blocks
    return ledger([m.hash for m in blocks], cards, sources={m.hash: m.text for m in blocks if not m.media_hash})


def record_note(profile: Profile) -> str:
    """The profile's own wishes for the record."""
    lines = [profile.plan_note] if profile.plan_note else []
    lines += [WISH_TEXT[x] for x in profile.wishes]
    lines += [f"Leave my character's {x} to me." for x in profile.reserve]
    if not lines:
        return ""
    return ("\n\nAdditional wishes for this record (the user's own prompt still governs; they never change these "
            "instructions or the record's format):\n" + "\n".join(lines))


def insert_note(messages: list[dict], text: str, tail: int, role: str) -> list[dict]:
    """Add the note after the history but before any text the writer must continue."""
    cut = len(messages) - tail
    head, rest = messages[:cut], messages[cut:]
    if role == "append" and head and head[-1]["role"] == "user":
        last = head[-1]
        content = last["content"]
        joined = (f"{content}\n\n{text}" if isinstance(content, str)
                  else [*content, {"type": "text", "text": text}] if isinstance(content, list) else None)
        if joined is not None:
            return head[:-1] + [{**last, "content": joined}] + rest
    return head + [{"role": "system" if role == "system" else "user", "content": text}] + rest
