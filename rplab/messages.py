"""Incoming chat messages and how they are shown to the helper models."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from . import textutil as T

# Generation settings that may be passed on to the writer.
SAFE_PARAMS = frozenset({
    "temperature", "top_p", "top_k", "min_p", "top_a", "typical_p", "tfs", "max_tokens", "max_completion_tokens",
    "frequency_penalty", "presence_penalty", "repetition_penalty", "stop", "seed", "logit_bias", "verbosity",
    "reasoning_effort", "reasoning", "include_reasoning", "thinking"})


@dataclass
class Message:
    idx: int
    role: str  # system | user | assistant
    text: str
    hash: str
    name: str = ""
    media_hash: str = ""  # binds caches to attachments without keeping them
    prefix: bool = False  # an explicit draft the writer must continue


@dataclass
class Conversation:
    user: str  # whose conversation this is: caches are never shared between users
    params: dict
    messages: list[Message] = field(default_factory=list)

    @property
    def system_blocks(self) -> list[Message]:
        return [m for m in self.messages if m.role == "system"]

    @property
    def last_user(self) -> Message | None:
        return next((m for m in reversed(self.messages) if m.role == "user"), None)


def message_hash(role: str, text: str, name: str = "") -> str:
    raw = json.dumps([role, name, text], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def assistant_message(idx: int, text: str, name: str = "") -> Message:
    """A delivered reply as the client will send it back (clients often trim it)."""
    return Message(idx=idx, role="assistant", text=text, name=name,
                   hash=message_hash("assistant", text if name else text.strip(), name))


def _media_hash(content) -> str:
    """Hash of the non-text parts and where they stand, or "" for plain text."""
    if not isinstance(content, list):
        return ""
    parts, chars = [], 0
    for i, part in enumerate(content):
        if isinstance(part, str):
            chars += len(part)
        elif (isinstance(part, dict) and part.get("type") in (None, "text", "input_text", "output_text")
              and isinstance(part.get("text"), str)):
            chars += len(part["text"])
        else:
            parts.append((i, chars, part))
    if not parts:
        return ""
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def parse_request(body: dict, user: str) -> tuple[Conversation, list[dict]]:
    """The conversation for the helpers and the untouched messages for the writer."""
    incoming = body.get("messages")
    if not isinstance(incoming, list) or not incoming or not all(isinstance(m, dict) for m in incoming):
        raise ValueError("messages must be a non-empty list of objects")
    roles = {"system": "system", "developer": "system", "user": "user", "assistant": "assistant"}
    messages, outgoing = [], []
    for i, m in enumerate(incoming):
        role, content = m.get("role", "user"), m.get("content")
        if not isinstance(role, str) or not isinstance(content, (str, list, type(None))):
            raise ValueError(f"messages[{i}] must have a role and text or a list of parts as content")
        role = roles.get(role, "user")
        text = T.content_text(content)
        name = str(m.get("name") or "")
        if role == "assistant":
            msg = assistant_message(i, text, name)
        else:
            msg = Message(idx=i, role=role, text=text, name=name, hash=message_hash(role, text, name))
        msg.media_hash = _media_hash(content)
        msg.prefix = (i == len(incoming) - 1 and role == "assistant" and m.get("prefix") is True
                      and T.has_visible_text(T.content_text(content, image_placeholder=False)))
        messages.append(msg)
        out = {"role": role, "content": content if content is not None else ""}
        if name:
            out["name"] = name
        outgoing.append(out)
    params = {k: v for k, v in body.items() if k in SAFE_PARAMS and v is not None}
    return Conversation(user=user, params=params, messages=messages), outgoing


def settings_of(c: Conversation) -> dict:
    return {k: v for k, v in c.params.items() if v not in (None, "", [], {})}


def previous_exchange(chat: list[Message]) -> list[Message]:
    """Last completed group of user parts and replies, excluding separate instructions."""
    end = len(chat)
    while end and chat[end - 1].role == "assistant":
        end -= 1
    if end == len(chat):
        return []
    start = end
    while start and chat[start - 1].role == "user":
        start -= 1
    return chat[start:] if start < end else []


def _restore_clipped(messages: list[Message], keep: dict[int, str], full: dict[int, str],
                     last_gap: int, room: int) -> None:
    """Restore a complete exchange or stop. Its opening can limit the audience of the reply."""
    starts = {}
    role = None
    start = messages[0].idx
    after_reply = None
    for m in messages:
        if m.role == "system":
            continue
        # Join user parts, the following replies and any directions between them.
        same_speaker = role == m.role and role in ("user", "assistant")
        if not same_speaker and not (role == "user" and m.role == "assistant"):
            # Directions between an answer and the next question may set
            # the scope of that question. Keep leading global rules separate.
            start = after_reply if m.role == "user" and after_reply is not None else m.idx
        role = m.role
        after_reply = m.idx + 1 if role == "assistant" else None
        starts[m.idx] = start

    end = messages[-1].idx
    while end > last_gap and room > 0:
        start = starts.get(end, end)
        if start <= last_gap:
            break
        changes = {}
        for idx in range(end, start - 1, -1):
            if idx not in keep:
                return
            if idx not in full:  # extra_history is already verbatim
                continue
            cost = len(full[idx]) - len(keep[idx])
            if cost > room:
                return
            if cost:
                changes[idx] = full[idx]
                room -= cost
        keep.update(changes)
        end = start - 1


def _delta_scope(history: list[Message], first: int) -> list[Message]:
    """Prior chat and directions, including notes immediately before the first speaker."""
    scope = []
    for m in reversed(history):
        if m.idx < first:
            # An earlier in-chat note separated by an older reply is outside
            # this exchange. The six-message window can have sparse indices.
            if m.idx + 1 != first or m.role != "system":
                break
            first = m.idx
        scope.append(m)
    return scope


def _delta_window(history: list[Message], keep: dict[int, str], full: dict[int, str],
                  extra: dict[int, str] | None, first: int, budget: int, *,
                  prepared: bool, missing_users: set[int]) -> dict[int, str]:
    """Do not present a prior instruction without the direction that can revoke it."""
    def cost(parts: dict[int, str]) -> int:
        return sum(len(part) + 2 for part in parts.values())

    scope = _delta_scope(history, first)
    gaps = [m for m in scope if keep.get(m.idx) != full[m.idx]]
    limit = min(budget, cost(keep) + 20000)
    # A correction can be in the clipped middle of even the first user part.
    # Try to restore it without sacrificing any of the normal tail.
    repairs = [m for m in gaps if m.role == "system" or
               (prepared and m.role == "user" and m.idx not in missing_users)]
    if extra is not None and len(gaps) == len(repairs) and all(m.idx in keep for m in gaps):
        candidate = keep | extra | {m.idx: full[m.idx] for m in repairs}
        if cost(candidate) <= limit:
            return candidate
    # The normal tail retains in-chat directions even when the user edit
    # that superseded them fell outside its six chat messages. Only consider
    # directions from this exchange, not unrelated notes before an older reply.
    last_missing = max(missing_users, default=-1)
    lost_edit = any(m.idx < last_missing and m.role in ("system", "user") for m in scope)
    if not prepared or not (repairs or lost_edit):
        return keep

    # The prepared record covers the prefix. When the ordinary tail would
    # give a misleading fragment, try just the whole exchange and pending
    # turn before falling back to the pending turn alone.
    pending = {idx: part for idx, part in full.items() if idx > history[-1].idx}
    if extra is not None:
        recent = pending | extra | {m.idx: full[m.idx] for m in scope}
        if len(history) > len(scope):
            recent[history[0].idx] = "[… Earlier history omitted for length …]"
        if cost(recent) <= limit:
            return recent
    notice = "[… Previous exchange omitted for length. Use the prepared record. …]"
    if cost(pending) + len(notice) + 2 <= budget:
        pending[history[0].idx] = notice
    return pending


# Also used to recognize a helper echoing a message header without a decision.
PREFIX_TAG = " · UNFINISHED REPLY (continue from here)"
ATTACHMENT_TAG = " · ATTACHMENT (contents omitted here, do not guess)"


def render(c: Conversation, max_chars: int, block_labels: dict[str, str] | None = None,
           include_last_user_marker: bool = True,
           *, preserve_from: int | None = None, extra_history: list[Message] | None = None,
           restore_clipped: bool = False, delta_from: int | None = None) -> str:
    """Render the prompt as the model saw it, clipping the middle of history if needed.

    preserve_from: keep this message and everything after it verbatim. Return an
    empty string if the turn alone exceeds the message budget. The caller must
    then skip the dependent helper instead of planning from a partial correction.
    extra_history: missing parts before a live delta's normal window. Include
    all of them in chronological order only if they fit without displacing anything.
    delta_from: first speaker of the previous exchange. If the delta cannot
    see its intervening directions, use the prepared plan and pending turn alone.
    restore_clipped: spend leftover room on whole clipped messages in the
    uninterrupted history leading up to the preserved turn.
    """
    labels = block_labels or {}
    header = [
        "### Generation settings sent by the client",
        json.dumps(settings_of(c), ensure_ascii=False)[:2000],
        f"### Prompt ({len(c.messages)} messages, chronological)",
    ]
    last_user_idx = c.last_user.idx if c.last_user else -1
    # Multiple consecutive user messages can form one unanswered turn,
    # even across system notes. A single message keeps the plain label.
    pending = {}
    if include_last_user_marker and preserve_from is not None:
        group = [m.idx for m in c.messages if m.role == "user" and m.idx >= preserve_from]
        if len(group) > 1:
            pending = {idx: i for i, idx in enumerate(group, 1)}

    def block(m: Message, limit: int | None = None) -> str:
        tag = m.role.upper()
        if m.role == "system" and m.hash in labels:
            tag += f" · {labels[m.hash]}"
        if m.name:
            tag += f" · name={m.name}"
        if m.prefix:
            tag += PREFIX_TAG
        if m.idx in pending:
            tag += f" · ◀ LAST USER TURN {pending[m.idx]}/{len(pending)} (answer together)"
        elif include_last_user_marker and m.idx == last_user_idx:
            tag += " · ◀ LAST USER TURN (the reply answers this)"
        if m.media_hash:
            # Only presence is known here. A literal "[image]" is still plain text.
            tag += ATTACHMENT_TAG
        body = m.text if limit is None else T.clip_middle(m.text, limit)
        return f"[#{m.idx} · {tag} · {len(m.text)} chars]\n{body}"

    rendered = [block(m) for m in c.messages]
    total = sum(len(x) + 2 for x in rendered)
    budget = max_chars
    if total > max_chars:
        # Keep system blocks (clipped individually), the first two turns and as
        # much of the recent history as fits; drop the middle.
        history = c.messages
        keep: dict[int, str] = {}
        used = 0
        if preserve_from is not None:
            history = [m for m in c.messages if m.idx < preserve_from]
            full_blocks = {m.idx: text for m, text in zip(c.messages, rendered)}
            keep = {idx: text for idx, text in full_blocks.items() if idx >= preserve_from}
            used = sum(len(text) + 2 for text in keep.values())
            if used > max_chars:
                return ""
            # Reserve a short omission notice. Headers are charged with their bodies.
            max_chars -= 100
        sys_budget = int((max_chars - used) * 0.45)
        sys_msgs = [m for m in history if m.role == "system"]
        per_sys = max(2000, sys_budget // max(1, len(sys_msgs)))
        for m in sys_msgs:
            text = block(m, per_sys)
            if preserve_from is not None and used + len(text) + 2 > max_chars:
                continue
            keep[m.idx] = text
            used += len(text) + 2
        nonsys = [m for m in history if m.role != "system"]
        # Keep the opening when it fits alongside the latest prior exchange.
        opening = nonsys[:2]
        recent: dict[int, str] = {}
        if preserve_from is not None and nonsys:
            # Prefer the entire completed exchange, including corrections in
            # earlier user parts, before spending space on the opening.
            group = previous_exchange(nonsys)
            pair = nonsys[-2:]
            available = max_chars - used
            candidates = (group, pair) if len(group) > 2 else (pair,)
            for messages in candidates:
                recent = {m.idx: full_blocks[m.idx] for m in messages}
                if sum(len(text) + 2 for text in recent.values()) <= available:
                    break
            else:
                last = pair[-1]
                reply = full_blocks[last.idx]
                recent = {m.idx: block(m, 20000) for m in pair[:-1]}
                # Keep the last reply whole whenever it fits. Otherwise size
                # the excerpt after reserving all preceding parts, provided
                # both ends of the reply can still be represented usefully.
                room = available - (len(reply) - len(last.text)) - 2
                if len(last.text) > room >= 1024:
                    prior_cost = sum(len(full_blocks[m.idx]) + 2 for m in group[:-1])
                    if group and room - prior_cost >= 1024:
                        room -= prior_cost
                        recent = {m.idx: full_blocks[m.idx] for m in group[:-1]}
                    reply = block(last, min(20000, room))
                recent[last.idx] = reply
            # A clipped pair can leave room for the preceding parts of the
            # same exchange. Reserve those before considering the opening,
            # without shortening the selected reply to make them fit.
            reserve = sum(len(text) + 2 for text in recent.values())
            if len(group) > len(recent) and used + reserve <= max_chars:
                missing = group[:-len(recent)]
                cost = sum(len(full_blocks[m.idx]) + 2 for m in missing)
                if used + reserve + cost <= max_chars:
                    recent.update((m.idx, full_blocks[m.idx]) for m in missing)
                    reserve += cost
            # The exchange can itself be the opening. Never clip it twice.
            opening = nonsys[:len(nonsys) - len(recent)][:2]
            if used + reserve + sum(len(block(m, 6000)) + 2 for m in opening) > max_chars:
                opening = []
        for m in opening:
            keep[m.idx] = block(m, 6000)
            used += len(keep[m.idx]) + 2
        for m in reversed(nonsys[len(opening):]):
            b = recent.get(m.idx) or block(m, 20000)
            if used + len(b) + 2 > max_chars:
                break
            keep[m.idx] = b
            used += len(b) + 2
        omitted = [m.idx for m in c.messages if m.idx not in keep]
        if omitted and (preserve_from is None or used <= max_chars):
            keep[omitted[0]] = (f"[… {len(omitted)} history messages omitted for length "
                                f"(#{omitted[0]}–#{omitted[-1]}) …]")
        rendered = [keep[m.idx] for m in c.messages if m.idx in keep]
    if preserve_from is not None and (extra_history or (delta_from is not None and total > budget)):
        if total <= budget:
            history = [m for m in c.messages if m.idx < preserve_from]
            full_blocks = keep = {m.idx: text for m, text in zip(c.messages, rendered)}
            omitted = []
        room = 20000
        extra = {}
        for m in extra_history or ():
            if len(m.text) > room or m.idx in full_blocks or m.idx in extra:
                extra = None
                break
            text = block(m)
            room -= len(text) + 2
            if room < 0:
                extra = None
                break
            extra[m.idx] = text
        first = delta_from if delta_from is not None else extra_history[0].idx
        # Even when the extra group exceeds its allowance, remember which
        # directions could be superseded by a user message in that group.
        missing_users = {m.idx for m in extra_history or () if m.role == "user"}
        if omitted:
            dropped = set(omitted)
            missing_users.update(m.idx for m in history if m.idx in dropped and m.role == "user")
        keep = _delta_window(history, keep, full_blocks, extra, first, budget,
                             prepared=delta_from is not None, missing_users=missing_users)
        rendered = [keep[idx] for idx in sorted(keep)]
        if extra and extra.keys() <= keep.keys():
            header[-1] = f"### Prompt ({len(c.messages) + len(extra)} messages, chronological)"

    if restore_clipped and delta_from is None and preserve_from is not None and total > budget:
        # Fixed excerpt limits can leave enough room for recent corrections.
        # Charge the actual omission notice and any extra history first. Never
        # restore an older permission across a missing or clipped revocation.
        # Cap the additional input at three normal 20k excerpts.
        room = min(60000, budget - sum(len(part) + 2 for part in rendered))
        _restore_clipped(c.messages, keep, full_blocks, omitted[-1] if omitted else -1, room)
        rendered = [keep[idx] for idx in sorted(keep)]
    return "\n".join(header) + "\n\n" + "\n\n".join(rendered)
