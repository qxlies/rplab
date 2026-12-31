"""Views of a chat history, cache keys, and recognising a chat the client has rewritten."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, replace
from functools import cached_property

from . import textutil as T
from .errors import PreparedMiss
from .messages import Conversation, Message, assistant_message

SOURCE_ROLE = r"USER|ASSISTANT|SYSTEM"


def params_hash(params) -> str:
    """Short stable hash of settings ("" when there are none)."""
    if not params:
        return ""
    raw = json.dumps(params, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode()).hexdigest()[:12]


def history_key(c: Conversation) -> str:
    """Hash of a history: texts, attachments and any explicit draft."""
    h = hashlib.sha256()
    for m in c.messages:
        h.update(m.hash.encode())
        if m.media_hash:
            h.update(b"\0media:" + m.media_hash.encode())
        if m.prefix:
            # In an unfinished draft the edge spaces matter too.
            h.update(b"\0draft:" + hashlib.sha256(m.text.encode("utf-8", "surrogatepass")).digest())
    return h.hexdigest()[:32]


def fingerprint(*parts) -> bytes:
    """Digest of the exact writer and helper inputs (empty when they cannot be encoded)."""
    digest = hashlib.sha256()
    try:
        # Preserve object order (including schemas) and literal whitespace.
        # Avoid building a second copy of the whole request with attachments.
        encoder = json.JSONEncoder(ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for chunk in encoder.iterencode(parts):
            digest.update(chunk.encode("utf-8", "surrogatepass"))
    except (ValueError, TypeError, RecursionError):
        return b""
    return digest.digest()


def prefill_len(messages: list) -> int:
    """Trailing assistant messages are a prefill or Continue, even without a user turn.

    The writer must continue them, so derived notes go before them and the
    private record cannot come first in the output.
    """
    n = 0
    speaker = ""
    for m in reversed(messages):
        role = m.get("role") if isinstance(m, dict) else m.role
        if role != "assistant":
            break
        if not n and isinstance(m, Message) and m.prefix:
            return 1  # Earlier replies may be complete even from this speaker.
        name = (m.get("name") if isinstance(m, dict) else m.name) or ""
        if n and name != speaker:
            break  # Consecutive speakers are distinct messages, even when both are assistants.
        speaker = name
        n += 1
    return n


def state_view(c: Conversation, ahead: bool = False) -> Conversation:
    """Leading system blocks and the chat up to the last reply, without in-chat injections.

    preparation_view restores the historical injections before any cache lookup.
    ahead=True: c ends with a reply just delivered, i.e. the view of the next turn.
    """
    head, chat, started = [], [], False
    # Find the suffix before filtering injections: a note can separate a
    # completed greeting from the assistant text being continued.
    tail = 0 if ahead else prefill_len(c.messages)
    for m in (c.messages[:-tail] if tail else c.messages):
        if m.role == "system" and not started:
            head.append(m)
            continue
        started = True
        if m.role in ("user", "assistant"):
            chat.append(m)
    # The last finished reply before the newest user turn; a prefill or partial
    # reply after that turn is not part of the story yet.
    last_user = len(chat) if ahead else max((i for i, m in enumerate(chat) if m.role == "user"), default=len(chat))
    last_reply = max((i for i, m in enumerate(chat[:last_user]) if m.role == "assistant"), default=-1)
    return replace(c, messages=head + chat[:last_reply + 1])


def next_view(c: Conversation, reply: str) -> Conversation:
    """The state view of the next turn once this reply is in the history."""
    tail = prefill_len(c.messages)
    base = c.messages[:len(c.messages) - tail]
    # A Continue/prefill reply is stored by the client as prefix + continuation.
    prefix = c.messages[len(base):]
    full = "".join(m.text for m in prefix) + reply
    idx = prefix[0].idx if prefix else (base[-1].idx + 1 if base else 0)
    merged = assistant_message(idx, full, prefix[0].name if prefix else "")
    if len(prefix) == 1:
        merged.media_hash = prefix[0].media_hash
    elif any(m.media_hash for m in prefix):
        # Do not silently lose attachments when joining several assistant drafts.
        parts = [(len(m.text), m.media_hash) for m in prefix]
        merged.media_hash = hashlib.sha256(json.dumps(parts).encode()).hexdigest()
    return state_view(replace(c, messages=base + [merged]), ahead=True)


def continue_without_user(c: Conversation) -> bool:
    return c.last_user is None and prefill_len(c.messages) > 0


def completed_prefix(c: Conversation) -> Conversation:
    """An earlier speaker may already have answered the last user before a Continue."""
    tail = prefill_len(c.messages)
    # A final system instruction can follow a completed reply without
    # another user message or a prefill. Keep that reply in the digest.
    base = replace(c, messages=c.messages[:-tail]) if tail else c
    return state_view(base, ahead=True)


def preparation_view(c: Conversation, reply: str = "") -> Conversation:
    """The completed part of the chat, with its historical injections: what can be prepared ahead.

    A post-history note for the pending turn is not a historical fact. The writer and delta read it
    directly. If the client later places it inside the history, the changed prefix gets a fresh digest.
    """
    view = next_view(c, reply) if reply else completed_prefix(c)
    # Render only metadata shared by all requests using this prefix. The current
    # writer, stop strings and other turn-specific settings still go to the delta.
    view = replace(view, params={})
    if not view.messages or view.messages[-1].role != "assistant":
        return view
    last = view.messages[-1]
    prefix = [m for m in c.messages if m.idx < last.idx]
    if reply and not continue_without_user(c):
        # Ignore movable notes after the current user turn. Without a user
        # boundary, keep the injections preceding the continued assistant.
        last_chat = max((i for i, m in enumerate(prefix) if m.role in ("user", "assistant")), default=-1)
        if last_chat >= 0:
            prefix = prefix[:last_chat + 1]
            # Prepared references must match the next request without the
            # temporary instructions. The history hash does not include indices.
            last = replace(last, idx=prefix[-1].idx + 1)
    return replace(view, messages=prefix + [last])


def cache_base(view: Conversation) -> str:
    """Cache key of a prepared history. It always contains the user."""
    return f"{view.user}:{history_key(view)}"


def pending_start(c: Conversation) -> int | None:
    """Include all consecutive user messages, in-chat notes and prefills for this reply."""
    if not (latest := c.last_user):
        # Without a user boundary, the entire input may be a continuation.
        return c.messages[0].idx if c.messages else None
    previous = next((m for m in reversed(c.messages) if m.role == "assistant" and m.idx < latest.idx), None)
    if previous:
        return previous.idx + 1
    return next(m.idx for m in c.messages if m.role != "system")


def recent_tail(c: Conversation, keep: int = 6) -> Conversation:
    """Keep the recent chat and every in-chat instruction, including notes before a prefill."""
    chat = [m for m in c.messages if m.role != "system"]
    if not chat:
        return c
    first = chat[0].idx
    cutoff = chat[-keep].idx if len(chat) > keep else first
    if (start := pending_start(c)) is not None:
        cutoff = min(cutoff, start)
    return replace(c, messages=[m for m in c.messages if m.idx >= cutoff or
                                (m.idx >= first and m.role == "system")])


_WORD = re.compile(r"\w+")
DISTINCTIVE_WORDS = 60  # a shorter reply ("I nod.") cannot identify a chat on its own


def _scope(user: str, reply: str, view: Conversation) -> str:
    """What must stay the same for a reply to identify its chat.

    Distinctive prose can bridge a sliding context window. A short or repetitive reply
    needs the same preceding history as well. Only hashes are kept, never the history.
    """
    speakers = sorted({(m.role, m.name) for m in view.messages if m.name})
    sources = {"user": user, "blocks": [m.hash for m in view.system_blocks], "speakers": speakers,
               "last": view.messages[-1].name}
    # Leading cards stay fixed. Chat positions count from the end so a shorter
    # window can reuse retained attachments but never a changed or dropped one.
    if any(m.media_hash for m in view.messages):
        first = next((i for i, m in enumerate(view.messages) if m.role in ("user", "assistant")),
                     len(view.messages))
        sources["media"] = [(i if i < first else i - len(view.messages), m.media_hash)
                            for i, m in enumerate(view.messages) if m.media_hash]
    if len(_WORD.findall(reply)) < DISTINCTIVE_WORDS:
        sources["prefix"] = history_key(replace(view, messages=view.messages[:-1]))
    return params_hash(sources)


def _reply_digest(text: str) -> bytes:
    """Only line endings and the outer whitespace may change in a reply used for preparation.

    Stars can distinguish private actions from speech, and repeated spaces
    can be part of a literal. Both must survive.
    """
    return hashlib.blake2b(text.replace("\r\n", "\n").strip().encode("utf-8", "surrogatepass"), digest_size=16).digest()


CITATION = re.compile(r"\[#([0-9]{1,9})(?: · (" + SOURCE_ROLE + r"))?\]")
# A helper can quote the displayed label without Markdown or the trailing role/char count.
_LITERAL_LABEL = re.compile(r"[\[［][^\[［\]］·]{1,64}[\]］·]")
_NUMBER_SIGN = re.compile("[#＃﹟]")
_LITERAL_SLOT = re.compile(r"\[#([0-9]{1,9})[\]·]")
_RANGE_DASH = r"[-‐‑‒–—―−~]"
RANGE_JOIN = re.compile(
    rf"{_RANGE_DASH}+|" r"~*(?:\.{2,3}|[→←↔]|-+>|<-+|(?:to|through|upto)(?:andincluding)?|throughto|thru|until|"
    r"upthrough|идо|до|по|вплотьдо)~*", re.I)
# Only compact forms like [#3]–5 and 5–[#3]. A spaced dash can introduce a separate number.
_SHORT_RANGE = re.compile(
    rf"{CITATION.pattern}{_RANGE_DASH}+[0-9]{{1,9}}(?!\w)|(?<!\w)[0-9]{{1,9}}{_RANGE_DASH}+{CITATION.pattern}")


def citation_probe(text: str, *, keep_spaces: bool = False) -> str:
    """Inspect a copy only. Preserve literal spacing, markup and emoji in the writer input."""
    return "".join(c for c in unicodedata.normalize("NFKC", text)
                   if c not in "*_`" and (T.has_visible_text(c) or (keep_spaces and c.isspace())))


def find_literal_slots(sources, first: int, last: int) -> int:
    """Mark only movable indices. At most 257 bits, even for a huge tag number."""
    slots = 0
    for source in sources:
        if not any(mark in source for mark in ("#", "＃", "﹟")):
            continue
        # Normalize only bounded label candidates, never an entire chat message.
        for label in _LITERAL_LABEL.finditer(source):
            if not _NUMBER_SIGN.search(source, label.start(), label.end()):
                continue
            probe = citation_probe(label[0]).replace("\\", "").replace("~", "")
            match = _LITERAL_SLOT.fullmatch(probe)
            if not match:
                continue
            index = int(match[1])
            if first <= index <= last:
                slots |= 1 << (index - first)
    return slots


@dataclass(frozen=True)
class WindowShift:
    """A fixed instruction prefix followed by a shortened chat, in original coordinates."""

    first: int
    removed: int
    last: int
    literal_slots: int
    roles: tuple[str, ...]

    def rebase(self, value: str) -> str:
        # A dropped or ambiguous source invalidates the whole record. Rewrite
        # only this reader's copy, never the prepared cache or the conversation.
        remainder = CITATION.sub("", value)
        if (_SHORT_RANGE.search(citation_probe(value, keep_spaces=True))
                or re.search(r"\[#|#[-+]?\d", citation_probe(remainder))):
            raise PreparedMiss("ambiguous citation")
        retained = False
        previous = None

        def move(match):
            nonlocal retained, previous
            index = int(match[1])
            # Even when both endpoints survive, a span from a fixed card
            # into the moving chat would silently lose sources in between.
            if (previous is not None and (int(previous[1]) < self.first) != (index < self.first)
                    and RANGE_JOIN.fullmatch(citation_probe(value[previous.end():match.start()]))):
                raise PreparedMiss("citation spans dropped history")
            previous = match
            if self.first <= index < self.first + self.removed or index > self.last:
                raise PreparedMiss("citation outside history")
            target = index if index < self.first else index - self.removed
            if match[2] and self.roles[target] != match[2]:
                raise PreparedMiss("citation role mismatch")
            if index < self.first:
                return match[0]
            if self.literal_slots & (1 << (index - self.first)):
                raise PreparedMiss("citation also appears in source text")
            retained = True
            return match[0].replace(match[1], str(target), 1)

        result = CITATION.sub(move, value)
        if not retained:
            raise PreparedMiss("missing chat citation")
        return result


@dataclass(frozen=True)
class _Branch:
    """Hashed evidence for distinguishing edits from a sliding context window."""

    DIGEST_SIZE = 16
    length: int
    prefix: str
    suffix: bytes
    reply: bytes
    literal_slots: int
    split_turns: int

    @classmethod
    def capture(cls, view, reply):
        prefix = view.messages[:-1]
        # Compare the entire retained conversation, including historical
        # injections. Leading cards are checked separately by _scoped_reply.
        first = next((i for i, m in enumerate(prefix) if m.role in ("assistant", "user")), len(prefix))
        chat = prefix[first:]
        suffix = b""
        literal_slots = 0
        split_turns = 0
        # Bound the extra index to 4 KiB per record. Larger histories still
        # qualify for an exact match, never for a partial suffix comparison.
        if (2 <= len(chat) <= 256 and chat[-1].role == "user"
                and any(m.role == "assistant" for m in chat)
                and all(m.idx == i for i, m in enumerate(view.messages))):
            def digest(m):
                data = json.dumps([m.role, m.name, m.text], ensure_ascii=False)
                return hashlib.blake2b(data.encode(), digest_size=cls.DIGEST_SIZE).digest()

            suffix = b"".join(digest(m) for m in chat)
            # A matching suffix can begin halfway through a single turn.
            # Store one bit per possible cut, never the messages themselves.
            for offset in range(1, len(chat)):
                if chat[offset].role == chat[offset - 1].role and chat[offset].role in ("user", "assistant"):
                    split_turns |= 1 << offset
            # Helpers can quote a literal from a dropped message, speaker
            # name or the reply itself. Retain no source text in the index.
            sources = (s for m in view.messages for s in (m.text, str(m.name or "")))
            literal_slots = find_literal_slots(sources, first, len(prefix))
        # Lore and status blocks can grant or revoke permissions. Keep both
        # intact and normalize only CRLF on the latest reply.
        return cls(len(prefix), history_key(replace(view, messages=prefix)), suffix,
                   _reply_digest(reply), literal_slots, split_turns)

    def matches(self, current):
        if current.reply != self.reply:
            return False
        if current.length == self.length:
            return current.prefix == self.prefix
        if current.length > self.length or not current.suffix or len(current.suffix) >= len(self.suffix):
            return False
        # No historical instruction may cross the leading-card boundary.
        removed = self.length - current.length
        return (len(self.suffix) - len(current.suffix) == self.DIGEST_SIZE * removed
                and not (self.split_turns & (1 << removed))
                and self.suffix.endswith(current.suffix))

    def shift_to(self, current, view):
        if self.length != current.length:
            first = self.length - len(self.suffix) // self.DIGEST_SIZE
            # Only this reader needs the surviving roles, never the shared history index.
            roles = tuple(m.role.upper() for m in view.messages)
            return WindowShift(first, self.length - current.length, self.length, self.literal_slots, roles)
        return None


class ReplyLineage:
    """Which prepared turn a request continues, found by the reply the preparation followed.

    Clients with a sliding context window send a different history on every turn, so the exact
    history key misses. Each delivered reply is registered with the key its scene state and record
    are stored under. A later request that continues the same reply, over a history that is a
    suffix of the prepared one, finds that key. The caller checks for a value under its own settings.
    """

    def __init__(self, limit: int = 3000):
        self._entries: OrderedDict[str, tuple[str, _Branch]] = OrderedDict()
        self._lock = threading.Lock()
        self.limit = limit

    def add(self, user: str, reply: str, base: str, view: Conversation) -> None:
        if not user or not T.has_visible_text(reply):
            return
        entry = (_scope(user, reply, view), _Branch.capture(view, reply))
        with self._lock:
            self._entries.pop(base, None)
            self._entries[base] = entry
            while len(self._entries) > self.limit:
                self._entries.popitem(last=False)

    def matches(self, user: str, reply: str, view: Conversation) -> list[tuple[str, WindowShift | None]]:
        """The prepared key continuing this reply. Several candidates are ambiguous: none is returned."""
        if not user or not T.has_visible_text(reply):
            return []
        scope, current = _scope(user, reply, view), _Branch.capture(view, reply)
        with self._lock:
            found = [(base, branch) for base, (s, branch) in self._entries.items()
                     if s == scope and branch.matches(current)]
        if len(found) != 1:
            return []
        base, branch = found[0]
        return [(base, branch.shift_to(current, view))]


@dataclass
class PreparedHistory:
    """One lazy branch lookup per request, shared by the scene state and the record."""

    view: Conversation
    lineage: ReplyLineage
    allow_shift: bool

    @cached_property
    def exact(self) -> str:
        return cache_base(self.view)

    @cached_property
    def candidates(self):
        last = self.view.messages[-1] if self.view.messages else None
        if not self.view.user or last is None or last.role != "assistant":
            return []
        return self.lineage.matches(self.view.user, last.text, self.view)

    def resolve(self, ready) -> tuple[str, str, WindowShift | None]:
        """(base key, "exact" | "lineage" | "", window shift) of a usable preparation."""
        if ready(self.exact):
            return self.exact, "exact", None
        for base, shift in self.candidates:
            if base != self.exact and (shift is None or self.allow_shift) and ready(base):
                return base, "lineage", shift
        return self.exact, "", None
