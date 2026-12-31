"""Block cards: each system message of a prompt turned into a list of rules and facts, once."""

from __future__ import annotations

import json
import logging
import threading
from collections import OrderedDict

from .client import Client
from .config import Profile
from .errors import LLMError, error_kind
from .messages import Message
from .prompts import Prompts

log = logging.getLogger("rplab.cards")


def valid_card(card) -> bool:
    """Whether the parts the ledger reads have the right shape."""
    lists = all(isinstance(card.get(k) or [], list) and all(isinstance(x, dict) for x in card.get(k) or [])
                for k in ("directives", "facts"))
    return lists and isinstance(card.get("template_fields") or [], list)


class CardCache:
    """Bounded in-memory cards, stored encoded so that the limit is in bytes.

    A card is made from a single system block and nothing else of the chat, so identical
    blocks can share one. Records and scene summaries are always per user.
    """

    def __init__(self, limit: int = 32 * 1024 * 1024):
        self.limit = limit
        self._data: OrderedDict[str, bytes] = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()

    def store(self, key: str, card: dict) -> bool:
        value = json.dumps(card, ensure_ascii=False).encode("utf-8", "surrogatepass")
        if len(value) > self.limit:
            return False
        with self._lock:
            self._size -= len(self._data.pop(key, b""))
            while self._data and self._size + len(value) > self.limit:
                self._size -= len(self._data.popitem(last=False)[1])
            self._data[key] = value
            self._size += len(value)
        return True

    def read(self, hashes: list[str]) -> dict[str, dict]:
        with self._lock:
            cards = {h: self._data[h] for h in hashes if h in self._data}
            for h in cards:
                self._data.move_to_end(h)
        return {h: json.loads(raw) for h, raw in cards.items()}


class Cards:
    def __init__(self, client: Client, prompts: Prompts, limit_bytes: int):
        self.client, self.prompts = client, prompts
        self.cache = CardCache(limit_bytes)
        self._inflight: set[str] = set()
        self._lock = threading.Lock()

    @staticmethod
    def key(block: Message, profile: Profile) -> str:
        role = profile.roles["cards"]
        return f"{role.ref.provider}:{role.ref.model}:{block.hash}"

    def read(self, blocks: list[Message], profile: Profile) -> dict[str, dict]:
        """Ready cards by message hash."""
        keys = {self.key(b, profile): b.hash for b in blocks}
        return {keys[k]: card for k, card in self.cache.read(list(keys)).items()}

    def request(self, blocks: list[Message], profile: Profile, wait_s: float = 0) -> int:
        """Start the missing cards without holding the reply. Returns how many are still missing.

        A card of a long block can take minutes. The request goes on with the cards that exist and
        the next turns get the new ones. Each block is analysed once, however many requests ask.
        """
        options = profile.pipeline
        have = self.read(blocks, profile)
        missing = {self.key(b, profile): b for b in blocks
                   if b.hash not in have and not b.media_hash
                   and options.min_block_chars <= len(b.text) <= options.max_block_chars}
        if not missing:
            return 0
        with self._lock:
            new = [k for k in missing if k not in self._inflight]
            self._inflight.update(new)
        done = threading.Semaphore(0)
        for key in new:
            self._start(key, missing[key], profile, done)
        if wait_s > 0 and new:
            timer = threading.Event()
            threading.Thread(target=lambda: ([done.acquire() for _ in new], timer.set()), daemon=True,
                             name="rplab-cards-wait").start()
            timer.wait(wait_s)
        ready = self.cache.read(list(missing))
        return len(missing) - len(ready)

    def _start(self, key: str, block: Message, profile: Profile, done: threading.Semaphore) -> None:
        def work():
            try:
                card = self._make(block, profile)
                if card is not None:
                    self.cache.store(key, card)
            finally:
                with self._lock:
                    self._inflight.discard(key)
                done.release()

        try:
            threading.Thread(target=work, name="rplab-card", daemon=True).start()
        except RuntimeError:
            with self._lock:
                self._inflight.discard(key)
            done.release()

    def _make(self, block: Message, profile: Profile) -> dict | None:
        prompt = self.prompts.get("block_card.md", CHARS=len(block.text), BLOCK=block.text)
        try:
            card = self.client.complete_json(profile.roles["cards"], [{"role": "user", "content": prompt}],
                                             required=("block_type", "directives"), background=True)
        except (LLMError, ValueError) as exc:
            log.warning("a block card failed (%s)", error_kind(str(exc)) if isinstance(exc, LLMError) else "format")
            return None
        if not valid_card(card):
            log.warning("a block card failed (format)")
            return None
        return card


def _directive_notes(d: dict, source: str, literal_budget: int) -> tuple[str, int]:
    """Details that change how a directive is checked: count scope, literals, precedence."""
    notes = []
    scope_label = {"once": "once", "conditional": "conditional", "style_default": "style default"}.get(
        str(d.get("scope") or "").strip().lower())
    if scope_label:
        notes.append(scope_label)
    exact = d.get("exact_form")
    visibility = str(d.get("visibility") or "").strip().lower()
    if visibility == "private_planning":
        notes.append("private planning only, never print")
    elif visibility not in ("", "n/a", "visible_output"):
        notes.append("verify visibility in original block")
    elif isinstance(exact, str) and exact:
        # A card is inferred, so never promote a paraphrase to literal output.
        # Quote the entire form including significant edge spaces and newlines.
        quoted = json.dumps(exact, ensure_ascii=False) if len(exact) <= 160 else ""
        if quoted and len(quoted) <= literal_budget and exact in source:
            notes.append("exact form (JSON string) " + quoted)
            literal_budget -= len(quoted)
        else:
            notes.append("check exact wording in original block")
    scope = str(d.get("count_scope") or "").strip()
    if scope and scope != "whole_reply":
        notes.append(f"counts apply to {scope[:60]}, not the whole reply")
    literal = d.get("literal") if isinstance(d.get("literal"), list) else []
    if literal:
        if len(literal) <= 6 and all(isinstance(x, str) and 0 < len(x) <= 12 for x in literal):
            notes.append("literal code points " + ", ".join(literal))
        else:
            notes.append("check complete literal sequence in original block")
    precedence = str(d.get("priority_evidence") or "").strip()
    if precedence:
        notes.append(f"precedence stated: {precedence}" if len(precedence) <= 120
                     else "check precedence in original block")
    return (f" ({'; '.join(notes)})" if notes else ""), literal_budget


def _fact_notes(f: dict) -> str:
    """Qualifiers: who knows a fact, how certain it is, which story it belongs to."""
    notes = []
    if str(f.get("status") or "established") not in ("", "established"):
        notes.append(str(f["status"])[:20])
    if str(f.get("known_by") or "everyone") not in ("", "everyone"):
        notes.append(f"known only to {str(f['known_by'])[:60]}")
    if str(f.get("story_scope") or "main") not in ("", "main"):
        notes.append(f"in {str(f['story_scope'])[:60]}")
    aliases = [str(a)[:30] for a in f.get("aliases") or []] if isinstance(f.get("aliases"), list) else []
    if aliases:
        notes.append("also called " + ", ".join(aliases[:3]))
    return f" ({'; '.join(notes)})" if notes else ""


def _template_line(bi: int, t: dict) -> str:
    kind = str(t.get("kind") or "?")
    line = f"T [B{bi}] {str(t.get('field', '?'))[:60]}: {kind}"
    values = [str(v)[:40] for v in t.get("allowed_values") or []] if isinstance(t.get("allowed_values"), list) else []
    if values:
        line += " {" + " | ".join(values[:12]) + "}"
    if kind == "dynamic_state" and t.get("update_rule"):
        line += f"; changes {str(t['update_rule'])[:120]}"
    if t.get("initial"):
        line += f"; starts at {str(t['initial'])[:60]}"
    return line


def ledger(system_hashes: list[str], cards: dict[str, dict], *, sources: dict[str, str] | None = None,
           max_directives: int = 160, max_facts: int = 200, max_fields: int = 60) -> tuple[str, str, dict[str, str]]:
    """(rules, canon facts, block labels): the cards of a prompt as numbered lists."""
    labels: dict[str, str] = {}
    d_lines, f_lines, t_lines, dep_lines = [], [], [], []
    d_n = f_n = 0
    literal_budget = 3200
    for bi, h in enumerate(dict.fromkeys(system_hashes), start=1):
        card = cards.get(h)
        if not card:
            labels[h] = f"block B{bi} (not yet analysed)"
            continue
        labels[h] = f"block B{bi} · {card.get('block_type', '?')} · {str(card.get('title', ''))[:60]}"
        for d in card.get("directives") or []:
            if d_n >= max_directives:
                break
            d_n += 1
            text = str(d.get("text") or "")
            condition = str(d.get("condition") or "")
            # A cut-off exception can reverse the meaning of a rule. Keep
            # its ID for cross references but defer to the original instead.
            if len(text) > 400 or len(condition) > 400 or not text.strip():
                d_lines.append(f"D{d_n} [B{bi}] Check the complete rule and its scope in the original block.")
                continue
            cond = f" (when: {condition})" if condition else ""
            notes, literal_budget = _directive_notes(d, (sources or {}).get(h, ""), literal_budget)
            d_lines.append(f"D{d_n} [B{bi} · {d.get('strength', '?')} · {d.get('category', '?')}] "
                           f"{text}{cond}{notes}")
        for t in card.get("template_fields") or []:
            if isinstance(t, dict) and len(t_lines) < max_fields:
                t_lines.append(_template_line(bi, t))
        deps = [str(x)[:80] for x in card.get("dependencies") or [] if str(x).strip()] \
            if isinstance(card.get("dependencies"), list) else []
        if deps:
            dep_lines.append(f"B{bi} refers to content it does not contain: {'; '.join(deps[:3])}")
        for f in card.get("facts") or []:
            if f_n >= max_facts:
                break
            f_n += 1
            f_lines.append(f"F{f_n} [B{bi} · {f.get('kind', '?')}] {f.get('subject', '?')}: "
                           f"{str(f.get('fact', ''))[:300]}{_fact_notes(f)}")
    missing = [labels[h] for h in labels if "not yet analysed" in labels[h]]
    d_text = "\n".join(d_lines) or "(no analysed directives — read the system blocks in the prompt directly)"
    if t_lines:
        d_text += ("\nTemplate and tracker fields (static text, allowed values, what changes them):\n"
                   + "\n".join(t_lines))
    if dep_lines:
        d_text += "\n" + "\n".join(dep_lines)
    if missing:
        d_text += f"\n(Unanalysed blocks: {', '.join(missing)} — follow them as written in the prompt.)"
    return d_text, "\n".join(f_lines) or "(none extracted)", labels
