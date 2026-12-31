"""Measurable rules (length, paragraphs, required or forbidden text) checked by plain code.

A model translates the unconditional rules of a prompt into simple check specs once per rule set.
The checks themselves are deterministic and state what was measured.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import subprocess
import sys
import threading
from collections import OrderedDict

from .client import Client
from .config import Role
from .errors import LLMError
from .prompts import Prompts

log = logging.getLogger("rplab.checks")

KINDS = ("word_count", "paragraph_count", "char_count", "starts_with", "ends_with", "contains", "not_contains",
         "regex_required", "regex_forbidden")
MECH_CATEGORIES = {"length", "format_markup", "output_blocks", "language",
                   "dialogue_rules", "pov_tense", "other"}
REGEX_TIMEOUT_S = 3.0
_SEARCH = ("import json, re, sys\n"
           "patterns, text = json.load(sys.stdin)\n"
           "print(json.dumps([bool(re.search(p, text, re.M)) for p in patterns]))")
_WORD = re.compile(r"[\w'’-]+", re.UNICODE)
_PARAGRAPHS = re.compile(r"\n\s*\n")


def checkable_directives(system_hashes: list[str], cards: dict[str, dict], max_directives: int = 160) -> list[dict]:
    """Unconditional every-reply directives, numbered exactly like the ledger (D1…)."""
    out, n = [], 0
    for h in dict.fromkeys(system_hashes):
        card = cards.get(h)
        if not card:
            continue
        for d in card.get("directives") or []:
            if n >= max_directives:
                return out
            n += 1
            if d.get("condition") or d.get("scope") not in ("every_reply", "style_default"):
                continue
            if d.get("checkable_by") != "regex" and d.get("category") not in MECH_CATEGORIES:
                continue
            if d.get("visibility") == "private_planning":
                continue
            item = {"id": f"D{n}", "text": str(d.get("text", ""))[:400], "quote": str(d.get("quote", ""))[:300],
                    "strength": d.get("strength", ""), "category": d.get("category", ""),
                    "exact_form": str(d.get("exact_form", ""))[:300], "check_hint": str(d.get("check_hint", ""))[:200]}
            # What a count is counted over, and characters that must appear as such.
            for key in ("unit", "count_scope"):
                if str(d.get(key) or "").strip():
                    item[key] = str(d[key])[:80]
            if isinstance(d.get("literal"), list) and d["literal"]:
                item["literal"] = [str(x)[:12] for x in d["literal"][:6]]
            out.append(item)
    return out


def valid_pattern(pattern) -> bool:
    if not isinstance(pattern, str) or not pattern or len(pattern) > 120:
        return False
    try:
        re.compile(pattern, re.MULTILINE)
    except (re.error, OverflowError, RecursionError):
        return False
    return True


def search_all(patterns: list[str], text: str) -> list[bool] | None:
    """Whether each pattern occurs in the text; None when that took too long.

    The patterns come from a model that read somebody's prompt. A slow one would hold up every request of
    this process, so they run in a process of their own.
    """
    try:
        done = subprocess.run([sys.executable, "-I", "-c", _SEARCH], input=json.dumps([patterns, text]), text=True,
                              capture_output=True, encoding="utf-8", timeout=REGEX_TIMEOUT_S, check=True)
        return json.loads(done.stdout)
    except (subprocess.SubprocessError, OSError, ValueError):
        log.warning("the pattern checks did not finish and were skipped")
        return None


def sanitize(checks) -> list[dict]:
    out = []
    for c in checks if isinstance(checks, list) else []:
        if not isinstance(c, dict) or c.get("kind") not in KINDS:
            continue
        kind = c["kind"]
        item = {"directive": str(c.get("directive", ""))[:10], "kind": kind}
        if kind.endswith("_count"):
            lo, hi = c.get("min"), c.get("max")
            lo = int(lo) if isinstance(lo, (int, float)) and not isinstance(lo, bool) and lo >= 0 else None
            hi = int(hi) if isinstance(hi, (int, float)) and not isinstance(hi, bool) and hi > 0 else None
            if lo is None and hi is None or (lo is not None and hi is not None and lo > hi):
                continue
            item.update({"min": lo, "max": hi})
        elif kind.startswith("regex_"):
            if not valid_pattern(c.get("pattern")):
                continue
            item["pattern"] = c["pattern"]
        else:
            text = c.get("text")
            if not isinstance(text, str) or not text.strip() or len(text) > 300:
                continue
            item.update({"text": text, "case_sensitive": bool(c.get("case_sensitive", True))})
        out.append(item)
    return out[:40]


def measure(kind: str, reply: str) -> int:
    text = reply.strip()
    if kind == "word_count":
        return len(_WORD.findall(text))
    if kind == "paragraph_count":
        return len([p for p in _PARAGRAPHS.split(text) if p.strip()])
    return len(text)


def run_checks(reply: str, checks: list[dict]) -> list[dict]:
    """Violations with what was expected and what was observed."""
    violations = []
    text = reply.strip()
    patterns = [c["pattern"] for c in checks if c["kind"].startswith("regex_")]
    occurs = dict(zip(patterns, search_all(patterns, text) or ())) if patterns else {}
    for c in checks:
        kind, bad, observed, expected = c["kind"], False, None, None
        if kind.endswith("_count"):
            observed = measure(kind, text)
            lo, hi = c.get("min"), c.get("max")
            bad = (lo is not None and observed < lo) or (hi is not None and observed > hi)
            expected = f"{lo if lo is not None else 0}–{hi if hi is not None else '∞'}"
        elif kind.startswith("regex_"):
            if c["pattern"] not in occurs:
                continue
            found = occurs[c["pattern"]]
            bad = found if kind == "regex_forbidden" else not found
            expected, observed = f"{kind} /{c['pattern']}/", "present" if found else "absent"
        else:
            needle, hay = c["text"], text
            if not c.get("case_sensitive", True):
                needle, hay = needle.lower(), hay.lower()
            found = {"starts_with": hay.startswith(needle), "ends_with": hay.endswith(needle)}.get(kind, needle in hay)
            bad = found if kind == "not_contains" else not found
            expected, observed = f"{kind} {c['text']!r}", "yes" if found else "no"
        if bad:
            violations.append({"directive": c.get("directive", ""), "kind": kind, "expected": expected,
                               "observed": observed})
    return violations


def describe(violations: list[dict]) -> list[str]:
    return [f"{v['directive'] or 'rule'}: {v['kind']} expected {v['expected']}, measured {v['observed']}"
            for v in violations]


class Checks:
    """Compiled check specs per rule set, in memory."""

    def __init__(self, client: Client, prompts: Prompts, limit: int = 2000):
        self.client, self.prompts, self.limit = client, prompts, limit
        self._cache: OrderedDict[str, list[dict]] = OrderedDict()
        self._lock = threading.Lock()

    def compile(self, directives: list[dict], role: Role) -> list[dict]:
        """The checks for these rules. A failed compilation gives none and is tried again next time."""
        if not directives:
            return []
        key = hashlib.sha256(json.dumps([role.identity(), directives], sort_keys=True, ensure_ascii=False,
                                        default=str).encode("utf-8", "surrogatepass")).hexdigest()
        with self._lock:
            if key in self._cache:
                return self._cache[key]
        prompt = self.prompts.get("compile_checks.md", KINDS=", ".join(KINDS),
                                  DIRECTIVES=json.dumps(directives, ensure_ascii=False, indent=1))
        try:
            out = self.client.complete_json(role, [{"role": "user", "content": prompt}], required=("checks",))
        except (LLMError, ValueError):
            log.warning("compiling the rule checks failed")
            return []
        checks = sanitize(out.get("checks"))
        with self._lock:
            while len(self._cache) >= self.limit:
                self._cache.popitem(last=False)
            self._cache[key] = checks
        return checks
