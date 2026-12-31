"""The private decision record: its template, and what makes a helper's answer usable."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from . import textutil as T
from .errors import HelperRejected
from .history import RANGE_JOIN, SOURCE_ROLE, citation_probe
from .messages import ATTACHMENT_TAG, PREFIX_TAG

KEEP, REPLACE, END_DELTA = "KEEP_AHEAD", "REPLACE_AHEAD", "END_DELTA"
_HEADING = re.compile(r"([A-Z])\.\s+(\S.{2,80})")
_MARKER_NAME = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")


_TURN_LABEL = r" · ◀ LAST USER TURN (?:\(the reply answers this\)|[0-9]+/[0-9]+ \(answer together\))"
# Accept extra metadata only in a complete rendered message header. Keep fields
# bounded within their delimiters so a decision after a source stays visible.
_TAG_CHAR = r"(?:(?! · )[^\[\]\r\n])"  # 安娜·王 is one name, not two fields.
_BLOCK_LABEL = (rf" · block B[0-9]+(?: \(not yet analysed\)| · {_TAG_CHAR}{{1,40}} · "
                rf"(?:{_TAG_CHAR}{{0,60}}|\[{_TAG_CHAR}{{0,58}}\]))")
_RENDERED_TAG = (
    rf"#[0-9]+ · (?:USER|ASSISTANT|SYSTEM(?:{_BLOCK_LABEL})?)"
    rf"(?: · name={_TAG_CHAR}{{1,128}})?"
    rf"(?:{re.escape(PREFIX_TAG)})?(?:{_TURN_LABEL})?(?:{re.escape(ATTACHMENT_TAG)})?"
    r" · [0-9]+ chars")
_SOURCE_TAG = re.compile(
    r"\[(?:card|persona|lore|#n|#[0-9]+(?:\s*[-,–—]\s*#?[0-9]+)*"
    rf"|#[0-9]+ · (?:{SOURCE_ROLE})(?:{_TURN_LABEL})?|{_RENDERED_TAG})\]")
_HELPER_MARKERS = re.compile(
    r"</?analysis>|```(?:text(?=\r?\n))?"
    r"|\b_*(?:PENDING|KEEP_AHEAD|REPLACE_AHEAD|END_DELTA)_*\b")
_HELPER_MARKUP = str.maketrans("", "", "#>*_`~+-:.,;–—…[]()")


def only_scaffolding(text: str, *, known_field: bool = False) -> bool:
    """Check a copy. A quoted literal, number or emoji can be a real decision."""
    # A speaker can be named PENDING. Remove protocol markers only outside
    # complete headers, otherwise the name disappears before we parse it.
    # A range connector is metadata only between source labels. A lone
    # word, a quotation or a number after a citation can still be a decision.
    end = 0
    for match in _SOURCE_TAG.finditer(text):
        gap = _HELPER_MARKERS.sub("", text[end:match.start()])
        if T.has_visible_text(gap.translate(_HELPER_MARKUP)) and not (
                end and RANGE_JOIN.fullmatch(citation_probe(gap))):
            return False
        end = match.end()
    tail, markers = _HELPER_MARKERS.subn("", text[end:])
    return bool(markers or end or known_field) and not T.has_visible_text(tail.translate(_HELPER_MARKUP))


def has_marker_line(line: str, markers: tuple[str, ...]) -> bool:
    """Whether a line is one of the markers, even inside Markdown. Prose mentioning one is not."""
    if not any(marker in line for marker in markers):
        return False
    visible = _SOURCE_TAG.sub(" ", line)
    for marker in markers:
        before, found, after = visible.partition(marker)
        if found and not T.has_visible_text((before + after).translate(_HELPER_MARKUP)):
            return True
    return False


@dataclass(frozen=True)
class Template:
    """The form of the record.

    A template whose first and last lines are upper-case names (RP_RECORD … END_RP_RECORD) and that has
    lettered headings ("A. ACTIVE CONTRACT") is `framed`: complete records can then be told from cut or
    garbled ones. Any other text works too, without that check.
    """

    text: str
    start: str
    end: str
    sections: tuple[tuple[str, str], ...]
    fields: frozenset

    @classmethod
    def parse(cls, text: str) -> Template:
        text = text.strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        first, last = (lines[0], lines[-1]) if lines else ("", "")
        sections = tuple((m[1], m[2]) for line in lines if (m := _HEADING.fullmatch(line)) and m[2] == m[2].upper())
        framed = (len(lines) > 2 and _MARKER_NAME.fullmatch(first) and _MARKER_NAME.fullmatch(last)
                  and first != last and sections)
        return cls(text, first if framed else "", last if framed else "", sections if framed else (),
                   frozenset(re.findall(r"^([a-zA-Z_]+):", text, re.M)) if framed else frozenset())

    @property
    def framed(self) -> bool:
        return bool(self.start)

    @property
    def id(self) -> str:
        return hashlib.sha256(self.text.encode()).hexdigest()[:12]

    def placeholders(self) -> dict:
        numbers = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}
        count = len(self.sections)
        return {"RECORD_START": self.start, "RECORD_END": self.end, "RECORD_COUNT": numbers.get(count, str(count))}

    def _heading(self, line: str):
        """A heading of this form: the right title, or a translated one in upper case."""
        match = _HEADING.fullmatch(line)
        if not match or match[2] != match[2].upper():
            return None
        known = dict(self.sections).get(match[1])
        return match if known and (match[2] == known or not match[2].isascii()) else None

    def frame_problem(self, text: str) -> str:
        """"" for a complete record: framed, with every section present, in order and filled in."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines or lines[0] != self.start:
            return "bad_header"
        if lines[-1] != self.end:
            return "bad_tail"
        seen, populated = 0, False
        for line in lines[1:-1]:
            if has_marker_line(line, (self.start, self.end, KEEP, REPLACE, END_DELTA, "<analysis>", "</analysis>")):
                return "reserved_marker"
            if heading := self._heading(line):
                if seen == len(self.sections) or heading[1] != self.sections[seen][0] or (seen and not populated):
                    return "order_or_empty"
                seen, populated = seen + 1, False
            elif any(char.isalnum() for char in line):
                populated = True
        return "" if seen == len(self.sections) and populated else "order_or_empty"

    def problem(self, text: str, limit: int) -> str:
        """Why a text cannot be used as a record, or "". Short free-form notes are fine."""
        if not T.has_visible_text(text) or self.is_blank(text):
            return "empty"
        if len(text) > limit:
            return "oversize"
        if not self.framed or not any(has_marker_line(x, (self.start, self.end)) for x in text.splitlines()):
            return ""
        return "incomplete" if self.frame_problem(_unfenced(text)) else ""

    def is_blank(self, text: str) -> bool:
        """A form with nothing decided in it: headings, field names and PENDING only."""
        if only_scaffolding(text):
            return True
        lines = [line.strip() for line in _unfenced(text).splitlines() if T.has_visible_text(line)]
        if lines and lines[0].startswith("<analysis>"):
            lines[0] = lines[0].removeprefix("<analysis>").strip()
        if lines and lines[-1].endswith("</analysis>"):
            lines[-1] = lines[-1].removesuffix("</analysis>").strip()
        own = {line.strip() for line in self.text.splitlines()} if self.framed else set()
        known = False
        values = []
        for line in lines:
            if not line:
                continue
            if line in own or (self.framed and self._heading(line)):
                known = True
                continue
            key, sep, value = line.partition(":")
            if sep and key.lstrip("-*+ ") in self.fields:
                known, line = True, value
            values.append(line)
        return only_scaffolding("\n".join(values), known_field=known)


def _unfenced(text: str) -> str:
    """The inside of a single Markdown fence around the whole answer, else the text itself."""
    text = text.strip().removeprefix("\ufeff")
    first, _, rest = text.partition("\n")
    body, _, end = rest.rpartition("\n")
    if first.strip() in ("```", "```text") and end.strip() == "```" and "```" not in body:
        return body
    return text


def usable(result, limit: int) -> str:
    """A helper's complete text. A clipped middle can turn a revocation into permission: never clip."""
    if result.finish_reason not in ("", "stop"):
        raise HelperRejected("incomplete")
    text = result.text.strip()
    if not T.has_visible_text(text):
        raise HelperRejected("empty")
    if len(text) > limit:
        raise HelperRejected("oversize")
    return text


def read_delta(result, template: Template, limit: int) -> tuple[bool, str]:
    """(replaces the prepared record, text) of an update. Anything ambiguous is rejected."""
    lines = _unfenced(usable(result, limit * 2)).splitlines(keepends=True)
    if (len(lines) < 2 or lines[0].strip() not in (KEEP, REPLACE) or lines[-1].strip() != END_DELTA
            or any(has_marker_line(line, (KEEP, REPLACE, END_DELTA)) for line in lines[1:-1])):
        raise HelperRejected("format")
    body = "".join(lines[1:-1]).strip()
    problem = template.problem(body, limit)
    if problem:
        raise HelperRejected("format" if problem == "incomplete" else problem)
    return lines[0].strip() == REPLACE, body
