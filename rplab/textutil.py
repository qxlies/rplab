"""Small text helpers shared by the whole package."""

from __future__ import annotations

import json
import re

# A standalone joiner, variation selector or tag is not visible. Test for a
# visible character without stripping controls from real text or emoji.
_VISIBLE = re.compile(
    r"[^\s\x00-\x1f\x7f-\x9f\u00ad\u034f\u061c\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    r"\ufe00-\ufe0f\ufeff\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.M)
CLIP_MARKER = "\n[… middle omitted for length …]\n"


def has_visible_text(text: str) -> bool:
    return _VISIBLE.search(text or "") is not None


def visible_start(text: str) -> str:
    """The text from its first visible character on (skips blank lines and a BOM)."""
    match = _VISIBLE.search(text)
    return text[match.start():] if match else ""


def after_record(text: str) -> str:
    """Drop blank separator lines, keeping the first visible line's indentation."""
    end = len(text) - len(text.lstrip())
    newline = max(text.rfind("\n", 0, end), text.rfind("\r", 0, end))
    return text[newline + 1:]


def content_text(content, *, image_placeholder: bool = True) -> str:
    """Message content as text: a string, or the text parts of a multimodal list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                if p.get("type") in (None, "text", "input_text", "output_text") and isinstance(p.get("text"), str):
                    parts.append(p["text"])
                elif image_placeholder and p.get("type") in ("image_url", "input_image"):
                    parts.append("[image]")
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return json.dumps(content, ensure_ascii=False)


def clip_middle(text: str, limit: int, marker: str = CLIP_MARKER) -> str:
    if len(text) <= limit:
        return text
    half = (limit - len(marker)) // 2
    if half <= 0:
        return marker[:max(0, limit)]
    return text[:half] + marker + text[-half:]


def parse_json_object(text: str) -> dict:
    """Extract the outermost JSON object from model output, ignoring prose and code fences."""
    s = text.strip()
    if s.startswith("```"):
        s = _FENCE.sub("", s).strip()
    decoder = json.JSONDecoder()
    start = s.find("{")
    while start != -1:
        try:
            value, _ = decoder.raw_decode(s, start)
        except (ValueError, RecursionError):
            pass
        else:
            if isinstance(value, dict):
                return value
        start = s.find("{", start + 1)
    raise ValueError("no JSON object found")
