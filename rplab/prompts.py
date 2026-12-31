"""Prompt files: the packaged ones, or replacements with the same names from `prompts_dir`."""

from __future__ import annotations

import re
import threading
from pathlib import Path

PACKAGED = Path(__file__).resolve().parent / "prompts"
_PLACEHOLDER = re.compile(r"\{\{([A-Z][A-Z0-9_]*)\}\}")


def fill(template: str, **values) -> str:
    """Single-pass substitution of {{UPPER}} placeholders. Values are never scanned again.

    Roleplay macros such as {{user}} and {{char}} are lowercase and stay as they are.
    """
    return _PLACEHOLDER.sub(lambda m: str(values[m[1]]) if m[1] in values else m[0], template)


class Prompts:
    """Reads each file once. Unknown file names in `prompts_dir` are reported, not ignored."""

    def __init__(self, directory: Path | None = None):
        self.directory = directory
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()
        if directory is not None:
            if not directory.is_dir():
                raise ValueError(f"prompts_dir {directory} is not a directory")
            known = {p.name for p in PACKAGED.iterdir()}
            unknown = sorted(p.name for p in directory.iterdir()
                             if p.suffix in (".md", ".txt") and p.name not in known)
            if unknown:
                raise ValueError(f"prompts_dir has files no prompt uses: {', '.join(unknown[:5])}")

    def raw(self, name: str) -> str:
        with self._lock:
            if name not in self._cache:
                path = self.directory / name if self.directory else None
                if path is None or not path.is_file():
                    path = PACKAGED / name
                self._cache[name] = path.read_text(encoding="utf-8").strip()
            return self._cache[name]

    def get(self, name: str, **values) -> str:
        text = self.raw(name)
        if "{{TURN_CHECKS}}" in text:
            values.setdefault("TURN_CHECKS", self.raw("turn_checks.md"))
        return fill(text, **values)
