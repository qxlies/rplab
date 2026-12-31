"""Failures of the upstream models and what can be done about each kind."""

from __future__ import annotations

import re


class LLMError(RuntimeError):
    """An upstream call failed. The message may quote the provider: never show it to a client."""


class HelperTimeout(LLMError):
    """The time a request may spend on its helpers is over."""

    def __init__(self):
        super().__init__("timed out")


class Refused(LLMError):
    """The model declined on content grounds or returned nothing."""

    def __init__(self, message: str, *, empty: bool = False):
        super().__init__(message)
        self.empty = empty


class Stalled(LLMError):
    """The response sent no data within the start deadline."""

    def __init__(self, seconds: float):
        super().__init__(f"the response sent nothing within {seconds:.0f} s")


class RateLimited(LLMError):
    """The provider asked to wait longer than a retry inside this request can."""

    def __init__(self):
        super().__init__("HTTP 429: rate limit")


class PreparedMiss(LLMError):
    """A prepared result turned out to be unusable; prepare on demand instead."""


class HelperRejected(LLMError):
    """A helper answered, but its text cannot be used. `outcome` is a fixed label."""

    def __init__(self, outcome: str):
        super().__init__(outcome)
        self.outcome = outcome


_CONTENT = re.compile(r"content.?polic|content_filter|safety|moderat|prohibited|blocked|flagged|not allowed|violat|"
                      r"inappropriate", re.I)
_ROUTE = re.compile(r"no providers available|unknown model|model.{0,140}(?:does not exist|not found|is not supported)|"
                    r"no endpoints found|model is not allowed|access denied|invalid api key|incorrect api key|"
                    r"insufficient (?:balance|quota|credits)", re.I)
_TRANSIENT = re.compile(r"ended unexpectedly|interrupted|try again|retry your request|timeout|timed out|temporar|"
                        r"unavailable|overloaded|bad gateway|connection|stream failed", re.I)
_STATUS = re.compile(r"HTTP ([45][0-9]{2})\b", re.I)


def status_of(error: str) -> int:
    match = _STATUS.match(error or "")
    return int(match[1]) if match else 0


def error_kind(error: str) -> str:
    """stalled | empty | route | content | unavailable | rejected | internal."""
    e = error or ""
    status = status_of(e)
    if "sent nothing within" in e:
        return "stalled"
    if "empty reply" in e:
        return "empty"
    if status in (408, 429) or "rate limit" in e.lower():
        return "unavailable"
    if status in (401, 402, 404) or _ROUTE.search(e):
        return "route"
    if _CONTENT.search(e):
        return "content"
    if status >= 500 or (not status and _TRANSIENT.search(e)):
        return "unavailable"
    return "rejected" if status else "internal"


def retryable(error: str) -> bool:
    """Whether the same request may succeed a moment later."""
    status = status_of(error)
    if status and status not in (408, 409, 425, 429, 500, 502, 503, 504, 529):
        return False
    return error_kind(error) in ("stalled", "empty", "unavailable")
