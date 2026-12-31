import time
import unittest
from unittest import mock

from rplab import checks
from rplab.client import adapt
from rplab.errors import LLMError, error_kind, retryable
from rplab.messages import parse_request, render
from rplab.pipeline import AnalysisFilter, insert_note
from rplab.store import ResultCache

from .fake import chat


class Messages(unittest.TestCase):
    def test_client_only_fields_are_not_forwarded(self):
        c, _ = parse_request({"messages": chat("Hi."), "temperature": 1, "user": "x", "custom": 1}, "ann")
        self.assertEqual(c.params, {"temperature": 1})

    def test_multimodal_content_survives(self):
        content = [{"type": "text", "text": "Look."},
                   {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
        c, out = parse_request({"messages": [{"role": "user", "content": content}]}, "ann")
        self.assertEqual(out[0]["content"], content)
        self.assertNotIn("base64", render(c, 10_000, {}))

    def test_render_cuts_the_middle_and_keeps_the_pending_turn(self):
        c, _ = parse_request({"messages": chat(*[f"line {i} " + "x" * 400 for i in range(60)], "The newest.")}, "ann")
        text = render(c, 8000, {}, preserve_from=c.messages[-1].idx)
        self.assertLessEqual(len(text), 8000)
        self.assertIn("The newest.", text)

    def test_insert_note(self):
        messages = chat("Hi.", "Draft")
        self.assertEqual([m["content"] for m in insert_note(messages, "N", 1, "system")][-2:], ["N", "Draft"])
        self.assertEqual(insert_note(messages, "N", 1, "append")[1]["content"], "Hi.\n\nN")
        self.assertEqual(messages, chat("Hi.", "Draft"))


class Filter(unittest.TestCase):
    def run_filter(self, text, size):
        f = AnalysisFilter()
        out = "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size))
        return out + f.tail()

    def test_any_split(self):
        for size in (1, 2, 3, 7, 100):
            visible = self.run_filter("<analysis>plan</analysis>\nHello <b>you</b>", size)
            self.assertEqual(visible.strip(), "Hello <b>you</b>")
            self.assertEqual(self.run_filter("<ana is not a tag", size), "<ana is not a tag")
            self.assertEqual(self.run_filter("<an", size), "<an")
            self.assertEqual(self.run_filter("<analysis>never closed", size), "")


class Cache(unittest.TestCase):
    def test_oldest_entries_leave(self):
        c = ResultCache(2)
        for k in "abc":
            c.get_or_compute(k, lambda k=k: k.upper())
        self.assertIsNone(c.read("a"))
        self.assertEqual(c.read("c"), "C")

    def test_failures_are_not_cached(self):
        c = ResultCache()

        def fail():
            raise LLMError("HTTP 500: x")
        with self.assertRaises(LLMError):
            c.get_or_compute("k", fail)
        self.assertEqual(c.get_or_compute("k", lambda: "v"), ("v", False))


class Errors(unittest.TestCase):
    def test_kinds(self):
        for text, kind in (("HTTP 503: x", "unavailable"), ("HTTP 401: x", "route"),
                           ("HTTP 400: bad field", "rejected"), ("content_filter", "content")):
            self.assertEqual(error_kind(text), kind, text)
        self.assertTrue(retryable("HTTP 503: x"))
        self.assertFalse(retryable("HTTP 401: x"))

    def test_adapt_leaves_other_errors_alone(self):
        self.assertIsNone(adapt({"temperature": 2}, "HTTP 400: temperature must be at most 1", {}))


class Measurements(unittest.TestCase):
    def test_paragraphs(self):
        rule = checks.sanitize([{"directive": "D1", "kind": "paragraph_count", "min": 2, "max": 2}])
        self.assertEqual(len(rule), 1)
        self.assertEqual(checks.run_checks("One.\n\nTwo.", rule), [])
        broken = checks.run_checks("One.", rule)
        self.assertEqual(len(broken), 1)
        self.assertTrue(checks.describe(broken)[0])

    def test_patterns(self):
        rules = checks.sanitize([{"directive": "D1", "kind": "regex_required", "pattern": r"^\[\d+:\d+\]"},
                                 {"directive": "D2", "kind": "regex_forbidden", "pattern": "suddenly"},
                                 {"directive": "D3", "kind": "regex_required", "pattern": "(broken"}])
        self.assertEqual(len(rules), 2)
        self.assertEqual(checks.run_checks("[10:45] Привет.", rules), [])
        self.assertEqual([v["directive"] for v in checks.run_checks("He suddenly left.", rules)], ["D1", "D2"])

    def test_a_pattern_that_never_ends_is_skipped(self):
        rules = checks.sanitize([{"directive": "D1", "kind": "regex_required", "pattern": "(a|aa)*b"}])
        started = time.monotonic()
        with mock.patch.object(checks, "REGEX_TIMEOUT_S", 0.5), self.assertLogs("rplab.checks"):
            self.assertEqual(checks.run_checks("a" * 5000, rules), [])
        self.assertLess(time.monotonic() - started, 3)


if __name__ == "__main__":
    unittest.main()
