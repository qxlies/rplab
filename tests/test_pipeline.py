import threading
import unittest

from rplab.errors import LLMError
from rplab.messages import parse_request
from rplab.store import RetryPlans

from .fake import CARD, Provider, Reply, Session, chat, record, until

LONG = "The lamp turns over the black water while Mira counts the ships and says nothing about the letter. " * 8


class PipelineCase(unittest.TestCase):
    def setUp(self):
        self.up = Provider()
        self.addCleanup(self.up.close)

    def session(self, **options) -> Session:
        return Session(self.up, **options)

    def note(self, index=-1) -> str:
        """The private note the writer received."""
        return next(m["content"] for m in reversed(self.up.of("writer")[index]["messages"])
                    if isinstance(m["content"], str) and "[Planning note" in m["content"])


class FirstTurn(PipelineCase):
    def test_whole_record_and_untouched_messages(self):
        s = self.session()
        messages = chat("Who are you?")
        reply, prepared = s.ask(messages, after=False, temperature=0.7)
        self.assertEqual(reply, "Reply number 1.")
        self.assertEqual(self.up.kinds(), ["cold", "writer"])
        sent = self.up.of("writer")[0]
        self.assertEqual(sent["messages"][:2], messages)
        self.assertEqual(sent["messages"][2]["role"], "system")
        self.assertEqual(sent["temperature"], 0.7)
        self.assertIn(record(), self.note())
        self.assertEqual(prepared.trace["state_skipped"], "no_history")
        self.assertIn("Who are you?", self.up.of("cold")[0]["messages"][0]["content"])

    def test_history_gets_a_scene_state_next_to_the_record(self):
        s = self.session()
        s.ask(chat("Hi.", "Hello.", "Where are we?"), after=False)
        self.assertEqual(sorted(self.up.kinds()), ["cold", "state", "writer"])
        self.assertIn("Mira stands at the window", self.note())
        self.assertNotIn("Where are we?", self.up.of("state")[0]["messages"][0]["content"])

    def test_unusable_records_are_dropped_and_the_reply_still_comes(self):
        for bad in (record().replace("END_RP_RECORD", ""), record().replace("C. LATEST", "D. LATEST"),
                    record("PENDING"), "RP_RECORD\nEND_RP_RECORD", "x" * 20000, Reply(record(), finish="length"),
                    Reply(status=500, text="boom")):
            with self.subTest(bad=str(bad)[:40]):
                self.up.forget()
                self.up.answers["cold"] = lambda n, b, bad=bad: bad
                s = self.session(pipeline={"helper_budget_s": 1})
                reply, prepared = s.ask(chat("Hi."), after=False)
                self.assertTrue(reply)
                self.assertTrue(prepared.trace["planner_failed"].startswith("cold: "))
                self.assertNotIn("Private decision record", self.note())

    def test_translated_headings_and_a_fence_are_fine(self):
        text = record().replace("ACTIVE CONTRACT", "АКТИВНЫЙ КОНТРАКТ")
        self.up.answers["cold"] = lambda n, b: "```text\n" + text + "\n```"
        self.session().ask(chat("Привет."), after=False)
        self.assertIn("АКТИВНЫЙ КОНТРАКТ", self.note())

    def test_short_free_form_note_is_accepted(self):
        self.up.answers["cold"] = lambda n, b: "Answer briefly, in character [#1]."
        self.session().ask(chat("Hi."), after=False)
        self.assertIn("Answer briefly, in character", self.note())

    def test_the_budget_ends_the_wait(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.up.answers["cold"] = lambda n, b: Reply(record(), wait_for=gate)
        reply, prepared = self.session(pipeline={"helper_budget_s": 0.2}).ask(chat("Hi."), after=False)
        self.assertTrue(reply)
        self.assertEqual(prepared.trace["planner_failed"], "cold: timeout")
        self.assertLess(prepared.trace["prepare_ms"], 2000)

    def test_an_oversized_record_asks_for_a_shorter_one_next_time(self):
        self.up.answers["cold"] = lambda n, b: "x " * 9000 if n == 1 else record()
        s = self.session()
        _, first = s.ask(chat("Hi."), after=False)
        _, second = s.ask(chat("Hi."), after=False)
        self.assertEqual((first.trace["record_form"], second.trace["record_form"]), ("framed", "concise"))
        self.assertIn("300–500 words", self.up.of("cold")[1]["messages"][0]["content"])


class NextTurn(PipelineCase):
    def play(self, s, *turns):
        """One finished exchange, then the next user message in the same chat."""
        messages = chat(*turns)
        reply, _ = s.ask(messages)
        s.settle()
        self.up.forget()
        return messages + [{"role": "assistant", "content": reply}, {"role": "user", "content": "Go on."}]

    def test_prepared_record_and_state_are_reused(self):
        s = self.session()
        following = self.play(s, "Hi.", "Hello.", "Tell me more.")
        _, prepared = s.ask(following, after=False)
        self.assertEqual(self.up.kinds(), ["delta", "writer"])
        self.assertEqual((prepared.trace["plan_match"], prepared.trace["state_match"]), ("exact", "exact"))
        self.assertEqual(prepared.trace["delta"], "keep")
        self.assertIn("Known so far [#1].", self.note())
        self.assertIn("Answer the newest line.", self.note())

    def test_the_client_may_trim_the_reply(self):
        self.up.answers["writer"] = lambda n, b: "\n  A reply with edges. \n"
        s = self.session()
        following = self.play(s, "Hi.", "Hello.", "More.")
        following[-2]["content"] = following[-2]["content"].strip()
        _, prepared = s.ask(following, after=False)
        self.assertEqual(prepared.trace["plan_match"], "exact")

    def test_replace_hides_the_prepared_record(self):
        self.up.answers["delta"] = lambda n, b: "REPLACE_AHEAD\nThe lamp is red.\nEND_DELTA"
        s = self.session()
        s.ask(self.play(s, "Hi.", "Hello.", "More."), after=False)
        self.assertIn("The lamp is red.", self.note())
        self.assertNotIn("Known so far", self.note())

    def test_a_bad_update_drops_the_record(self):
        for bad in ("Just go on.", "KEEP_AHEAD\nEND_DELTA", "KEEP_AHEAD\nPENDING\nEND_DELTA",
                    "KEEP_AHEAD\nx\nREPLACE_AHEAD\ny\nEND_DELTA", "KEEP_AHEAD\n" + "y" * 7000 + "\nEND_DELTA"):
            with self.subTest(bad=bad[:30]):
                self.up.answers["delta"] = lambda n, b, bad=bad: bad
                s = self.session()
                _, prepared = s.ask(self.play(s, "Hi.", "Hello.", "More."), after=False)
                self.assertTrue(prepared.trace["planner_failed"].startswith("delta: "))
                self.assertNotIn("Known so far", self.note())

    def test_an_edited_history_is_planned_afresh(self):
        s = self.session()
        following = self.play(s, "Hi.", "Hello.", "More.")
        following[1]["content"] = "Hi, I am the harbour master."
        _, prepared = s.ask(following, after=False)
        self.assertEqual(prepared.trace["plan_match"], "")
        self.assertEqual(sorted(self.up.kinds()), ["cold", "state", "writer"])

    def test_another_user_shares_nothing(self):
        s = self.session()
        following = self.play(s, "Hi.", "Hello.", "More.")
        _, prepared = s.ask(following, user="bob", after=False)
        self.assertEqual((prepared.trace["plan_match"], prepared.trace["state_match"]), ("", ""))

    def test_a_sliding_window_keeps_the_preparation(self):
        self.up.answers["ahead"] = lambda n, b: record("PENDING\nThe letter is hidden [#5].")
        self.up.answers["writer"] = lambda n, b: LONG
        s = self.session()
        following = self.play(s, "One.", "Two.", "Three.", "Four.", "Five.")
        shorter = following[:1] + following[3:]  # the first exchange fell out of the window
        _, prepared = s.ask(shorter, after=False)
        self.assertEqual(prepared.trace["plan_match"], "lineage")
        self.assertIn("The letter is hidden [#3].", self.note())

    def test_a_source_outside_the_window_forces_a_new_record(self):
        self.up.answers["ahead"] = lambda n, b: record("PENDING\nFrom the first line [#1].")
        self.up.answers["writer"] = lambda n, b: LONG
        s = self.session()
        following = self.play(s, "One.", "Two.", "Three.", "Four.", "Five.")
        s.ask(following[:1] + following[3:], after=False)
        self.assertIn("cold", self.up.kinds())
        self.assertNotIn("From the first line", self.note())

    def test_a_quick_next_turn_waits_for_the_running_preparation(self):
        gate = threading.Event()
        self.up.answers["ahead"] = lambda n, b: Reply(record("PENDING\nKnown so far [#1]."), wait_for=gate)
        s = self.session()
        messages = chat("Hi.", "Hello.", "More.")
        reply, _ = s.ask(messages)
        threading.Timer(0.2, gate.set).start()
        _, prepared = s.ask(messages + [{"role": "assistant", "content": reply}, {"role": "user", "content": "On."}],
                            after=False)
        self.assertEqual(prepared.trace["ahead_source"], "joined")
        self.assertEqual(len(self.up.of("ahead")), 1)

    def test_an_instruction_after_the_last_message_is_not_shared(self):
        s = self.session()
        following = self.play(s, "Hi.", "Hello.", "More.") + [{"role": "system", "content": "Answer in verse."}]
        _, prepared = s.ask(following, after=False)
        self.assertIn("cold", self.up.kinds())
        self.assertIn("Answer in verse.", self.up.of("cold")[0]["messages"][0]["content"])
        self.assertNotIn("state", self.up.kinds())

    def test_without_a_cold_planner_the_strong_one_and_the_update_run(self):
        s = self.session(pipeline={"cold_planner": False, "prepare_next": False})
        _, prepared = s.ask(chat("Hi.", "Hello.", "More."))
        self.assertEqual(sorted(self.up.kinds()), ["ahead", "delta", "state", "writer"])
        self.assertEqual(prepared.trace["ahead_source"], "computed")

    def test_a_single_question_prepares_nothing(self):
        s = self.session()
        s.ask(chat("Summarise this.", system=""))
        s.settle()
        self.assertEqual(self.up.kinds(), ["cold", "writer"])

    def test_rerolls_get_a_shared_plan_after_the_second_answer(self):
        s = self.session()
        messages = chat("Hi.", "Hello.", "More.")
        for _ in range(2):
            s.ask(messages)
            s.settle()
        self.up.forget()
        _, prepared = s.ask(messages, after=False)
        self.assertEqual(prepared.trace["plan_match"], "exact")
        self.assertNotIn("cold", self.up.kinds())


class Writing(PipelineCase):
    def test_failures_before_any_text_are_retried(self):
        answers = [Reply(status=503, text="overloaded"), Reply("  \n"), Reply("Fine.")]
        self.up.answers["writer"] = lambda n, b: answers[n - 1]
        reply, prepared = self.session().ask(chat("Hi."), after=False)
        self.assertEqual((reply, prepared.trace["writer_retries"]), ("Fine.", 2))

    def test_a_cut_reply_is_an_error_not_a_second_reply(self):
        self.up.answers["writer"] = lambda n, b: Reply("Half of", cut=True)
        with self.assertRaisesRegex(LLMError, "ended unexpectedly"):
            self.session().ask(chat("Hi."), after=False)
        self.assertEqual(len(self.up.of("writer")), 1)

    def test_a_refusal_is_asked_again_without_the_note(self):
        def writer(n, body):
            noted = any("[Planning note" in str(m["content"]) for m in body["messages"])
            return Reply(finish="content_filter") if noted else "Fine."
        self.up.answers["writer"] = writer
        reply, prepared = self.session().ask(chat("Hi."), after=False)
        self.assertEqual(reply, "Fine.")
        self.assertTrue(prepared.trace["note_dropped"])

    def test_a_rejected_setting_is_adapted(self):
        def writer(n, body):
            if body.get("reasoning_effort") == "minimal":
                return Reply(status=400, text="reasoning_effort: unsupported value")
            if body["max_tokens"] > 4096:
                return Reply(status=400, text="max_tokens is too large, at most 4096")
            return "Fine."
        self.up.answers["writer"] = writer
        self.session().ask(chat("Hi."), after=False, reasoning_effort="minimal", max_tokens=500)
        last = self.up.of("writer")[-1]
        self.assertEqual((last["reasoning_effort"], last["max_tokens"]), ("low", 500))

    def test_a_bad_request_is_not_repeated(self):
        self.up.answers["writer"] = lambda n, b: Reply(status=400, text="temperature must be at most 1")
        with self.assertRaises(LLMError):
            self.session().ask(chat("Hi."), after=False, temperature=1.9)
        self.assertEqual(len(self.up.of("writer")), 1)

    def test_the_cap_is_for_visible_text(self):
        self.up.answers["writer"] = lambda n, b: "x" * 500
        reply, _ = self.session().ask(chat("Hi."), after=False, max_tokens=25)
        self.assertEqual(len(reply), 100)
        self.assertEqual(self.up.of("writer")[0]["max_tokens"], 6025)

    def test_without_an_allowance_the_cap_is_passed_as_is(self):
        self.up.answers["writer"] = lambda n, b: "x" * 500
        reply, _ = self.session(writer={"reasoning_allowance": 0}).ask(chat("Hi."), after=False, max_tokens=25)
        self.assertEqual((len(reply), self.up.of("writer")[0]["max_tokens"]), (500, 25))

    def test_defaults_and_set(self):
        s = self.session(model={"defaults": {"temperature": 0.9, "reasoning_effort": "low"},
                                "set": {"top_p": 0.5}})
        s.ask(chat("Hi."), after=False, top_p=1, reasoning={"max_tokens": 100})
        sent = self.up.of("writer")[0]
        self.assertEqual((sent["temperature"], sent["top_p"], sent["reasoning"]), (0.9, 0.5, {"max_tokens": 100}))
        self.assertNotIn("reasoning_effort", sent)


class Planners(PipelineCase):
    def test_direct(self):
        self.session(pipeline={"planner": "direct"}).ask(chat("Hi.", "Hello.", "More."), after=False)
        self.assertEqual(sorted(self.up.kinds()), ["cold", "state", "writer"])
        self.assertIn(record(), self.note())

    def test_self(self):
        self.session(pipeline={"planner": "self"}).ask(chat("Hi."), after=False, max_tokens=50)
        self.assertEqual(self.up.kinds(), ["self", "writer"])
        self.assertEqual(self.up.of("self")[0]["model"], "writer")
        self.assertIn(record(), self.note())
        self.assertNotIn("<analysis>", self.note())

    def test_steer_and_none(self):
        self.session(pipeline={"planner": "steer"}).ask(chat("Hi."), after=False)
        self.assertIn("Think before you write", self.note())
        self.session(pipeline={"planner": "none", "scene_summary": False}).ask(chat("Hi."), after=False)
        self.assertEqual(self.up.kinds(), ["writer", "writer"])

    def test_inline_hides_the_record(self):
        self.up.answers["writer"] = lambda n, b: Reply(
            parts=["<ana", "lysis>secret", " plan</ANALYSIS>", "\n\n", " Hello."])
        reply, _ = self.session(pipeline={"planner": "inline"}).ask(chat("Hi."), after=False)
        self.assertEqual(reply, " Hello.")

    def test_other_planners_leave_such_tags_alone(self):
        self.up.answers["writer"] = lambda n, b: "<analysis>part of the story</analysis> Hello."
        reply, _ = self.session().ask(chat("Hi."), after=False)
        self.assertTrue(reply.startswith("<analysis>"))


class Drafts(PipelineCase):
    def test_the_note_goes_before_a_draft(self):
        s = self.session()
        s.ask(chat("Hi.", "Mira turns and"), after=False)
        roles = [m["role"] for m in self.up.of("writer")[0]["messages"]]
        self.assertEqual(roles, ["system", "user", "system", "assistant"])

    def test_an_explicit_draft_is_named_as_such(self):
        messages = chat("Hi.", "Mira turns and ")
        messages[-1]["prefix"] = True
        self.session().ask(messages, after=False)
        self.assertIn("unfinished draft", self.note())
        self.assertIn("UNFINISHED REPLY", self.up.of("cold")[0]["messages"][0]["content"])
        self.assertNotIn("prefix", self.up.of("writer")[0]["messages"][-1])


class Wishes(PipelineCase):
    def test_reserved_choices_reach_the_planner_and_the_writer(self):
        s = self.session(model={"reserve": ["thoughts", "actions"], "plan_note": "Slow burn.", "wishes": ["voice"]})
        s.ask(chat("Hi."), after=False)
        plan = self.up.of("cold")[0]["messages"][0]["content"]
        self.assertIn("Slow burn.", plan)
        self.assertIn("Leave my character's thoughts to me.", plan)
        self.assertIn("to the user: actions, thoughts.", self.note())
        self.assertNotIn("Slow burn.", self.note())

    def test_a_missing_record_leaves_the_plain_wish(self):
        self.up.answers["cold"] = lambda n, b: Reply(status=400, text="no")
        self.session(model={"wishes": ["plot"]}).ask(chat("Hi."), after=False)
        self.assertIn("Consider the consequences of the last action.", self.note())

    def test_note_roles(self):
        self.session(writer={"note_role": "user"}).ask(chat("Hi."), after=False)
        self.assertEqual([m["role"] for m in self.up.of("writer")[-1]["messages"]], ["system", "user", "user"])
        self.session(writer={"note_role": "append"}).ask(chat("Hi."), after=False)
        last = self.up.of("writer")[-1]["messages"]
        self.assertEqual([m["role"] for m in last], ["system", "user"])
        self.assertTrue(last[-1]["content"].startswith("Hi.\n\n[Planning note"))


class CardsAndChecks(PipelineCase):
    SYSTEM = "Mira keeps the lighthouse. Write two paragraphs. " * 10

    def test_cards_are_made_once_in_the_background(self):
        s = self.session()
        _, first = s.ask(chat("Hi.", system=self.SYSTEM), after=False)
        self.assertEqual(first.trace["cards_pending"], 1)
        until(lambda: s.pipe.cards.cache._data)
        _, second = s.ask(chat("Hi there.", system=self.SYSTEM), user="bob", after=False)
        self.assertEqual(second.trace["cards_pending"], 0)
        self.assertEqual(len(self.up.of("card")), 1)
        self.assertIn("D1 [B1 · must · length] Write two paragraphs", self.note())
        self.assertIn("F1 [B1 · identity] Mira: keeps the lighthouse", self.up.of("cold")[1]["messages"][0]["content"])

    def test_a_malformed_card_is_ignored(self):
        self.up.answers["card"] = lambda n, b: '{"block_type": "x", "directives": ["text"]}'
        s = self.session(pipeline={"cards_wait_s": 3})
        reply, prepared = s.ask(chat("Hi.", system=self.SYSTEM), after=False)
        self.assertTrue(reply)
        self.assertEqual(prepared.trace["cards_pending"], 1)

    def test_a_repair_is_kept_only_when_it_helps(self):
        for repaired, expected in (("One.\n\nTwo.", "One.\n\nTwo."), ("Still one.", "Reply number")):
            with self.subTest(expected=expected):
                self.up.answers["repair"] = lambda n, b, r=repaired: r
                s = self.session(pipeline={"checks": "repair", "cards_wait_s": 3})
                messages = chat("Hi.", system=self.SYSTEM)
                reply, prepared = s.ask(messages, after=False)
                c, _ = parse_request({"messages": messages}, "ann")
                self.assertTrue(s.pipe.check(c, prepared, s.profile, reply).startswith(expected))
        self.assertEqual(CARD["directives"][0]["count_scope"], "whole_reply")


class RetryReuse(PipelineCase):
    def test_a_failed_reply_keeps_its_record_for_one_retry(self):
        plans, s = RetryPlans(ttl=30), self.session(writer={"attempts": 1})
        self.up.answers["writer"] = lambda n, b: Reply(status=503, text="busy") if n == 1 else "Fine."
        with plans.request("ann", "rp") as claim:
            with self.assertRaises(LLMError):
                s.ask(chat("Hi."), retry=claim, after=False)
            self.assertEqual(claim.offer_ttl, 30)
            claim.publish()
        with plans.request("ann", "rp") as claim:
            _, prepared = s.ask(chat("Hi."), retry=claim, after=False)
        self.assertTrue(prepared.trace["plan_reused"])
        self.assertEqual(len(self.up.of("cold")), 1)

    def test_a_changed_request_does_not_get_it(self):
        plans, s = RetryPlans(ttl=30), self.session()
        with plans.request("ann", "rp") as claim:
            s.ask(chat("Hi."), retry=claim, after=False)
            claim.publish()
        with plans.request("ann", "rp") as claim:
            _, prepared = s.ask(chat("Hi!"), retry=claim, after=False)
        self.assertNotIn("plan_reused", prepared.trace)
        self.assertEqual(len(self.up.of("cold")), 2)


if __name__ == "__main__":
    unittest.main()
