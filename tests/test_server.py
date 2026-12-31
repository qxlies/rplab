import base64
import json
import threading
import unittest

from .fake import Endpoint, Provider, Reply, chat, make_config, until


class ServerCase(unittest.TestCase):
    def setUp(self):
        self.up = Provider()
        self.addCleanup(self.up.close)

    def endpoint(self, **options) -> Endpoint:
        e = Endpoint(self.up, **options)
        self.addCleanup(e.close)
        return e


class Completions(ServerCase):
    def test_whole_reply(self):
        status, body = self.endpoint().chat(chat("Hi."))
        self.assertEqual(status, 200)
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(body["model"], "rp")
        self.assertEqual(body["choices"][0]["message"], {"role": "assistant", "content": "Reply number 1."})
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"], {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})

    def test_stream(self):
        self.up.answers["writer"] = lambda n, b: Reply(parts=["Hel", "lo ", "🌊"], reasoning="hidden")
        text, events, raw = self.endpoint().stream(chat("Hi."))
        self.assertEqual(text, "Hello 🌊")
        self.assertEqual(events[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(events[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(events[-1]["usage"]["total_tokens"], 15)
        self.assertTrue(raw.endswith("data: [DONE]\n\n"))
        self.assertNotIn("hidden", raw)

    def test_keepalive_while_the_plan_is_made(self):
        self.up.answers["cold"] = lambda n, b: Reply("short plan", delay=0.5)
        text, _, raw = self.endpoint().stream(chat("Hi."))
        self.assertEqual(text, "Reply number 1.")
        self.assertIn(": keep-alive\n\n", raw)

    def test_the_next_turn_uses_what_was_prepared(self):
        e = self.endpoint()
        messages = chat("Hi.", "Hello.", "More.")
        text, _, _ = e.stream(messages)
        until(lambda: self.up.of("ahead") and len(self.up.of("state")) > 1)
        self.up.forget()
        e.stream(messages + [{"role": "assistant", "content": text}, {"role": "user", "content": "On."}])
        self.assertIn("delta", self.up.kinds())
        self.assertNotIn("cold", self.up.kinds())

    def test_dynamic_model(self):
        e = self.endpoint()
        status, _ = e.chat(chat("Hi."), model="rplab/vendor/other")
        self.assertEqual((status, self.up.of("writer")[0]["model"]), (200, "vendor/other"))
        status, body = e.chat(chat("Hi."), model="unknown")
        self.assertEqual(status, 404)
        self.assertIn("unknown", body["error"]["message"])

    def test_dynamic_models_can_be_off(self):
        e = self.endpoint(server={"dynamic_models": False})
        self.assertEqual(e.chat(chat("Hi."), model="rplab/vendor/other")[0], 404)
        self.assertEqual(e.chat(chat("Hi."), rplab={"writer": "x"})[0], 400)
        self.assertEqual(e.chat(chat("Hi."), rplab={"roles": {"cold": {"model": "x"}}})[0], 400)
        self.assertEqual(self.up.requests, [])

    def test_repair_streams_only_the_final_text(self):
        e = self.endpoint(pipeline={"checks": "repair", "cards_wait_s": 3})
        text, _, _ = e.stream(chat("Hi.", system="Mira keeps the lighthouse. Write two paragraphs. " * 10))
        self.assertEqual(text, "One.\n\nTwo.")


    def test_check_only_measures(self):
        with self.assertLogs("rplab.server", "INFO") as logs:
            e = self.endpoint(pipeline={"checks": "check", "cards_wait_s": 3})
            text, _, _ = e.stream(chat("Hi.", system="Mira keeps the lighthouse. Write two paragraphs. " * 10))
            until(lambda: any("checks_broken=1" in x for x in logs.output))
        self.assertEqual(text, "Reply number 1.")


class Failures(ServerCase):
    def test_messages_do_not_carry_the_provider_text(self):
        self.up.answers["writer"] = lambda n, b: Reply(status=401, text="key sk-upstream is invalid")
        e = self.endpoint()
        status, body = e.chat(chat("Hi."))
        self.assertEqual(status, 502)
        self.assertNotIn("sk-upstream", json.dumps(body))
        _, events, raw = e.stream(chat("Hi."))
        self.assertEqual(events[-1]["error"]["code"], 502)
        self.assertNotIn("sk-upstream", raw)
        self.assertTrue(raw.endswith("data: [DONE]\n\n"))

    def test_a_failed_stream_can_be_retried_with_the_same_plan(self):
        self.up.answers["writer"] = lambda n, b: Reply(status=503, text="busy") if n == 1 else "Fine."
        e = self.endpoint(writer={"attempts": 1})
        _, events, _ = e.stream(chat("Hi."))
        self.assertIn("reuses the plan", events[-1]["error"]["message"])
        self.assertEqual(e.stream(chat("Hi."))[0], "Fine.")
        self.assertEqual(len(self.up.of("cold")), 1)

    def test_bad_requests(self):
        e = self.endpoint()
        for body, code in ((b"{", 400), (b"[]", 400), ({"model": "rp"}, 400), ({"model": "rp", "messages": []}, 400),
                           ({"model": "rp", "messages": chat("Hi."), "tools": [{}]}, 400),
                           ({"model": "rp", "messages": chat("Hi."), "n": 2}, 400),
                           ({"model": "rp", "messages": [{"role": "user", "content": 5}]}, 400)):
            with self.subTest(body=str(body)[:60]):
                resp, raw = e.request("POST", "/v1/chat/completions", body)
                self.assertEqual(resp.status, code)
                self.assertIn("message", json.loads(raw)["error"])
        self.assertEqual(self.up.requests, [])

    def test_body_limit(self):
        e = self.endpoint(server={"max_body_mb": 0})
        self.assertEqual(e.chat(chat("Hi."))[0], 413)

    def test_logs_hold_no_conversation(self):
        with self.assertLogs("rplab", "DEBUG") as logs:
            e = self.endpoint()
            e.chat(chat("My secret password is swordfish.", system="Hidden lore about krakens."))
            until(lambda: any("status=ok" in x for x in logs.output))
        text = "\n".join(logs.output)
        for private in ("swordfish", "krakens", "Reply number", "ACTIVE CONTRACT", "sk-upstream"):
            self.assertNotIn(private, text)


class Access(ServerCase):
    def test_tokens(self):
        e = self.endpoint(server={"tokens": {"ann": "a-token", "bob": "b-token"}})
        self.assertEqual(e.chat(chat("Hi."))[0], 401)
        self.assertEqual(e.chat(chat("Hi."), headers={"Authorization": "Bearer nope"})[0], 401)
        self.assertEqual(e.request("GET", "/v1/models")[0].status, 401)
        self.assertEqual(e.chat(chat("Hi."), headers={"Authorization": "Bearer b-token"})[0], 200)
        self.assertEqual(e.request("GET", "/health")[0].status, 200)
        self.assertNotIn("b-token", json.dumps(self.up.headers))

    def test_models(self):
        _, raw = self.endpoint().request("GET", "/v1/models")
        self.assertEqual([m["id"] for m in json.loads(raw)["data"]], ["rp"])

    def test_cors(self):
        e = self.endpoint(server={"cors_origins": ["https://app.example"]})
        good, _ = e.request("OPTIONS", "/v1/chat/completions", headers={"Origin": "https://app.example"})
        self.assertEqual(good.status, 204)
        self.assertEqual(good.getheader("Access-Control-Allow-Origin"), "https://app.example")
        bad, _ = e.request("OPTIONS", "/v1/chat/completions", headers={"Origin": "https://evil.example"})
        self.assertIsNone(bad.getheader("Access-Control-Allow-Origin"))

    def test_drain_refuses_new_requests_and_finishes_old_ones(self):
        gate = threading.Event()
        self.up.answers["writer"] = lambda n, b: Reply("Late.", wait_for=gate)
        e = Endpoint(self.up)
        result = []
        t = threading.Thread(target=lambda: result.append(e.chat(chat("Hi."))))
        t.start()
        until(lambda: self.up.of("writer"))
        threading.Timer(0.2, gate.set).start()
        self.assertTrue(e.server.drain())
        t.join(5)
        self.assertEqual(result[0][1]["choices"][0]["message"]["content"], "Late.")


class Presets(ServerCase):
    def test_in_the_body_and_in_a_header(self):
        e = self.endpoint()
        preset = {"writer": "other",
                  "pipeline": {"planner": "none", "scene_summary": False}, "set": {"temperature": 0.3}}
        e.chat(chat("Hi."), rplab=preset)
        header = base64.urlsafe_b64encode(json.dumps(preset).encode()).decode().rstrip("=")
        e.chat(chat("Hi."), headers={"X-RPLab-Preset": header})
        self.assertEqual(self.up.kinds(), ["writer", "writer"])
        for body in self.up.of("writer"):
            self.assertEqual((body["model"], body["temperature"]), ("other", 0.3))
            self.assertNotIn("rplab", body)

    def test_mistakes_are_named(self):
        e = self.endpoint()
        for preset, word in (({"pipeline": {"cache_entries": 1}}, "cache_entries"),
                             ({"roles": {"chef": {"model": "x"}}}, "chef"), ({"pipeline": {"planner": "x"}}, "planner"),
                             ({"roles": {"cold": {"max_tokens": 9}}}, "max_tokens"), ([], "object"),
                             ({"roles": []}, "roles"), ({"provider": "x"}, "provider"), ({"writer": {}}, "writer"),
                             ({"pipeline": {"helper_budget_s": 500}}, "helper_budget_s")):
            with self.subTest(preset=preset):
                status, body = e.chat(chat("Hi."), rplab=preset)
                self.assertEqual(status, 400)
                self.assertIn(word, body["error"]["message"])
        self.assertEqual(e.chat(chat("Hi."), headers={"X-RPLab-Preset": "%%%"})[0], 400)

    def test_can_be_off(self):
        e = self.endpoint(server={"allow_request_presets": False})
        self.assertEqual(e.chat(chat("Hi."), rplab={"writer": "x"})[0], 400)

    def test_user_header(self):
        e = Endpoint(self.up, make_config(self.up.url, server={"tokens": {"app": "t"}, "trust_user_header": True}))
        self.addCleanup(e.close)
        seen = []
        original = e.server.pipeline.prepare
        e.server.pipeline.prepare = lambda c, *a: seen.append(c.user) or original(c, *a)
        e.chat(chat("Hi."), headers={"Authorization": "Bearer t", "X-RPLab-User": "42"})
        e.chat(chat("Hi."), headers={"Authorization": "Bearer t"})
        self.assertEqual(seen, ["app/42", ""])


if __name__ == "__main__":
    unittest.main()
