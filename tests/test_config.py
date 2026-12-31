import tempfile
import tomllib
import unittest
from importlib import resources
from pathlib import Path

from rplab import config as C
from rplab.prompts import Prompts
from rplab.record import Template

BASE = {"providers": {"main": {"base_url": "https://api.example/v1/"}}}


def build(**raw):
    return C.from_dict({**BASE, **raw}, {})


class ConfigTest(unittest.TestCase):
    def test_environment_alone(self):
        with tempfile.TemporaryDirectory() as d:
            env = {"RPLAB_CONFIG": "", "RPLAB_BASE_URL": "http://localhost:1/v1", "RPLAB_API_KEY": "k",
                   "RPLAB_WRITER": "w", "RPLAB_HELPER": "h", "RPLAB_PORT": "9000"}
            file = Path(d, "empty.toml")
            file.write_text("")
            c = C.load(str(file), env)
        p = c.profiles["rplab"]
        self.assertEqual((p.writer.model, p.roles["cold"].ref.model, c.server.port), ("w", "h", 9000))
        self.assertNotIn("'k'", repr(c.providers))

    def test_roles_follow_the_writer_until_they_have_a_model(self):
        c = build(defaults={"roles": {"cold": {"model": "fast"}}}, models=[{"id": "a", "writer": "w"}])
        roles = c.profiles["a"].roles
        self.assertEqual((roles["planner"].ref.model, roles["cold"].ref.model), ("w", "fast"))

    def test_the_example_is_valid(self):
        for text in (resources.files("rplab").joinpath("example.toml").read_text("utf-8"),
                     Path(__file__).parents[1].joinpath("examples/full.toml").read_text("utf-8")):
            c = C.from_dict(tomllib.loads(text), {"RPLAB_API_KEY": "k", "RPLAB_TOKEN": "t"})
            self.assertTrue(c.profiles)

    def test_the_reference_example_shows_the_real_defaults(self):
        text = Path(__file__).parents[1].joinpath("examples/full.toml").read_text("utf-8")
        raw = tomllib.loads(text)
        for section, base in ((raw["defaults"]["pipeline"], C.Pipeline()),
                              (raw["defaults"]["writer_options"], C.Writer())):
            shown = {k: tuple(v) if isinstance(v, list) else v for k, v in section.items()}
            self.assertEqual(shown, vars(base))

    def test_errors_name_the_setting(self):
        for raw, word in (
                ({"modles": []}, "modles"), ({"models": [{"id": "a"}]}, "models[0].writer"),
                ({"models": [{"id": "a", "writer": "w"}] * 2}, "twice"),
                ({"models": [{"id": "a", "writer": "w", "set": {"temprature": 1}}]}, "temprature"),
                ({"defaults": {"pipeline": {"planner": "magic"}}}, "planner"),
                ({"defaults": {"pipeline": {"helper_budget_s": "ten"}}}, "helper_budget_s"),
                ({"defaults": {"roles": {"cold": {"model": "x", "provider": "nope"}}}}, "nope"),
                ({"defaults": {"roles": {"state": {"style": "full"}}}}, "style"),
                ({"defaults": {"roles": {"cold": {"params": {"model": "x"}}}}}, "model"),
                ({"defaults": {"reserve": ["everything"]}}, "reserve"),
                ({"server": {"host": "0.0.0.0"}}, "token"), ({"server": {"token_env": "MISSING"}}, "MISSING"),
                ({"server": {"tokens": {"a": "x", "b": "x"}}}, "different"), ({"default_provider": "zzz"}, "zzz")):
            with self.subTest(raw=raw), self.assertRaises(C.ConfigError) as caught:
                build(**raw)
            self.assertIn(word, str(caught.exception))
        with self.assertRaises(C.ConfigError):
            C.from_dict({}, {})


class PromptsTest(unittest.TestCase):
    def test_every_placeholder_is_filled(self):
        p = Prompts(None)
        values = {**Template.parse(p.raw("record.txt")).placeholders(), "MAX_RECORD_CHARS": 1, "MAX_DELTA_CHARS": 1,
                  "PROBLEMS": "", "CHARS": 1, "BLOCK": "", "KINDS": "", "DIRECTIVES": ""}
        folder = resources.files("rplab").joinpath("prompts")
        names = [f.name for f in folder.iterdir() if f.name.endswith((".md", ".txt"))]
        self.assertGreater(len(names), 20)
        for name in names:
            with self.subTest(name=name):
                self.assertNotRegex(p.get(name, **values), r"\{\{[A-Z_]+\}\}")

    def test_a_directory_overrides_single_files(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "note_voice.md").write_text("Speak plainly.")
            p = Prompts(Path(d))
            self.assertEqual(p.get("note_voice.md"), "Speak plainly.")
            self.assertTrue(p.get("note_speech.md"))
            Path(d, "note_vioce.md").write_text("typo")
            with self.assertRaises(ValueError):
                Prompts(Path(d))

    def test_a_custom_record_form(self):
        t = Template.parse("MY_PLAN\nA. GOAL\nWhat happens.\nB. VOICE\nHow it sounds.\nEND_MY_PLAN")
        self.assertTrue(t.framed)
        self.assertEqual(t.problem("MY_PLAN\nA. GOAL\nx\nB. VOICE\ny\nEND_MY_PLAN", 1000), "")
        self.assertTrue(t.problem("MY_PLAN\nA. GOAL\nx\nEND_MY_PLAN", 1000))


if __name__ == "__main__":
    unittest.main()
