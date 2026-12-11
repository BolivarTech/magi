"""Definitions run against the scripted backend: validation and config surgery."""

import pathlib
import shutil
import tempfile
import tomllib
import types
import unittest
from unittest import mock

from smoke import runs
from smoke.errors import HarnessError
from smoke.tests import support

# [CP2-9-C5] [code_review] as `magi init` writes it (src/defaults.rs, render_code_review_section): `=`
# aligned with spaces and a commented-out key, so a rewrite that only knows `key = ` duplicates a key.
CONFIG = ('base_url = "http://localhost:11434/v1"\n'
          '[embedding]\nmodel = "nomic"\ndim = 4\n'
          '[code_review]\n# base_url = "http://localhost:11434/v1"\n'
          'model          = "clef:cloud"\nmin_confidence = 0.40\ntimeout_secs   = 60\n'
          '[[code_review.fallback]]\nmodel = "nimble"\nmin_confidence = 0.32\n'
          '[[code_review.fallback]]\nmodel = "clef-flash"\n')
SCRIPT = runs.Script(mages=tuple((s, runs.MageReply("approve")) for s in runs.SEATS),
                     gate_chain=(runs.GateModel("gate-a", runs.SCRIPTED_GATE_LEAN, 0.99),
                                 runs.GateModel("gate-b", runs.SCRIPTED_GATE_FAIL)))


def _definition(**overrides):
    base = dict(run_id="RX", argv=("code-review", "-w", runs.REVIEW_WORKSPACE_TOKEN), stdin=b"",
                needs_trio=False, payload_size=runs.PAYLOAD_SMALL, timeout_s=60, scripted=SCRIPT)
    base.update(overrides)
    return runs.RunDefinition(**base)


class ScriptedDefinitionTests(unittest.TestCase):

    def test_a_scripted_definition_is_accepted(self) -> None:
        self.assertIs(SCRIPT, _definition().scripted)

    def test_a_scripted_run_refuses_every_other_backend_arrangement(self) -> None:
        for overrides in ({"records_requests": True}, {"forbids_model_calls": True},
                          {"unreachable_embedder": True}, {"needs_trio": True},
                          {"argv": ("code-review",)}):
            with self.subTest(overrides=overrides), self.assertRaises(HarnessError):
                _definition(**overrides)


class RewriteCodeReviewTests(unittest.TestCase):

    def _config(self, text=CONFIG):
        path = support.scratch_dir(self) / "magi.toml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_the_chain_and_keys_replace_the_configured_ones(self) -> None:
        path = self._config()
        runs.rewrite_code_review(path, SCRIPT.gate_chain, (("suppress_file", "rules/a.toml"),))
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        section = parsed["code_review"]
        self.assertEqual(("gate-a", 0.99), (section["model"], section["min_confidence"]))
        self.assertEqual([{"model": "gate-b"}], section["fallback"])
        self.assertEqual("rules/a.toml", section["suppress_file"])
        self.assertEqual(60, section["timeout_secs"])
        self.assertEqual(4, parsed["embedding"]["dim"])
        # [CP2-15-C1] «Everything else unchanged» where a chain key collides: the same-named keys of
        # other sections (embedding.model, the root base_url) keep their values.
        self.assertEqual("nomic", parsed["embedding"]["model"])
        self.assertEqual("http://localhost:11434/v1", parsed["base_url"])

    def test_a_section_after_code_review_is_left_intact(self) -> None:
        # [CP2-18-C2] [RD18-P1] Removing the old fallback tables stops at the next section header.
        path = self._config(CONFIG + '[memory]\nmode = "selective"\n')
        runs.rewrite_code_review(path, SCRIPT.gate_chain, ())
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual({"mode": "selective"}, parsed["memory"])
        self.assertEqual([{"model": "gate-b"}], parsed["code_review"]["fallback"])

    def test_an_empty_chain_keeps_the_configured_chain(self) -> None:
        path = self._config()
        runs.rewrite_code_review(path, (), (("context_file", "docs/ctx.md"),))
        section = tomllib.loads(path.read_text(encoding="utf-8"))["code_review"]
        self.assertEqual("clef:cloud", section["model"])
        self.assertEqual(2, len(section["fallback"]))
        self.assertEqual("docs/ctx.md", section["context_file"])

    def test_a_config_without_the_table_is_a_harness_error(self) -> None:
        with self.assertRaises(HarnessError):
            runs.rewrite_code_review(self._config('base_url = "x"\n'), SCRIPT.gate_chain, ())

    def test_a_value_with_quotes_backslashes_or_control_characters_round_trips_and_adds_no_key(self) -> None:
        # [CP2-1-C16] A value is data, never TOML: it cannot close its string or open a key or table.
        # [CP2-14-C2] Every control character TOML refuses raw (CR, NUL, ESC, DEL), not only the newline.
        path = self._config()
        value = 'a"b\\c\n[x]\nevil = 1 # d\t\r\x00\x1b\x7f'
        runs.rewrite_code_review(path, (), (("context_file", value),))
        parsed = tomllib.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(value, parsed["code_review"]["context_file"])
        self.assertNotIn("x", parsed)
        self.assertNotIn("evil", parsed["code_review"])
        with self.assertRaises(HarnessError):
            runs.rewrite_code_review(path, (), (("bad key", "v"),))
        # [CP2-6-C3] A repeated key is a script defect, never a TOML the product would refuse.
        with self.assertRaises(HarnessError):
            runs.rewrite_code_review(path, (), (("context_file", "a.md"), ("context_file", "b.md")))

    def test_a_chain_key_named_in_keys_is_a_harness_error(self) -> None:
        # [CP2-14-C2] model, min_confidence and fallback belong to the chain, with or without one.
        for chain in (SCRIPT.gate_chain, ()):
            for key in ("model", "min_confidence", "fallback"):
                with self.subTest(chain=len(chain), key=key), self.assertRaises(HarnessError):
                    runs.rewrite_code_review(self._config(), chain, ((key, "x"),))

    def test_a_key_already_in_the_table_is_replaced_in_place(self) -> None:
        # [CP2-14-C2] One key in the written toml, holding the script's value.
        path = self._config(CONFIG.replace('timeout_secs   = 60\n',
                                           'timeout_secs   = 60\ncontext_file   = "old.md"\n'))
        runs.rewrite_code_review(path, (), (("context_file", "new.md"),))
        text = path.read_text(encoding="utf-8")
        self.assertEqual("new.md", tomllib.loads(text)["code_review"]["context_file"])
        self.assertEqual(1, text.count("context_file"))

    def test_a_head_without_a_threshold_drops_the_configured_one(self) -> None:
        # [CP2-14-C2] chain[0].min_confidence is None: the config's 0.40 does not survive the rewrite.
        path = self._config()
        runs.rewrite_code_review(path, (runs.GateModel("gate-b", runs.SCRIPTED_GATE_FAIL),), ())
        section = tomllib.loads(path.read_text(encoding="utf-8"))["code_review"]
        self.assertEqual("gate-b", section["model"])
        self.assertNotIn("min_confidence", section)
        self.assertEqual([], section.get("fallback", []))

    def test_the_embedding_dimension_is_read_and_validated(self) -> None:
        self.assertEqual(4, runs.embedding_dim(self._config()))
        for text in ('[embedding]\nmodel = "m"\n', '[embedding]\ndim = 0\n', '[embedding]\ndim = "4"\n'):
            with self.subTest(text=text), self.assertRaises(HarnessError):
                runs.embedding_dim(self._config(text))


class ScriptedExecutionTests(unittest.TestCase):
    """The executor points the product at the scripted backend and keeps what it was asked."""

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_the_product_sees_the_backend_and_the_scripted_chain_at_call_time(self) -> None:
        seen = {}

        def invoke(argv, stdin, env, timeout, cwd):
            text = (pathlib.Path(cwd) / ".magi" / "magi.toml").read_text(encoding="utf-8")
            seen["config"], seen["env"] = tomllib.loads(text), dict(env or {})
            return runs.ProductOutput(stdout=b"", stderr=b"", exit_code=0, command=list(argv))

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            magi = root / ".magi"
            magi.mkdir()
            (magi / "magi.toml").write_text(CONFIG, encoding="utf-8")
            binary = mock.Mock()
            binary.invoke.side_effect = invoke
            env = types.SimpleNamespace(root=root, magi_dir=magi, scratch_dir=root / "scratch")
            executor = runs.RunExecutor(binary=binary, env=env,
                                        config=types.SimpleNamespace(passphrase="toy"))
            result = executor.execute(_definition())
        url = seen["env"].get("OPENAI_BASE_URL", "")
        self.assertTrue(url.startswith("http://127.0.0.1:") and url.endswith("/v1"), url)
        self.assertEqual(url, seen["config"]["base_url"])
        self.assertEqual("gate-a", seen["config"]["code_review"]["model"])
        self.assertEqual("", seen["env"].get("MAGI_PROVIDER"))
        self.assertEqual((), result.scripted_requests)
