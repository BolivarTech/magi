# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Definitions run against the scripted backend: validation and config surgery."""

import pathlib
import shutil
import tempfile
import tomllib
import types
import unittest
import urllib.request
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

    def test_each_refusal_names_its_combination(self) -> None:
        # [D8 review I1] An Invocation setup step runs before the scripted backend is up, so it would
        # reach the environment's real backend; a Commit step stays allowed.
        cases = (({"records_requests": True}, "records_requests"),
                 ({"forbids_model_calls": True}, "forbids_model_calls"),
                 ({"unreachable_embedder": True}, "unreachable_embedder"),
                 ({"needs_trio": True}, "trio"),
                 ({"argv": ("code-review",)}, runs.REVIEW_WORKSPACE_TOKEN),
                 ({"setup": (runs.Invocation(argv=("code-review",), timeout_s=1),)}, "Invocation"))
        for overrides, named in cases:
            with self.subTest(overrides=overrides), self.assertRaises(HarnessError) as caught:
                _definition(**overrides)
            self.assertIn("scripted", str(caught.exception))
            self.assertIn(named, str(caught.exception))

    def test_a_scripted_run_refuses_the_error_backend_and_a_rotation_naming_each(self) -> None:
        # MAGI FIX (S6 B2 loop3): the error backend would be served beside the scripted one and
        # count into backend_requests; a rotation turns the environment's credential, which a
        # scripted run never reaches, so it would rotate for nothing and guard nothing.
        cases = (({"env": (("OPENAI_BASE_URL", runs.ERROR_BACKEND_TOKEN),)}, "error backend"),
                 ({"rotates": True}, "rotates"))
        for overrides, named in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaises(HarnessError) as caught:
                    _definition(**overrides)
                self.assertIn("scripted", str(caught.exception))
                self.assertIn(named, str(caught.exception))

    def test_every_scripted_gate_model_carries_a_threshold_the_product_accepts(self) -> None:
        # The product refuses a [code_review] model without a min_confidence in [0, 1] (REQ-RV14,
        # src/review/config.rs MissingMinConfidence): exit 2 before any request, so a scripted run
        # whose chain lacks one measures the harness's config, never the gate it scripts.
        scripted = 0
        for run_id, definition in sorted(runs.DEFINITIONS.items()):
            if definition.scripted is None:
                continue
            scripted += 1
            for model in definition.scripted.gate_chain:
                threshold = model.min_confidence
                with self.subTest(run=run_id, model=model.name):
                    self.assertIsInstance(threshold, float)
                    self.assertTrue(0.0 <= threshold <= 1.0)
        # MAGI FIX (S6 A loop4): with no scripted run the loop above checks nothing.
        self.assertGreater(scripted, 0, "no scripted run definition: the check above was vacuous")

    def test_a_commit_setup_step_is_accepted(self) -> None:
        commit = runs.Commit(files=(("a.txt", b"a"),), message="seed")
        self.assertEqual((commit,), _definition(setup=(commit,)).setup)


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
        seeded = CONFIG.replace('timeout_secs   = 60\n', 'timeout_secs   = 60\ncontext_file   = "old.md"\n')
        # MAGI FIX (S6 A loop4): a fixture the replace no longer matches would seed no key to replace.
        self.assertIn('"old.md"', seeded, "the fixture no longer seeds context_file")
        path = self._config(seeded)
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

    def test_a_non_numeric_threshold_is_a_harness_error_and_leaves_the_file(self) -> None:
        # [D8 review m3] The script's threshold is refused by name, never a bare ValueError.
        for chain in ((runs.GateModel("gate-a", runs.SCRIPTED_GATE_LEAN, "high"),),
                      (runs.GateModel("gate-a", runs.SCRIPTED_GATE_LEAN),
                       runs.GateModel("gate-b", runs.SCRIPTED_GATE_FAIL, "low"))):
            path = self._config()
            with self.subTest(chain=chain), self.assertRaises(HarnessError):
                runs.rewrite_code_review(path, chain, ())
            self.assertEqual(CONFIG, path.read_text(encoding="utf-8"))

    def test_the_embedding_dimension_is_read_and_validated(self) -> None:
        self.assertEqual(4, runs.embedding_dim(self._config()))
        for text in ('[embedding]\nmodel = "m"\n', '[embedding]\ndim = -1\n', '[embedding]\ndim = "4"\n',
                     '[embedding]\ndim = true\n', '[embedding]\ndim = 1.5\n'):
            with self.subTest(text=text), self.assertRaises(HarnessError):
                runs.embedding_dim(self._config(text))

    def test_an_autodetect_dimension_of_zero_answers_with_the_default_embedders_size(self) -> None:
        # `dim = 0` is a valid product setting (autodetect), and `magi init` writes it.
        self.assertEqual(768, runs.embedding_dim(self._config('[embedding]\ndim = 0\n')))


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


class _ProductCrashed(Exception):
    """What the stand-in product raises to leave the scripted block abnormally."""


class ScriptedExecutionFailureTests(unittest.TestCase):
    """What a scripted run leaves behind when it ends abnormally, or cannot be staged."""

    def _execute(self, invoke, config: str = CONFIG):
        """Execute the scripted definition with *invoke* as the product, in a temporary environment.

        Returns:
            tuple: The result or the exception that escaped, and the workspace ``magi.toml`` bytes after.
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            magi = root / ".magi"
            magi.mkdir()
            (magi / "magi.toml").write_bytes(config.encode("utf-8"))
            binary = mock.Mock()
            binary.invoke.side_effect = invoke
            env = types.SimpleNamespace(root=root, magi_dir=magi, scratch_dir=root / "scratch")
            executor = runs.RunExecutor(binary=binary, env=env,
                                        config=types.SimpleNamespace(passphrase="toy"))
            try:
                outcome = executor.execute(_definition())
            except (HarnessError, _ProductCrashed) as exc:
                outcome = exc
            staged = root / "scratch" / runs.REVIEW_WORKSPACE_DIR / ".magi" / "magi.toml"
            # MAGI FIX (S6 A loop3, caspar): a failure before the workspace was staged surfaces as itself,
            # not as the FileNotFoundError of reading a config that was never written.
            if not staged.exists() and isinstance(outcome, BaseException):
                raise outcome
            after = staged.read_bytes()
        return outcome, after

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_an_escaping_failure_carries_the_requests_the_backend_saw(self) -> None:
        # [D8 review m4] Like _counted_endpoints: the exit-3 report keeps what was asked.
        def invoke(argv, stdin, env, timeout, cwd):
            request = urllib.request.Request(env["OPENAI_BASE_URL"] + "/embeddings",
                                             data=b'{"model": "nomic", "input": ["x"]}', method="POST")
            support.loopback_open(request).close()
            raise _ProductCrashed("the stand-in product crashed")

        outcome, after = self._execute(invoke)
        self.assertEqual(CONFIG.encode("utf-8"), after)
        self.assertIsInstance(outcome, _ProductCrashed)
        self.assertTrue(any("/v1/embeddings" in note for note in getattr(outcome, "__notes__", ())),
                        getattr(outcome, "__notes__", ()))

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_the_configuration_is_restored_byte_for_byte_after_the_run(self) -> None:
        # [D8 review m5] The rewrite never outlives its run.
        def invoke(argv, stdin, env, timeout, cwd):
            return runs.ProductOutput(stdout=b"", stderr=b"", exit_code=0, command=list(argv))

        outcome, after = self._execute(invoke)
        self.assertIsInstance(outcome, runs.RunResult)
        self.assertEqual(CONFIG.encode("utf-8"), after)

    @unittest.skipUnless(shutil.which("git"), "git is required")
    def test_an_endpoint_left_off_the_backend_refuses_the_run_before_the_product_starts(self) -> None:
        # [D8 review m5] A provider kind the scripted backend cannot stand in for is a harness error.
        product = mock.Mock(side_effect=AssertionError("the product must not start"))
        outcome, after = self._execute(product, CONFIG + '[magi]\nkind = "anthropic"\n')
        self.assertIsInstance(outcome, HarnessError)
        self.assertIn("scripted backend", str(outcome))
        product.assert_not_called()
        self.assertEqual((CONFIG + '[magi]\nkind = "anthropic"\n').encode("utf-8"), after)

