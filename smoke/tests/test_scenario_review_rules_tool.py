# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""S71 judges the agent's code-review tool with context and suppressions."""

import dataclasses
import json
import unittest

from smoke import runs
from smoke.outcome import Outcome
from smoke.scenarios import review_rules_tool as tool
from smoke.tests import support


def _envelope(ok, result):
    return {"run_id": "r", "tool_calls": [{"name": "code-review", "input": {}, "result": result,
                                           "ms": 1, "ok": ok}]}


def _result(run_id, document, requests=()):
    return dataclasses.replace(support.scenario_result(run_id, document=document),
                               scripted_requests=tuple(requests))


SUMMARY = json.dumps({"report": "r", "code_review": {"suppressed": [
    {"file": "scripted/config.py", "line": 135, "suppress_file": "rules/a.toml"}]}})
CHAT = runs.ScriptedRequest("POST", "/api/chat", b"{}")
NEVER_SENT = f"context .magi/magi.toml: {runs.RULES_NEVER_SENT_CAUSE}"  # [CP2-13-C4]


class S71Tests(unittest.TestCase):

    def _runs(self, r44=None, r45=None, r46=None, r45b=None):
        return {"R44": r44 or _result("R44", _envelope(False, "invalid arguments: unknown field suppress")),
                "R45": r45 or _result("R45", _envelope(False, "context: path is outside the workspace")),
                "R46": r46 or _result("R46", _envelope(True, SUMMARY), [CHAT]),
                # [CP2-13-C4] R45b: the never-sent refusal (decision 11).
                "R45b": r45b or _result("R45b", _envelope(False, NEVER_SENT))}

    def _outcomes(self, **runs_):
        return {f.assertion: f.outcome for f in support.scenario_findings("S71", self._runs(**runs_))}

    def test_refusals_and_a_suppressing_tool_review_pass(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in tool.S71_ASSERTIONS}, self._outcomes())

    def test_a_suppress_field_that_ran_a_review_fails(self) -> None:
        r44 = _result("R44", _envelope(True, SUMMARY), [CHAT])
        self.assertEqual(Outcome.FAIL, self._outcomes(r44=r44)[tool.S71_ASSERTIONS[0]])

    def test_a_suppress_field_accepted_without_a_model_call_still_fails(self) -> None:
        # [CP2-4-C13] S71.1 judges the refusal (ok == false) as well as the absence of model calls.
        r44 = _result("R44", _envelope(True, SUMMARY))
        self.assertEqual(Outcome.FAIL, self._outcomes(r44=r44)[tool.S71_ASSERTIONS[0]])

    def test_no_tool_call_at_all_fails_rather_than_passing(self) -> None:
        r45 = _result("R45", {"run_id": "r", "tool_calls": []})
        self.assertEqual(Outcome.FAIL, self._outcomes(r45=r45)[tool.S71_ASSERTIONS[1]])

    def test_no_tool_call_fails_the_refusal_and_the_suppression_assertions_too(self) -> None:
        # [CP2-12-C4] The empty-tool_calls FAIL rule holds for every S71 assertion, not only S71.2.
        empty = {"run_id": "r", "tool_calls": []}
        self.assertEqual(Outcome.FAIL, self._outcomes(r44=_result("R44", empty))[tool.S71_ASSERTIONS[0]])
        self.assertEqual(Outcome.FAIL, self._outcomes(r46=_result("R46", empty, [CHAT]))[tool.S71_ASSERTIONS[2]])

    def test_a_tool_review_that_ignored_the_toml_fails(self) -> None:
        r46 = _result("R46", _envelope(True, json.dumps({"report": "r", "code_review": {"suppressed": []}})),
                      [CHAT])
        self.assertEqual(Outcome.FAIL, self._outcomes(r46=r46)[tool.S71_ASSERTIONS[2]])

    def test_a_refusal_after_a_gate_call_still_fails(self) -> None:
        # [CP2-1-C20] Every recorded request counts, at either review route, wherever it sits in the record.
        probe = runs.ScriptedRequest("POST", "/api/show", b"{}")
        gate = runs.ScriptedRequest("POST", "/v1/systemone", b"{}")
        r44 = _result("R44", _envelope(False, "invalid arguments: unknown field suppress"), [probe, gate])
        self.assertEqual(Outcome.FAIL, self._outcomes(r44=r44)[tool.S71_ASSERTIONS[0]])
        # [CP2-2-C13] The principal's own route and the embedder are not review calls.
        principal = runs.ScriptedRequest("POST", "/v1/chat/completions", b"{}")
        embed = runs.ScriptedRequest("POST", "/v1/embeddings", b"{}")
        r45 = _result("R45", _envelope(False, "context: path is outside the workspace"), [probe, principal, embed])
        self.assertEqual(Outcome.PASS, self._outcomes(r45=r45)[tool.S71_ASSERTIONS[1]])

    def test_a_context_refusal_is_judged_on_both_halves(self) -> None:
        # [CP2-8-C6] S71.2 on its own run: accepted without a model call, and refused after one, both FAIL.
        accepted = _result("R45", _envelope(True, "context: path is outside the workspace"))  # [RD9-P4]
        refused_late = _result("R45", _envelope(False, "context: path is outside the workspace"), [CHAT])
        for case, r45 in (("accepted", accepted), ("refused-late", refused_late)):
            with self.subTest(case=case):
                self.assertEqual(Outcome.FAIL, self._outcomes(r45=r45)[tool.S71_ASSERTIONS[1]])

    def test_a_tool_suppression_attributed_to_another_file_fails(self) -> None:
        # [CP2-8-C6] S71.3's suppress_file half (PM-C8: the tool's result carries it too).
        other = json.dumps({"report": "r", "code_review": {"suppressed": [
            {"file": "scripted/config.py", "line": 135, "suppress_file": "rules/b.toml"}]}})
        r46 = _result("R46", _envelope(True, other), [CHAT])
        self.assertEqual(Outcome.FAIL, self._outcomes(r46=r46)[tool.S71_ASSERTIONS[2]])

    def test_a_tool_suppression_of_another_finding_fails(self) -> None:
        # [RD10-P2] S71.3 names F135: another file or another line is not it, whoever the suppress_file.
        for wrong in ({"file": "scripted/app.py", "line": 135, "suppress_file": "rules/a.toml"},
                      {"file": "scripted/config.py", "line": 136, "suppress_file": "rules/a.toml"}):
            with self.subTest(wrong=wrong):
                other = json.dumps({"report": "r", "code_review": {"suppressed": [wrong]}})
                r46 = _result("R46", _envelope(True, other), [CHAT])
                self.assertEqual(Outcome.FAIL, self._outcomes(r46=r46)[tool.S71_ASSERTIONS[2]])

    def test_each_assertion_is_judged_by_its_own_run(self) -> None:
        # [CP2-1-C21] Assertion i is judged by run i: a failing R45 reddens only the second assertion.
        r45 = _result("R45", _envelope(True, SUMMARY), [CHAT])
        outcomes = self._outcomes(r45=r45)
        self.assertEqual([Outcome.PASS, Outcome.FAIL, Outcome.PASS, Outcome.PASS],
                         [outcomes[a] for a in tool.S71_ASSERTIONS])
        # [CP2-13-C4] And a failing R45b reddens only the fourth.
        r45b = _result("R45b", _envelope(True, SUMMARY), [CHAT])
        outcomes = self._outcomes(r45b=r45b)
        self.assertEqual([Outcome.PASS, Outcome.PASS, Outcome.PASS, Outcome.FAIL],
                         [outcomes[a] for a in tool.S71_ASSERTIONS])

    def test_a_never_sent_context_accepted_or_refused_late_fails(self) -> None:
        # [CP2-13-C4] S71.4 on R45b: accepted (the review ran) and refused after a model call both FAIL.
        ran = _result("R45b", _envelope(True, SUMMARY), [CHAT])
        accepted_quietly = _result("R45b", _envelope(True, NEVER_SENT))
        refused_late = _result("R45b", _envelope(False, NEVER_SENT), [CHAT])
        for case, r45b in (("ran", ran), ("accepted", accepted_quietly), ("refused-late", refused_late)):
            with self.subTest(case=case):
                self.assertEqual(Outcome.FAIL, self._outcomes(r45b=r45b)[tool.S71_ASSERTIONS[3]])

    def test_a_never_sent_context_refused_for_another_cause_or_unnamed_fails(self) -> None:
        # [CP2-13-C4] S71.4's two text halves: the field and the never-sent cause, each required.
        for case, message in (("other cause", "context .magi/magi.toml: is outside the workspace"),
                              ("unnamed field", f"invalid arguments: {runs.RULES_NEVER_SENT_CAUSE}")):
            with self.subTest(case=case):
                r45b = _result("R45b", _envelope(False, message))
                self.assertEqual(Outcome.FAIL, self._outcomes(r45b=r45b)[tool.S71_ASSERTIONS[3]])

    def test_no_tool_call_fails_the_never_sent_assertion_too(self) -> None:
        # [CP2-13-C4] The empty-tool_calls FAIL rule [CP2-12-C4] covers S71.4.
        empty = {"run_id": "r", "tool_calls": []}
        self.assertEqual(Outcome.FAIL, self._outcomes(r45b=_result("R45b", empty))[tool.S71_ASSERTIONS[3]])

    def test_a_refusal_that_does_not_name_its_field_fails(self) -> None:
        # [RD9-P4] S71.1 and S71.2 judge that the refusal names the field it refuses.
        # [RD10-P1] The R45 message carries the containment cause, so only the naming half can fail.
        for index, run_id, message in ((0, "R44", "invalid arguments: unknown field colour"),
                                       (1, "R45", "invalid arguments: path is outside the workspace")):
            with self.subTest(run=run_id):
                outcomes = self._outcomes(**{run_id.lower(): _result(run_id, _envelope(False, message))})
                self.assertEqual(Outcome.FAIL, outcomes[tool.S71_ASSERTIONS[index]])

    def test_a_context_path_refused_only_as_missing_fails(self) -> None:
        # [CP2-9-C1] S71.2's cause half: a refusal that names the field but not the containment cause.
        r45 = _result("R45", _envelope(False, "context ../outside.md: does not exist"))
        self.assertEqual(Outcome.FAIL, self._outcomes(r45=r45)[tool.S71_ASSERTIONS[1]])


class ToolDefinitionTests(unittest.TestCase):

    def test_each_run_scripts_the_tool_call_its_assertion_needs(self) -> None:
        ids = ("R44", "R45", "R46", "R45b")  # [CP2-13-C4] R45b
        calls = {r: json.loads(runs.DEFINITIONS[r].scripted.tool_call.arguments) for r in ids}
        self.assertIn("suppress", calls["R44"])
        self.assertTrue(calls["R45"]["context"].startswith("../"))
        self.assertEqual({"path": "scripted"}, calls["R46"])
        # [CP2-13-C4] R45b names a file the workspace holds and the review never sends.
        self.assertEqual({"path": "scripted", "context": ".magi/magi.toml"}, calls["R45b"])
        # [CP2-3-C15] Without --auto the default tier denies the tool: every run needs it, not only R46.
        for run in ids:
            self.assertIn("--auto", runs.DEFINITIONS[run].argv, run)
        # [CP2-3-C15] The positional binding (assertion i <- run i) holds only while each text names
        # what its run does; a swapped tuple would mislabel every outcome in the certificate.
        self.assertEqual(4, len(tool.S71_ASSERTIONS))
        for text, words in zip(tool.S71_ASSERTIONS,
                               ("suppress field", "context path outside", "suppress_file", "never sends")):
            self.assertIn(words, text)
