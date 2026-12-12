"""S61-S72 judge the context and suppression files of a code review."""

import dataclasses
import json
import unittest

from smoke import runs
from smoke.outcome import Outcome
from smoke.scenarios import review_rules as rules
from smoke.tests import support


def _req(path, body):
    return runs.ScriptedRequest("POST", path, body if isinstance(body, bytes) else json.dumps(body).encode())


def _chat(text):
    return _req("/api/chat", {"messages": [{"role": "user", "content": text}]})


def _result(run_id, document=None, requests=(), exit_code=0, stderr=b""):
    result = support.scenario_result(run_id, exit_code=exit_code, document=document, stderr=stderr)
    return dataclasses.replace(result, scripted_requests=tuple(requests))


def _summary(**section):
    return {"run_id": "r", "response": section.pop("response", "## Review\n"), "code_review": section}


SENTINEL = runs.CONTEXT_SENTINEL
PROBE = _req("/api/show", {"model": "m"})


class S61Tests(unittest.TestCase):
    HEALTHY = _summary(batches_planned=3, failed_batches=[], context_file=runs.CONTEXT_PATH)

    def _outcomes(self, document=HEALTHY, requests=None):
        if requests is None:
            requests = [PROBE] + [_chat("system\n" + SENTINEL + "\nbatch %d" % i) for i in range(9)]
        return support.scenario_outcomes("S61", _result("R25", document, requests))

    def test_a_context_in_every_batch_passes(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S61_ASSERTIONS}, self._outcomes())

    def test_one_batch_without_the_context_fails(self) -> None:
        requests = [_chat(SENTINEL)] * 8 + [_chat("no context here")]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S61_ASSERTIONS[0]])

    def test_fewer_than_three_batches_fail_the_planning_assertion(self) -> None:
        document = _summary(batches_planned=2, failed_batches=[], context_file=runs.CONTEXT_PATH)
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S61_ASSERTIONS[1]])

    def test_a_context_in_the_gate_state_fails(self) -> None:
        requests = [_chat(SENTINEL)] * 9 + [_req("/v1/systemone", {"state": {"code": SENTINEL}})]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S61_ASSERTIONS[3]])

    def test_a_missing_context_key_fails(self) -> None:
        document = _summary(batches_planned=3, failed_batches=[], context_file=None)
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S61_ASSERTIONS[2]])

    def test_too_few_trio_requests_fail_even_if_each_carries_the_context(self) -> None:
        # [CP2-8-C3] S61.1's count half (>= 3 x 3): fewer requests would pass «every» on too little evidence.
        requests = [PROBE] + [_chat(SENTINEL)] * 3
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S61_ASSERTIONS[0]])

    def test_a_lost_batch_fails_the_planning_assertion(self) -> None:
        # [CP2-8-C3] S61.2's «lost none» half (failed_batches is a list of [batch, cause] pairs).
        document = _summary(batches_planned=3, failed_batches=[[3, "http error 500"]],
                            context_file=runs.CONTEXT_PATH)
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S61_ASSERTIONS[1]])

    def test_more_batches_and_trio_requests_than_the_minimum_pass(self) -> None:
        # [CP2-12-C2] S61.1 and S61.2 are «at least»: a larger context charge only adds batches (PM-P-6).
        document = _summary(batches_planned=4, failed_batches=[], context_file=runs.CONTEXT_PATH)
        requests = [PROBE] + [_chat("system\n" + SENTINEL + "\nbatch %d" % i) for i in range(12)]
        self.assertEqual({a: Outcome.PASS for a in rules.S61_ASSERTIONS},
                         self._outcomes(document=document, requests=requests))

    def test_a_context_key_naming_another_file_fails(self) -> None:
        # [CP2-12-C2] S61.3 is equality with the file in use, not presence of the key.
        document = _summary(batches_planned=3, failed_batches=[], context_file="docs/other.md")
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S61_ASSERTIONS[2]])


class S62Tests(unittest.TestCase):
    KEY = runs.REVIEW_MASKED_KEY.decode()

    def _runs(self, masked_requests, refused_exit=2, refused_requests=(PROBE,), stderr=b"--context: key block"):
        return {"R26": _result("R26", _summary(), masked_requests),
                "R27": _result("R27", None, refused_requests, exit_code=refused_exit, stderr=stderr)}

    def _outcomes(self, runs_):
        return {f.assertion: f.outcome for f in support.scenario_findings("S62", runs_)}

    def test_masked_and_refused_contexts_pass(self) -> None:
        runs_ = self._runs([_chat(SENTINEL + " <redacted: anthropic-key>")] * 3)
        self.assertEqual({a: Outcome.PASS for a in rules.S62_ASSERTIONS}, self._outcomes(runs_))

    def test_a_key_in_clear_fails(self) -> None:
        runs_ = self._runs([_chat(SENTINEL + " " + self.KEY)] * 3)
        self.assertEqual(Outcome.FAIL, self._outcomes(runs_)[rules.S62_ASSERTIONS[0]])

    def test_a_key_block_that_reached_the_trio_fails_even_if_the_exit_is_2(self) -> None:
        runs_ = self._runs([_chat(SENTINEL)], refused_requests=(_chat("block"),))
        self.assertEqual(Outcome.FAIL, self._outcomes(runs_)[rules.S62_ASSERTIONS[2]])

    def test_a_refusal_that_does_not_name_the_option_fails(self) -> None:
        runs_ = self._runs([_chat(SENTINEL)], stderr=b"key block")
        self.assertEqual(Outcome.FAIL, self._outcomes(runs_)[rules.S62_ASSERTIONS[3]])

    def test_a_masked_context_that_lost_its_sentinel_fails(self) -> None:
        # [CP2-5-C3] S62.2: masking the key must not drop the rest of the context.
        runs_ = self._runs([_chat("<redacted: anthropic-key>")] * 3)
        self.assertEqual(Outcome.FAIL, self._outcomes(runs_)[rules.S62_ASSERTIONS[1]])

    def test_a_masked_context_that_reached_no_trio_request_fails(self) -> None:
        # [CP2-7-C7] S62.2 is not vacuous: a one-line token is masked, not refused (C-S2).
        runs_ = self._runs([])
        self.assertEqual(Outcome.FAIL, self._outcomes(runs_)[rules.S62_ASSERTIONS[1]])

    def test_one_trio_request_without_the_masked_context_fails(self) -> None:
        # [CP2-11-C3] S62.2's «every» half: the masked context reaches every batch (C-S1, C-S2);
        # S62.1 still passes, so the case isolates the clause.
        runs_ = self._runs([_chat(SENTINEL + " <redacted: anthropic-key>")] * 2 + [_chat("no context here")])
        outcomes = self._outcomes(runs_)
        self.assertEqual(Outcome.FAIL, outcomes[rules.S62_ASSERTIONS[1]])
        self.assertEqual(Outcome.PASS, outcomes[rules.S62_ASSERTIONS[0]])

    def test_a_single_trio_request_carrying_the_masked_context_passes(self) -> None:
        # [CP2-12-C4] S62.2's minimum is one trio request («al menos un»), not three.
        runs_ = self._runs([_chat(SENTINEL + " <redacted: anthropic-key>")])
        self.assertEqual(Outcome.PASS, self._outcomes(runs_)[rules.S62_ASSERTIONS[1]])


class S63Tests(unittest.TestCase):
    # [CP2-5-C3] derived from the synced copy, never a second literal.
    NAMED = ("--context: over %d bytes" % rules.MAX_CONTEXT_FILE_BYTES).encode()

    def test_an_oversized_context_refused_naming_the_limit_passes(self) -> None:
        result = _result("R28", None, (PROBE,), exit_code=2, stderr=self.NAMED)
        self.assertEqual({a: Outcome.PASS for a in rules.S63_ASSERTIONS},
                         support.scenario_outcomes("S63", result))

    def test_an_oversized_context_that_was_reviewed_fails(self) -> None:
        result = _result("R28", _summary(), (_chat("x"),), exit_code=0)
        self.assertEqual(Outcome.FAIL, support.scenario_outcomes("S63", result)[rules.S63_ASSERTIONS[0]])

    def test_a_size_refusal_that_does_not_name_the_limit_fails(self) -> None:
        # [CP2-5-C3] S63.2.
        result = _result("R28", None, (PROBE,), exit_code=2, stderr=b"--context: too large")
        self.assertEqual(Outcome.FAIL, support.scenario_outcomes("S63", result)[rules.S63_ASSERTIONS[1]])

    def test_a_crash_before_any_model_call_is_not_a_refusal(self) -> None:
        # [CP2-5-C3] The exit half of «rechazo»: exit 1 with no model call is a crash, not a refusal.
        result = _result("R28", None, (PROBE,), exit_code=1, stderr=self.NAMED)
        self.assertEqual(Outcome.FAIL, support.scenario_outcomes("S63", result)[rules.S63_ASSERTIONS[0]])


class ContextDefinitionTests(unittest.TestCase):

    def test_r28_is_one_byte_over_the_products_limit(self) -> None:
        (path, body), = [f for f in runs.DEFINITIONS["R28"].files if f[0] == runs.CONTEXT_PATH]
        self.assertEqual(rules.MAX_CONTEXT_FILE_BYTES + 1, len(body))

    def test_r25_input_fills_three_batches(self) -> None:
        total = sum(len(b) for p, b in runs.DEFINITIONS["R25"].files if p != runs.CONTEXT_PATH)
        need = 3 * int(runs.SCRIPTED_WINDOW_TOKENS * runs.BATCH_WINDOW_FRACTION) * runs.BYTES_PER_TOKEN
        self.assertGreaterEqual(total, need)

    def test_no_scripted_run_carries_a_seat_marker_in_its_files(self) -> None:
        # [CP2-6-C4] Guard of the [CP2-3-C10] authoring rule: a marker in a file that reaches the prompt makes
        # the backend answer 500 (D7), a harness defect that would otherwise read as a product FAIL.
        for run_id, definition in runs.DEFINITIONS.items():
            if definition.scripted is None:
                continue
            # [RD7-P1] The suppression files of R39-R42 reach the prompt through setup commits, not `files`
            # ([CP2-7-C4] R43 is unassigned on purpose, [CP2-6-C10]). [RD8-P1]
            staged = tuple(definition.files) + tuple(
                pair for step in definition.setup if isinstance(step, runs.Commit) for pair in step.files)
            for path, body in staged:
                text = body if isinstance(body, str) else body.decode("utf-8", "replace")
                for seat in runs.SEATS:
                    with self.subTest(run=run_id, path=path, seat=seat):
                        self.assertNotIn(runs.SEAT_MARKER % seat, text)
