# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""S59 and S60 judge a gate model dropped after repeated server failures."""

import dataclasses
import json
import unittest

from smoke import runs
from smoke.outcome import Outcome
from smoke.scenarios import review_gate_drop as drop
from smoke.tests import support

RUN_LOG_WARN = (b"2026-12-09T10:00:00Z WARN run=%s magi_rs::review::gate: a gate model failed on the server "
                b"repeatedly; it is not asked again in this review model=gate-b causes=http_5xx, http_5xx, "
                b"http_5xx\n")


def _gate(*models):
    return tuple(runs.ScriptedRequest("POST", "/v1/systemone", json.dumps({"model": m}).encode())
                 for m in models)


def _result(run_id, document, requests, exit_code=0):
    result = support.scenario_result(run_id, exit_code=exit_code, document=document)
    return dataclasses.replace(result, scripted_requests=requests)


HEALTHY_S59 = {"run_id": "run-1", "response": "## Review\n...\ngate dropped: gate-b (3 server failures: "
               "http_5xx, http_5xx, http_5xx)\n",
               "code_review": {"gate_dropped": [{"model": "gate-b",
                                                 "causes": ["http_5xx", "http_5xx", "http_5xx"]}],
                               "gate_causes": {}}}
S59_SEQUENCE = ("gate-a", "gate-b", "gate-c") * 3 + ("gate-a", "gate-c") * 3


class S59Tests(unittest.TestCase):

    def _outcomes(self, document=HEALTHY_S59, sequence=S59_SEQUENCE, log=RUN_LOG_WARN % b"run-1"):
        return support.scenario_outcomes("S59", _result("R23", document, _gate(*sequence)), log)

    def test_a_healthy_drop_passes_every_assertion(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in drop.S59_ASSERTIONS}, self._outcomes())

    def test_a_fourth_call_to_the_failing_model_fails_the_count_and_the_after(self) -> None:
        outcomes = self._outcomes(sequence=S59_SEQUENCE + ("gate-a", "gate-b", "gate-c"))
        self.assertEqual(Outcome.FAIL, outcomes[drop.S59_ASSERTIONS[0]])
        self.assertEqual(Outcome.FAIL, outcomes[drop.S59_ASSERTIONS[1]])

    def test_a_missing_gate_dropped_entry_fails_the_json_assertion(self) -> None:
        document = dict(HEALTHY_S59, code_review={"gate_dropped": [], "gate_causes": {}})
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[2]])

    def test_a_report_without_the_drop_line_fails_the_text_assertion(self) -> None:
        document = dict(HEALTHY_S59, response="## Review\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[3]])

    def test_one_warn_per_finding_fails_the_log_assertion(self) -> None:
        log = (RUN_LOG_WARN % b"run-1") * 2
        self.assertEqual(Outcome.FAIL, self._outcomes(log=log)[drop.S59_ASSERTIONS[4]])

    def test_a_failed_run_fails_every_assertion(self) -> None:
        outcomes = support.scenario_outcomes("S59", _result("R23", None, (), exit_code=1))
        self.assertEqual({Outcome.FAIL}, set(outcomes.values()))

    def test_a_drop_after_two_failures_fails_the_count(self) -> None:
        # [CP2-8-C2] S59.1 from below: a drop at the second failure is the canonical off-by-one of U1.
        sequence = ("gate-a", "gate-b", "gate-c") * 2 + ("gate-a", "gate-c") * 4
        self.assertEqual(Outcome.FAIL, self._outcomes(sequence=sequence)[drop.S59_ASSERTIONS[0]])
        # [CP2-15-C2] S59.2 fails closed too: without a third gate-b there is no «after the third» to judge.
        self.assertEqual(Outcome.FAIL, self._outcomes(sequence=sequence)[drop.S59_ASSERTIONS[1]])

    def test_a_drop_that_skips_the_next_model_fails_the_after_assertion(self) -> None:
        # [CP2-8-C2] S59.2's second half: after the drop, the next model (gate-c) judges the rest.
        sequence = ("gate-a", "gate-b", "gate-c") * 2 + ("gate-a", "gate-b") + ("gate-a",) * 3
        self.assertEqual(Outcome.FAIL, self._outcomes(sequence=sequence)[drop.S59_ASSERTIONS[1]])

    def test_a_drop_entry_with_the_wrong_model_or_causes_fails_the_json_assertion(self) -> None:
        # [CP2-8-C2] S59.3's halves: the dropped model, three causes, each a non-empty string.
        for entry in ({"model": "gate-a", "causes": ["http_5xx"] * 3},
                      {"model": "gate-b", "causes": ["http_5xx"] * 2},
                      {"model": "gate-b", "causes": ["http_5xx", "", "http_5xx"]}):
            with self.subTest(entry=entry):
                document = dict(HEALTHY_S59, code_review={"gate_dropped": [entry], "gate_causes": {}})
                self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[2]])

    def test_no_warn_for_the_drop_fails_the_log_assertion(self) -> None:
        # [CP2-8-C2] S59.5's «exactly one» from below: a readable log without the WARN entry.
        log = (RUN_LOG_WARN % b"run-1").replace(b" WARN ", b" INFO ")
        self.assertEqual(Outcome.FAIL, self._outcomes(log=log)[drop.S59_ASSERTIONS[4]])

    def test_a_second_drop_entry_beside_the_right_one_fails_the_json_assertion(self) -> None:
        # [RD9-P1] S59.3 is the list [{gate-b, three causes}]: exactly one entry.
        entry = {"model": "gate-b", "causes": ["http_5xx"] * 3}
        document = dict(HEALTHY_S59, code_review={"gate_dropped": [entry, dict(entry, model="gate-c")],
                                                  "gate_causes": {}})
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[2]])

    def test_a_log_line_that_lacks_one_required_field_fails_the_log_assertion(self) -> None:
        # [RD9-P1] S59.5 counts the lines that carry ALL of: the run id, WARN, the gate target, the phrase, the model.
        good = RUN_LOG_WARN % b"run-1"
        for field, line in (("run", good.replace(b"run=run-1", b"run=run-2")),
                            ("target", good.replace(b"magi_rs::review::gate:", b"magi_rs::review::pipeline:")),
                            ("phrase", good.replace(b"it is not asked again in this review", b"something else")),
                            ("model", good.replace(b"model=gate-b", b"model=gate-c"))):
            with self.subTest(field=field):
                self.assertEqual(Outcome.FAIL, self._outcomes(log=line)[drop.S59_ASSERTIONS[4]])

    def test_exactly_three_judgments_after_the_drop_pass_and_two_fail(self) -> None:
        # [CP2-14-C3] [CP2-16-C1] S59.2's boundary «>= 4 gate-c» (the in-flight finding plus the three left):
        # 4 passes, 3 fails.
        for after, outcome in ((3, Outcome.PASS), (2, Outcome.FAIL)):
            sequence = ("gate-a", "gate-b", "gate-c") * 3 + ("gate-a", "gate-c") * after
            with self.subTest(after=after):
                self.assertEqual(outcome, self._outcomes(sequence=sequence)[drop.S59_ASSERTIONS[1]])

    def test_a_cause_that_is_not_a_string_fails_the_json_assertion(self) -> None:
        # [CP2-14-C3] S59.3 «each cause a non-empty string»: a null cause is not one.
        entry = {"model": "gate-b", "causes": ["http_5xx", None, "http_5xx"]}
        document = dict(HEALTHY_S59, code_review={"gate_dropped": [entry], "gate_causes": {}})
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[2]])

    def test_the_drop_text_in_the_middle_of_a_line_fails_the_text_assertion(self) -> None:
        # [CP2-14-C3] S59.4 «the line starts with»: the same text after a prefix is not the report's line.
        document = dict(HEALTHY_S59, response="## Review\nnote: gate dropped: gate-b (3 server failures: "
                                              "http_5xx, http_5xx, http_5xx)\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[3]])

    def test_a_drop_line_for_another_model_or_count_fails_the_text_assertion(self) -> None:
        # [CP2-16-C2] S59.4's prefix names gate-b and 3 server failures: another model or count is not it.
        for wrong in ("gate dropped: gate-c (3 server failures: http_5xx, http_5xx, http_5xx)\n",
                      "gate dropped: gate-b (2 server failures: http_5xx, http_5xx)\n"):
            with self.subTest(wrong=wrong):
                document = dict(HEALTHY_S59, response="## Review\n" + wrong)
                self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[drop.S59_ASSERTIONS[3]])


class S60Tests(unittest.TestCase):

    # [PM-P-5] The product's own count (src/review/gate.rs,
    # with_no_eligible_model_left_after_a_drop_the_rest_pass_as_server_failures): of R24's five findings,
    # the two before the drop pass as ``transport``; the third, during which gate-b is dropped, and the
    # two after it pass as ``server failures`` (REQ-G07 is judged at the end of the walk).
    DOCUMENT = {"run_id": "run-2", "response": "gate dropped: gate-b (3 server failures: x, x, x)\n",
                "code_review": {"gate_dropped": [{"model": "gate-b", "causes": ["x", "x", "x"]}],
                                "gate_causes": {"server failures": 3, "transport": 2}}}

    def test_the_rest_unfiltered_with_server_failures_passes(self) -> None:
        outcomes = support.scenario_outcomes("S60", _result("R24", self.DOCUMENT, _gate("gate-b", "gate-b",
                                                                                       "gate-b")))
        self.assertEqual({a: Outcome.PASS for a in drop.S60_ASSERTIONS}, outcomes)

    def test_a_silent_empty_chain_fails_the_cause_assertion(self) -> None:
        document = dict(self.DOCUMENT, code_review={"gate_dropped": [{"model": "gate-b", "causes": ["x"] * 3}],
                                                    "gate_causes": {"transport": 5}})
        outcomes = support.scenario_outcomes("S60", _result("R24", document, _gate("gate-b") * 3))
        self.assertEqual(Outcome.FAIL, outcomes[drop.S60_ASSERTIONS[1]])

    def test_a_wrong_count_or_a_missing_drop_entry_fails(self) -> None:
        # [CP2-8-C2] S60.1 on both sides of «== 3», and S60.3.
        for calls in (2, 4):
            with self.subTest(calls=calls):
                outcomes = support.scenario_outcomes("S60", _result("R24", self.DOCUMENT,
                                                                    _gate("gate-b") * calls))
                self.assertEqual(Outcome.FAIL, outcomes[drop.S60_ASSERTIONS[0]])
        document = dict(self.DOCUMENT, code_review={"gate_dropped": [],
                                                    "gate_causes": {"server failures": 3, "transport": 2}})
        outcomes = support.scenario_outcomes("S60", _result("R24", document, _gate("gate-b") * 3))
        self.assertEqual(Outcome.FAIL, outcomes[drop.S60_ASSERTIONS[2]])

    def test_a_drop_entry_for_another_model_fails(self) -> None:
        # [RD9-P1] S60.3 names gate-b: an entry for another model is not it.
        document = dict(self.DOCUMENT, code_review={"gate_dropped": [{"model": "gate-a", "causes": ["x"] * 3}],
                                                    "gate_causes": {"server failures": 3, "transport": 2}})
        outcomes = support.scenario_outcomes("S60", _result("R24", document, _gate("gate-b") * 3))
        self.assertEqual(Outcome.FAIL, outcomes[drop.S60_ASSERTIONS[2]])

    def test_a_wrong_server_failures_count_fails_the_cause_assertion(self) -> None:
        # [CP2-14-C3] S60.2 on both sides of «== 3» ([PM-P-5]: the product's count), not only the absent key.
        for count in (2, 4):
            document = dict(self.DOCUMENT, code_review={
                "gate_dropped": [{"model": "gate-b", "causes": ["x"] * 3}],
                "gate_causes": {"server failures": count, "transport": 2}})
            outcomes = support.scenario_outcomes("S60", _result("R24", document, _gate("gate-b") * 3))
            with self.subTest(count=count):
                self.assertEqual(Outcome.FAIL, outcomes[drop.S60_ASSERTIONS[1]])


class DropDefinitionTests(unittest.TestCase):

    def test_r23_scripts_a_lean_a_failing_and_a_keeping_model(self) -> None:
        chain = runs.DEFINITIONS["R23"].scripted.gate_chain
        self.assertEqual([runs.SCRIPTED_GATE_LEAN, runs.SCRIPTED_GATE_FAIL, runs.SCRIPTED_GATE_KEEP],
                         [g.action for g in chain])
        findings = dict(runs.DEFINITIONS["R23"].scripted.mages)["melchior"].findings
        # [CP2-18-C1] Exactly six: S59.2's «>= 4 gate-c» tells a lost in-flight finding (3) from a healthy
        # run (4) only at six findings; seven or more would pass a product that loses it.
        self.assertEqual(len(findings), drop.SERVER_FAILURE_LIMIT + 3)
        self.assertEqual({s: findings for s in runs.SEATS},
                         {s: r.findings for s, r in runs.DEFINITIONS["R23"].scripted.mages})

    def test_r24_scripts_five_findings_reported_by_every_seat(self) -> None:
        # S60.2 expects LAST_ELIGIBLE_FINDING_COUNT - (SERVER_FAILURE_LIMIT - 1) = 3 server-failure findings:
        # two before the drop, the one in flight and two after it, so R24 must script exactly five.
        findings = dict(runs.DEFINITIONS["R24"].scripted.mages)["melchior"].findings
        self.assertEqual(len(findings), drop.SERVER_FAILURE_LIMIT + 2)
        self.assertEqual(len(findings), runs.LAST_ELIGIBLE_FINDING_COUNT)
        self.assertEqual({s: findings for s in runs.SEATS},
                         {s: r.findings for s, r in runs.DEFINITIONS["R24"].scripted.mages})

    def test_r24_scripts_one_failing_model_only(self) -> None:
        self.assertEqual([runs.SCRIPTED_GATE_FAIL],
                         [g.action for g in runs.DEFINITIONS["R24"].scripted.gate_chain])


if __name__ == "__main__":
    unittest.main()
