# Author: Julian Bolivar
# Version: 0.28.1
# Date: 2026-12-15

"""S61-S72 judge the context and suppression files of a code review."""

import dataclasses
import json
import tomllib
import unittest

from smoke import runs
from smoke.errors import HarnessError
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


SENTINEL = runs.RULES_CONTEXT_SENTINEL
PROBE = _req("/api/show", {"model": "m"})


class S61Tests(unittest.TestCase):
    HEALTHY = _summary(batches_planned=3, failed_batches=[], context_file=runs.RULES_CONTEXT_PATH)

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
        document = _summary(batches_planned=2, failed_batches=[], context_file=runs.RULES_CONTEXT_PATH)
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
                            context_file=runs.RULES_CONTEXT_PATH)
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S61_ASSERTIONS[1]])

    def test_more_batches_and_trio_requests_than_the_minimum_pass(self) -> None:
        # [CP2-12-C2] S61.1 and S61.2 are «at least»: a larger context charge only adds batches (PM-P-6).
        document = _summary(batches_planned=4, failed_batches=[], context_file=runs.RULES_CONTEXT_PATH)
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


SUPPRESSED_135 = {"file": "scripted/config.py", "line": 135, "severity": "warning",
                  "titles": ["Config change breaks deployments"], "categories": ["logic-error"],
                  "reason": "ratified-on-round-12", "entry": 1, "suppress_file": "rules/a.toml",
                  "reported_by": ["balthasar", "caspar", "melchior"]}
UNUSED = {"entry": 2, "file": "scripted/nothing.py", "suppress_file": "rules/a.toml"}
KEPT_151 = {"file": "scripted/app.py", "line": 151, "title": "Root logger propagation"}


class S65Tests(unittest.TestCase):
    DOCUMENT = _summary(response="## Suppressed\n- scripted/config.py:135 (ratified-on-round-12)\n",
                        suppressed=[SUPPRESSED_135], suppressions_unused=[UNUSED], findings=[KEPT_151])
    REQUESTS = [_chat("review scripted/config.py\nratified-on-round-12\nstale entry"),  # [CP2-4-C10]
                _req("/v1/systemone", {"state": {"title": "Root logger propagation"}})]

    def _outcomes(self, document=DOCUMENT, requests=REQUESTS):
        return support.scenario_outcomes("S65", _result("R29", document, requests))

    def test_a_suppression_applied_and_reported_passes(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S65_ASSERTIONS}, self._outcomes())

    def test_a_suppressed_finding_still_in_the_main_list_fails(self) -> None:
        document = dict(self.DOCUMENT)
        document["code_review"] = dict(document["code_review"],
                                       findings=[KEPT_151, {"file": "scripted/config.py", "line": 135}])
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[1]])

    def test_a_suppressed_finding_sent_to_the_gate_fails(self) -> None:
        requests = self.REQUESTS + [_req("/v1/systemone", {"state": {"title": "Config change breaks deployments"}})]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S65_ASSERTIONS[2]])

    def test_a_kept_finding_sharing_only_the_file_or_only_the_line_passes(self) -> None:
        # [CP2-12-C4] S65.2 matches the (file, line) pair: each field alone is not the suppressed finding.
        for other in ({"file": "scripted/config.py", "line": 140}, {"file": "scripted/app.py", "line": 135}):
            with self.subTest(other=other):
                document = dict(self.DOCUMENT)
                document["code_review"] = dict(document["code_review"], findings=[KEPT_151, other])
                self.assertEqual(Outcome.PASS, self._outcomes(document=document)[rules.S65_ASSERTIONS[1]])

    def test_a_gate_that_never_ran_fails_the_gate_assertion_instead_of_passing_vacuously(self) -> None:
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=self.REQUESTS[:1])[rules.S65_ASSERTIONS[2]])

    def test_entries_missing_from_the_prompt_fail(self) -> None:
        requests = [_chat("review scripted/config.py")] + self.REQUESTS[1:]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S65_ASSERTIONS[5]])

    def test_a_prompt_with_only_the_applied_entry_fails(self) -> None:
        # [CP2-4-C10] DD5: every entry reaches every batch, the unused one too.
        requests = [_chat("review scripted/config.py\nratified-on-round-12")] + self.REQUESTS[1:]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S65_ASSERTIONS[5]])

    def test_an_unused_entry_not_reported_fails(self) -> None:
        document = dict(self.DOCUMENT)
        document["code_review"] = dict(document["code_review"], suppressions_unused=[])
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[3]])

    def test_a_suppressed_text_with_the_reason_but_no_section_fails(self) -> None:
        # [RD9-P2] S65.5 needs the section and the reason, each on its own.
        document = dict(self.DOCUMENT, response="- scripted/config.py:135 (ratified-on-round-12)\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[4]])

    def test_a_prompt_with_only_the_stale_entry_fails(self) -> None:
        # [RD9-P2] S65.6: the applied entry's reason must reach the prompt as well.
        requests = [_chat("review scripted/config.py\nstale entry")] + self.REQUESTS[1:]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S65_ASSERTIONS[5]])

    def test_a_suppressed_entry_without_its_reason_fails(self) -> None:
        document = dict(self.DOCUMENT)
        document["code_review"] = dict(document["code_review"],
                                       suppressed=[dict(SUPPRESSED_135, reason="other")])
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[0]])

    def test_a_text_report_without_the_suppressed_section_fails(self) -> None:
        document = dict(self.DOCUMENT, response="## Review\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[4]])

    def test_a_suppressed_entry_with_a_wrong_field_fails(self) -> None:
        # [CP2-8-C4] S65.1's other sub-clauses (REQ-C06, PM-C8): file, line, suppress_file, entry present.
        without_entry = {k: v for k, v in SUPPRESSED_135.items() if k != "entry"}
        for wrong in (dict(SUPPRESSED_135, file="scripted/app.py"), dict(SUPPRESSED_135, line=136),
                      dict(SUPPRESSED_135, suppress_file="rules/b.toml"), without_entry):
            with self.subTest(wrong=wrong):
                document = dict(self.DOCUMENT)
                document["code_review"] = dict(document["code_review"], suppressed=[wrong])
                self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[0]])

    def test_an_unused_entry_with_a_wrong_field_fails(self) -> None:
        # [CP2-8-C4] S65.4's file and suppress_file halves (REQ-C07).
        for wrong in (dict(UNUSED, file="scripted/other.py"), dict(UNUSED, suppress_file="rules/b.toml")):
            with self.subTest(wrong=wrong):
                document = dict(self.DOCUMENT)
                document["code_review"] = dict(document["code_review"], suppressions_unused=[wrong])
                self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[3]])

    def test_a_suppressed_section_without_the_reason_fails(self) -> None:
        # [CP2-8-C4] S65.5's REASON_SENTINEL half.
        document = dict(self.DOCUMENT, response="## Suppressed\n- scripted/config.py:135\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document=document)[rules.S65_ASSERTIONS[4]])

    def test_no_trio_request_reviewing_the_file_fails(self) -> None:
        # [CP2-8-C4] S65.6 is not vacuous: at least one trio request reviews scripted/config.py.
        requests = [_chat("review scripted/app.py\nratified-on-round-12\nstale entry")] + self.REQUESTS[1:]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S65_ASSERTIONS[5]])

    def test_one_request_reviewing_the_file_without_the_entries_fails(self) -> None:
        # [CP2-11-C3] S65.6's «every» half (DD5): one of two requests reviewing the file lacks the entries.
        requests = [self.REQUESTS[0], _chat("review scripted/config.py\nsecond batch")] + self.REQUESTS[1:]
        self.assertEqual(Outcome.FAIL, self._outcomes(requests=requests)[rules.S65_ASSERTIONS[5]])


SUPPRESSED_151_B = {"file": "scripted/app.py", "line": 151, "severity": "warning",
                    "titles": ["Root logger propagation"], "categories": ["error-handling"],
                    "reason": "b-only", "entry": 1, "suppress_file": "rules/b.toml",
                    "reported_by": ["balthasar", "caspar", "melchior"]}
KEPT_135 = {"file": "scripted/config.py", "line": 135, "title": "Config change breaks deployments"}


class S64Tests(unittest.TestCase):

    def _runs(self, r29=None, r30=None, r31=None, r32=None, r48=None, r49=None):
        return {
            "R29": r29 or _result("R29", _summary(suppressed=[SUPPRESSED_135], findings=[KEPT_151])),
            "R30": r30 or _result("R30", _summary(suppressed=[SUPPRESSED_151_B], findings=[KEPT_135])),
            "R31": r31 or _result("R31", None, (PROBE,), exit_code=2,
                                  stderr=b"--suppress ../outside.toml: is outside the workspace"),
            "R32": r32 or _result("R32", None, (PROBE,), exit_code=2, stderr=b"context_file: not found"),
            "R48": r48 or _result("R48", None, (PROBE,), exit_code=2,
                                  stderr=b"--context ../outside.md: is outside the workspace"),
            "R49": r49 or _result("R49", _summary(suppressed=[SUPPRESSED_151_B], findings=[KEPT_135],
                                                  rules_files_uncommitted=[runs.RULES_B])),
        }

    def test_an_ignored_suppress_file_missing_from_the_uncommitted_notice_fails(self) -> None:
        # Loop 1 (0.28.1): an ignored rules file is the notice's main case now; it must be named.
        r49 = _result("R49", _summary(suppressed=[SUPPRESSED_151_B], findings=[KEPT_135],
                                      rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r49=r49)[rules.S64_ASSERTIONS[5]])

    def test_an_ignored_suppress_file_that_was_refused_fails(self) -> None:
        # Hotfix 0.28.1: the 0.28.0 behavior, an ignored --suppress refused before any model call.
        r49 = _result("R49", None, (PROBE,), exit_code=2,
                      stderr=b"--suppress rules/b.toml: is excluded by .gitignore")
        self.assertEqual(Outcome.FAIL, self._outcomes(r49=r49)[rules.S64_ASSERTIONS[5]])

    def test_an_ignored_suppress_file_that_suppressed_nothing_fails(self) -> None:
        r49 = _result("R49", _summary(suppressed=[], findings=[KEPT_151, KEPT_135]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r49=r49)[rules.S64_ASSERTIONS[5]])

    def test_an_outside_context_option_that_reached_the_trio_fails(self) -> None:
        # MAGI FIX (S6 B2 loop1): REQ-S01 named an outside --context and CLI over toml for the context.
        r48 = _result("R48", None, (PROBE, _chat("review")), exit_code=2,
                      stderr=b"--context ../outside.md: is outside the workspace")
        self.assertEqual(Outcome.FAIL, self._outcomes(r48=r48)[rules.S64_ASSERTIONS[4]])

    def test_an_outside_context_refused_under_the_toml_key_fails(self) -> None:
        # The toml's valid context_file applied instead of the option: the refusal names the key.
        r48 = _result("R48", None, (PROBE,), exit_code=2,
                      stderr=b"context_file ../outside.md: is outside the workspace")
        self.assertEqual(Outcome.FAIL, self._outcomes(r48=r48)[rules.S64_ASSERTIONS[4]])

    def test_an_outside_context_refused_only_as_missing_fails(self) -> None:
        r48 = _result("R48", None, (PROBE,), exit_code=2, stderr=b"--context ../outside.md: does not exist")
        self.assertEqual(Outcome.FAIL, self._outcomes(r48=r48)[rules.S64_ASSERTIONS[4]])

    def test_an_outside_context_run_that_was_reviewed_fails(self) -> None:
        # The toml's valid file applied and the review ran: the option did not replace it.
        r48 = _result("R48", _summary(suppressed=[], findings=[KEPT_151, KEPT_135]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r48=r48)[rules.S64_ASSERTIONS[4]])

    def _outcomes(self, **runs_):
        return {f.assertion: f.outcome for f in support.scenario_findings("S64", self._runs(**runs_))}

    def test_the_toml_the_option_and_both_refusals_pass(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S64_ASSERTIONS}, self._outcomes())

    def test_a_toml_suppression_that_did_not_apply_fails(self) -> None:
        r29 = _result("R29", _summary(suppressed=[], findings=[KEPT_151, KEPT_135]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r29=r29)[rules.S64_ASSERTIONS[0]])

    def test_the_toml_file_still_applied_beside_the_option_fails(self) -> None:
        r30 = _result("R30", _summary(suppressed=[SUPPRESSED_135], findings=[KEPT_151]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r30=r30)[rules.S64_ASSERTIONS[1]])

    def test_an_option_that_suppressed_nothing_fails(self) -> None:
        # [CP2-4-C9] S64.2 is not vacuous: --suppress dropped altogether keeps both findings.
        r30 = _result("R30", _summary(suppressed=[], findings=[KEPT_151, KEPT_135]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r30=r30)[rules.S64_ASSERTIONS[1]])

    def test_a_missing_context_that_reached_the_trio_fails(self) -> None:
        # [CP2-4-C9] S64.4's «before any model call», as S64.3 has.
        r32 = _result("R32", None, (PROBE, _chat("review")), exit_code=2, stderr=b"context_file: not found")
        self.assertEqual(Outcome.FAIL, self._outcomes(r32=r32)[rules.S64_ASSERTIONS[3]])

    def test_an_outside_path_that_reached_the_trio_fails(self) -> None:
        r31 = _result("R31", None, (PROBE, _chat("review")), exit_code=2,
                      stderr=b"--suppress ../outside.toml: is outside the workspace")
        self.assertEqual(Outcome.FAIL, self._outcomes(r31=r31)[rules.S64_ASSERTIONS[2]])

    def test_an_outside_path_refusal_that_does_not_name_the_option_fails(self) -> None:
        # [CP2-5-C4] S64.3's naming half, the analogue of S64.4's below.
        r31 = _result("R31", None, (PROBE,), exit_code=2, stderr=b"is outside the workspace")
        self.assertEqual(Outcome.FAIL, self._outcomes(r31=r31)[rules.S64_ASSERTIONS[2]])

    def test_an_outside_path_refused_only_as_missing_fails(self) -> None:
        # [CP2-9-C1] S64.3's cause half: with the containment check gone, the absent ../outside.toml
        # is refused as missing, and that is not the refusal C-S9 asks for.
        r31 = _result("R31", None, (PROBE,), exit_code=2, stderr=b"--suppress ../outside.toml: does not exist")
        self.assertEqual(Outcome.FAIL, self._outcomes(r31=r31)[rules.S64_ASSERTIONS[2]])

    def test_a_missing_context_refusal_that_does_not_name_the_key_fails(self) -> None:
        r32 = _result("R32", None, (PROBE,), exit_code=2, stderr=b"not found")
        self.assertEqual(Outcome.FAIL, self._outcomes(r32=r32)[rules.S64_ASSERTIONS[3]])

    def test_a_toml_suppression_attributed_to_another_file_fails(self) -> None:
        # [CP2-8-C4] S64.1's suppress_file half (PM-C8).
        r29 = _result("R29", _summary(suppressed=[dict(SUPPRESSED_135, suppress_file="rules/b.toml")],
                                      findings=[KEPT_151]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r29=r29)[rules.S64_ASSERTIONS[0]])

    def test_an_option_run_that_lost_or_kept_the_wrong_finding_fails(self) -> None:
        # [CP2-8-C4] S64.2's «F135 in findings» (a finding is never deleted) and «F151 not in findings» halves.
        for findings in ([], [KEPT_135, KEPT_151]):
            with self.subTest(findings=findings):
                r30 = _result("R30", _summary(suppressed=[SUPPRESSED_151_B], findings=findings))
                self.assertEqual(Outcome.FAIL, self._outcomes(r30=r30)[rules.S64_ASSERTIONS[1]])

    def test_an_option_run_with_a_foreign_suppression_beside_f151_fails(self) -> None:
        # [RD9-P2] S64.2 «all of them RULES_B»: one suppression of the toml's file beside F151 is still a FAIL.
        r30 = _result("R30", _summary(suppressed=[SUPPRESSED_151_B, dict(SUPPRESSED_135, line=136)],
                                      findings=[KEPT_135]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r30=r30)[rules.S64_ASSERTIONS[1]])

    def test_an_option_run_whose_suppression_is_not_f151_fails(self) -> None:
        # [RD9-P2] S64.2 «one of them is F151».
        r30 = _result("R30", _summary(suppressed=[dict(SUPPRESSED_151_B, line=152)], findings=[KEPT_135]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r30=r30)[rules.S64_ASSERTIONS[1]])


class S68Tests(unittest.TestCase):
    # MAGI FIX (S6 A loop3): what the product writes for each refusal (the stderr of R36-R38 in the
    # last certified run), so each assertion is held to its own cause and not only to the file name.
    STDERR = {
        "R36": b"error: --suppress rules/bad.toml: entry 1: unknown key `colour` review.error=rules_file",
        "R37": b"error: --suppress rules/bad.toml: entry 1: key `reason` is missing or empty review.error=rules_file",
        "R38": b"error: --suppress rules/bad.toml: entry 1: too broad: declare `line`, `lines`, `category` or "
               b"`title` review.error=rules_file",
    }
    RUN_IDS = ("R36", "R37", "R38")

    def _runs(self, **overrides):
        base = {run_id: _result(run_id, None, (PROBE,), exit_code=2, stderr=self.STDERR[run_id])
                for run_id in self.RUN_IDS}
        base.update(overrides)
        return base

    def _outcomes(self, **overrides):
        return {f.assertion: f.outcome for f in support.scenario_findings("S68", self._runs(**overrides))}

    def test_three_load_errors_before_any_model_call_pass(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S68_ASSERTIONS}, self._outcomes())

    def test_a_refusal_that_does_not_name_the_file_fails(self) -> None:
        r36 = _result("R36", None, (PROBE,), exit_code=2, stderr=b"invalid suppression entry")
        self.assertEqual(Outcome.FAIL, self._outcomes(R36=r36)[rules.S68_ASSERTIONS[0]])

    def test_an_empty_reason_that_was_reviewed_fails(self) -> None:
        r37 = _result("R37", _summary(), (PROBE, _chat("review")), exit_code=0)
        self.assertEqual(Outcome.FAIL, self._outcomes(R37=r37)[rules.S68_ASSERTIONS[1]])

    def test_a_too_broad_entry_that_reached_a_model_fails(self) -> None:
        r38 = _result("R38", None, (PROBE, _chat("review")), exit_code=2, stderr=self.STDERR["R38"])
        self.assertEqual(Outcome.FAIL, self._outcomes(R38=r38)[rules.S68_ASSERTIONS[2]])

    def test_every_load_error_assertion_breaks_on_each_half(self) -> None:
        # [CP2-8-C4] Each S68.n judges its own run on both halves: the refusal and the named file.
        for i, run_id in enumerate(self.RUN_IDS):
            unnamed = _result(run_id, None, (PROBE,), exit_code=2, stderr=b"invalid suppression entry")
            reviewed = _result(run_id, _summary(), (PROBE, _chat("review")), exit_code=0,
                               stderr=self.STDERR[run_id])
            for case, wrong in (("unnamed", unnamed), ("reviewed", reviewed)):
                with self.subTest(run=run_id, case=case):
                    self.assertEqual(Outcome.FAIL, self._outcomes(**{run_id: wrong})[rules.S68_ASSERTIONS[i]])

    def test_r36_stages_the_unknown_key_its_cause_names(self) -> None:
        (_, body), = [f for f in runs.DEFINITIONS["R36"].files if f[0] == runs.RULES_BAD]
        self.assertIn(("\n%s = " % rules.S68_UNKNOWN_KEY).encode("ascii"), body)

    def test_a_refusal_of_the_file_for_another_cause_fails(self) -> None:
        # MAGI FIX (S6 A loop3, melchior): the three assertions shared the file name as their only needle,
        # so R38 refused for an unknown key passed "refused as too broad". Each run is given another run's
        # refusal: same file, same exit, no model call, the wrong cause.
        for i, run_id in enumerate(self.RUN_IDS):
            other = self.RUN_IDS[(i + 1) % len(self.RUN_IDS)]
            wrong = _result(run_id, None, (PROBE,), exit_code=2, stderr=self.STDERR[other])
            with self.subTest(run=run_id, cause_of=other):
                self.assertEqual(Outcome.FAIL, self._outcomes(**{run_id: wrong})[rules.S68_ASSERTIONS[i]])


class JudgeDispatchTests(unittest.TestCase):

    def test_an_assertion_tuple_without_checks_is_a_harness_error_not_judged_as_s68(self) -> None:
        # MAGI FIX (S6 A loop2): an unknown tuple fell through to S68's refusal checks.
        unknown = ("an assertion no scenario of this module declares",)
        with self.assertRaises(HarnessError):
            rules._judge(unknown, {})

    def test_a_review_read_for_a_tuple_without_checks_is_a_harness_error_not_judged_as_s64(self) -> None:
        # MAGI FIX (S6 A loop3, melchior): _reviewed fell through to S64's option check for any tuple and
        # any run but R29, so an unknown pairing was judged as S64.2 instead of stopping the harness.
        unknown = ("an assertion no scenario of this module declares",)
        reviewed = _result("R30", _summary(), [_chat("review")])
        for texts, run_id in ((unknown, "R30"), (unknown, "R29"), (rules.S64_ASSERTIONS, "R31")):
            with self.subTest(run=run_id, known=texts is rules.S64_ASSERTIONS):
                with self.assertRaises(HarnessError):
                    rules._reviewed(texts, (0,), run_id, reviewed)


class S66Tests(unittest.TestCase):
    RESTS = [{"mage": "melchior", "verdict": "reject", "entries": [0]}]
    DOCUMENT = _summary(response="## Review\n" + rules.REPORTED_DESPITE % ("melchior", 1) + "\n",
                        # [CP2-4-C11] R34: only Melchior reports F135, so its entry says so.
                        suppressed=[dict(SUPPRESSED_135, reported_by=["melchior"])],
                        suppressed_reported_by={"melchior": 1},
                        verdict_may_rest_on_suppressed=RESTS)

    def _outcomes(self, document=DOCUMENT):
        return support.scenario_outcomes("S66", _result("R34", document, [_chat("review")]))

    def _with(self, **section):
        document = dict(self.DOCUMENT)
        document["code_review"] = dict(document["code_review"], **section)
        return document

    def test_the_mage_that_reported_a_suppressed_finding_is_named_everywhere(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S66_ASSERTIONS}, self._outcomes())

    def test_no_count_for_the_reporting_mage_fails(self) -> None:
        outcomes = self._outcomes(self._with(suppressed_reported_by={}))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S66_ASSERTIONS[0]])

    def test_no_verdict_warning_fails(self) -> None:
        outcomes = self._outcomes(self._with(verdict_may_rest_on_suppressed=[]))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S66_ASSERTIONS[1]])

    def test_a_count_against_a_mage_that_reported_nothing_fails(self) -> None:
        # [CP2-5-C5] S66.1's "other keys absent or 0".
        outcomes = self._outcomes(self._with(suppressed_reported_by={"melchior": 1, "caspar": 2}))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S66_ASSERTIONS[0]])

    def test_a_verdict_warning_with_the_wrong_content_fails(self) -> None:
        # [CP2-5-C5] S66.2's content: the mage, its verdict and a non-empty entries list.
        for wrong in ({"mage": "caspar", "verdict": "reject", "entries": [0]},
                      {"mage": "melchior", "verdict": "approve", "entries": [0]},
                      {"mage": "melchior", "verdict": "reject", "entries": []}):
            with self.subTest(wrong=wrong):
                outcomes = self._outcomes(self._with(verdict_may_rest_on_suppressed=[wrong]))
                self.assertEqual(Outcome.FAIL, outcomes[rules.S66_ASSERTIONS[1]])

    def test_a_spurious_verdict_warning_beside_the_right_one_fails(self) -> None:
        # [CP2-13-C3] S66.2 "exactly one element": the right warning plus one for a mage that reported nothing.
        spurious = {"mage": "caspar", "verdict": "reject", "entries": [0]}
        outcomes = self._outcomes(self._with(verdict_may_rest_on_suppressed=self.RESTS + [spurious]))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S66_ASSERTIONS[1]])

    def test_a_text_without_the_line_fails(self) -> None:
        document = dict(self.DOCUMENT, response="## Review\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S66_ASSERTIONS[2]])

    def test_a_text_line_with_the_wrong_count_fails(self) -> None:
        # [CP2-14-C4] S66.3's count: the text must say 1, as the JSON does, not merely name the mage.
        document = dict(self.DOCUMENT, response="## Review\n" + rules.REPORTED_DESPITE % ("melchior", 2) + "\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S66_ASSERTIONS[2]])

    def test_a_text_line_naming_another_mage_fails(self) -> None:
        # [CP2-16-C3] S66.3's mage half: the line must name melchior, the mage the JSON names.
        document = dict(self.DOCUMENT, response="## Review\n" + rules.REPORTED_DESPITE % ("caspar", 1) + "\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S66_ASSERTIONS[2]])

    def test_a_wrong_count_for_the_reporting_mage_fails(self) -> None:
        # [CP2-8-C5] S66.1's value: one suppressed finding reported once is 1, not one per batch.
        outcomes = self._outcomes(self._with(suppressed_reported_by={"melchior": 2}))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S66_ASSERTIONS[0]])

    def test_a_zero_count_for_a_mage_that_reported_nothing_passes(self) -> None:
        # [CP2-12-C3] S66.1's "other keys absent or 0": the 0 corner passes like the absent one.
        outcomes = self._outcomes(self._with(suppressed_reported_by={"melchior": 1, "caspar": 0}))
        self.assertEqual(Outcome.PASS, outcomes[rules.S66_ASSERTIONS[0]])


class S67Tests(unittest.TestCase):

    def test_the_observation_never_judges_the_models_choice(self) -> None:
        for reported in ({}, {"caspar": 2}):
            document = _summary(suppressed_reported_by=reported, verdict_may_rest_on_suppressed=[])
            findings = support.scenario_findings("S67", _result("R35", document))
            with self.subTest(reported=reported):
                self.assertEqual([Outcome.PASS, Outcome.PASS], [f.outcome for f in findings])
                self.assertTrue(findings[1].detail, "an observation must carry its detail")

    def test_a_failed_real_run_cannot_test(self) -> None:
        findings = support.scenario_findings("S67", _result("R35", None, exit_code=1, stderr=b"backend down"))
        self.assertEqual({Outcome.CANNOT_TEST}, {f.outcome for f in findings})

    def test_a_report_without_the_key_fails_instead_of_reading_it_as_empty(self) -> None:
        # [CP2-3-C13] S67.1 checks the key is present and a dict; a defaulted read would pass vacuously.
        document = _summary(suppressed_reported_by={}, verdict_may_rest_on_suppressed=[])
        del document["code_review"]["suppressed_reported_by"]
        findings = support.scenario_findings("S67", _result("R35", document))
        self.assertEqual(Outcome.FAIL, findings[0].outcome)

    def test_a_report_whose_key_is_not_an_object_fails(self) -> None:
        # [CP2-8-C5] S67.1's "is an object (dict)" half (2.G: a map mage -> integer).
        for value in ([], None, 0):
            with self.subTest(value=value):
                document = _summary(suppressed_reported_by=value, verdict_may_rest_on_suppressed=[])
                findings = support.scenario_findings("S67", _result("R35", document))
                self.assertEqual(Outcome.FAIL, findings[0].outcome)


class ReportedDespiteDefinitionTests(unittest.TestCase):

    def test_r34_has_melchior_reject_the_covered_finding_and_the_others_approve_without_findings(self) -> None:
        script = runs.DEFINITIONS["R34"].scripted
        by_seat = dict(script.mages)
        self.assertEqual(runs.MageReply("reject", (rules.F135,)), by_seat["melchior"])
        for seat in ("balthasar", "caspar"):
            self.assertEqual(runs.MageReply("approve"), by_seat[seat])
        self.assertEqual((("suppress_file", runs.RULES_A),), script.toml_keys)

    def test_r35_reviews_the_scripted_directory_with_the_real_trio(self) -> None:
        definition = runs.DEFINITIONS["R35"]
        self.assertTrue(definition.needs_trio)
        self.assertIsNone(definition.scripted)
        self.assertEqual(900, definition.timeout_s)
        self.assertIn(runs.RULES_A, [path for path, _ in definition.files])
        self.assertEqual(runs.SCRIPTED_DIR, definition.argv[-1])


class ContextDefinitionTests(unittest.TestCase):

    def test_r28_is_one_byte_over_the_products_limit(self) -> None:
        (path, body), = [f for f in runs.DEFINITIONS["R28"].files if f[0] == runs.RULES_CONTEXT_PATH]
        self.assertEqual(rules.MAX_CONTEXT_FILE_BYTES + 1, len(body))

    def test_r25_input_fills_three_batches(self) -> None:
        total = sum(len(b) for p, b in runs.DEFINITIONS["R25"].files if p != runs.RULES_CONTEXT_PATH)
        need = 3 * int(runs.SCRIPTED_WINDOW_TOKENS * runs.BATCH_WINDOW_FRACTION) * runs.BYTES_PER_TOKEN
        self.assertGreaterEqual(total, need)

    def test_r48_pairs_a_valid_toml_context_with_an_outside_context_option(self) -> None:
        # MAGI FIX (S6 B2 loop1): only the option can make R48 refused, so its refusal shows CLI > toml.
        definition = runs.DEFINITIONS["R48"]
        argv = list(definition.argv)
        self.assertEqual("../outside.md", argv[argv.index("--context") + 1])
        self.assertIn(("context_file", runs.RULES_CONTEXT_PATH), definition.scripted.toml_keys)
        self.assertIn(runs.RULES_CONTEXT_PATH, [path for path, _ in definition.files])

    def test_every_suppression_file_the_runs_write_is_valid_toml(self) -> None:
        # MAGI FIX (S6 A loop2): every run, its files and its setup commits, as the seat-marker
        # guard below reads them; R34 and R39-R42 stage rules/a.toml and were not read.
        for run_id, definition in runs.DEFINITIONS.items():
            staged = tuple(definition.files) + tuple(
                pair for step in definition.setup if isinstance(step, runs.Commit) for pair in step.files)
            for path, body in staged:
                if path.endswith(".toml"):
                    with self.subTest(run=run_id, path=path):
                        tomllib.loads(body.decode("utf-8"))

    def test_rules_a_holds_exactly_two_entries(self) -> None:
        (path, body), = [f for f in runs.DEFINITIONS["R29"].files if f[0] == runs.RULES_A]
        self.assertEqual(2, len(tomllib.loads(body.decode("utf-8"))["suppress"]))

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


WARNED = "## Review\nrules files changed by the reviewed change: rules/a.toml\n"
UNCOMMITTED = "## Review\nrules files with uncommitted changes: rules/a.toml\n"
# [CP2-12-C1] A warning line of the right key that names another path: it neither warns about rules/a.toml
# (presence FAILs) nor names it (absence PASSes).
OTHER_WARNED = "## Review\nrules files changed by the reviewed change: rules/other.toml\n"
OTHER_UNCOMMITTED = "## Review\nrules files with uncommitted changes: rules/other.toml\n"
SUPPRESSED_151_V2 = dict(SUPPRESSED_151_B, reason="b-only-v2", suppress_file="rules/a.toml")
# [CP2-9-C2] What a real R39-R42 report says about rules/a.toml outside any warning line (C6: C19 line and
# the Suppressed section): neither a presence nor an absence judgment may read it as a warning.
MENTIONS = ("## Review\nsuppression file: rules/a.toml\n\n## Suppressed\n"
            "- [warning] scripted/config.py:135 Config change breaks deployments [logic-error]; "
            "suppressed by entry 1 of rules/a.toml: ratified-on-round-12 (reported by balthasar, caspar, melchior)\n")


class S69Tests(unittest.TestCase):

    def _runs(self, r39=None, r40=None):
        return {"R39": r39 or _result("R39", _summary(response=WARNED, rules_files_in_change=["rules/a.toml"])),
                "R40": r40 or _result("R40", _summary(rules_files_in_change=[], rules_files_uncommitted=[]))}

    def _outcomes(self, **runs_):
        return {f.assertion: f.outcome for f in support.scenario_findings("S69", self._runs(**runs_))}

    def test_a_changed_file_named_and_an_untouched_one_silent_pass(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S69_ASSERTIONS}, self._outcomes())

    def test_a_changed_file_missing_from_the_text_fails(self) -> None:
        r39 = _result("R39", _summary(rules_files_in_change=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r39=r39)[rules.S69_ASSERTIONS[0]])

    def test_an_untouched_file_named_fails(self) -> None:
        r40 = _result("R40", _summary(response=WARNED, rules_files_in_change=["rules/a.toml"],
                                      rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r40=r40)[rules.S69_ASSERTIONS[1]])

    def test_an_untouched_file_warned_only_in_the_text_fails(self) -> None:
        # [CP2-2-C12] Absence is judged on the key and on the text.
        r40 = _result("R40", _summary(response=WARNED, rules_files_in_change=[], rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r40=r40)[rules.S69_ASSERTIONS[1]])

    def test_a_changed_file_warned_only_in_the_text_fails(self) -> None:
        # [CP2-7-C6] Presence is judged on the key AND on the text: the key half.
        r39 = _result("R39", _summary(response=WARNED, rules_files_in_change=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r39=r39)[rules.S69_ASSERTIONS[0]])

    def test_an_untouched_file_named_only_in_the_key_fails(self) -> None:
        # [RD9-P3] Absence is judged on the key and on the text: the key half.
        r40 = _result("R40", _summary(response="## Review\n", rules_files_in_change=["rules/a.toml"],
                                      rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r40=r40)[rules.S69_ASSERTIONS[1]])

    def test_an_untouched_file_mentioned_outside_a_warning_line_passes(self) -> None:
        # [CP2-9-C2] Absence reads warning lines only: the real R40 names the file in other lines.
        r40 = _result("R40", _summary(response=MENTIONS, rules_files_in_change=[], rules_files_uncommitted=[]))
        self.assertEqual(Outcome.PASS, self._outcomes(r40=r40)[rules.S69_ASSERTIONS[1]])

    def test_a_changed_file_mentioned_only_outside_a_warning_line_fails(self) -> None:
        # [CP2-9-C2] Presence reads warning lines only: the C19 line alone is not the REQ-C14 warning.
        r39 = _result("R39", _summary(response=MENTIONS, rules_files_in_change=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r39=r39)[rules.S69_ASSERTIONS[0]])

    def test_a_changed_file_warning_that_names_another_path_fails(self) -> None:
        # [CP2-12-C1] Presence needs THIS path in a warning line of the key, not just a warning line.
        r39 = _result("R39", _summary(response=OTHER_WARNED, rules_files_in_change=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r39=r39)[rules.S69_ASSERTIONS[0]])

    def test_an_untouched_file_beside_a_warning_for_another_path_passes(self) -> None:
        # [CP2-12-C1] Absence: a warning line of the key that names another path does not name this one.
        r40 = _result("R40", _summary(response=OTHER_WARNED, rules_files_in_change=[], rules_files_uncommitted=[]))
        self.assertEqual(Outcome.PASS, self._outcomes(r40=r40)[rules.S69_ASSERTIONS[1]])


class S70Tests(unittest.TestCase):

    def _runs(self, r41=None, r42=None, r40=None):
        return {
            "R41": r41 or _result("R41", _summary(response=UNCOMMITTED, suppressed=[SUPPRESSED_151_V2],
                                                  rules_files_uncommitted=["rules/a.toml"],
                                                  rules_files_in_change=[])),  # [RD3-P1]
            "R42": r42 or _result("R42", _summary(response=UNCOMMITTED, suppressed=[SUPPRESSED_135],
                                                  rules_files_uncommitted=["rules/a.toml"])),
            "R40": r40 or _result("R40", _summary(rules_files_in_change=[], rules_files_uncommitted=[])),
        }

    def _outcomes(self, **runs_):
        return {f.assertion: f.outcome for f in support.scenario_findings("S70", self._runs(**runs_))}

    def test_the_working_tree_applies_and_every_warning_is_right(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S70_ASSERTIONS}, self._outcomes())

    def test_the_committed_version_applied_fails(self) -> None:
        r41 = _result("R41", _summary(response=UNCOMMITTED, suppressed=[SUPPRESSED_135],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[0]])

    def test_a_modified_file_not_warned_fails(self) -> None:
        r41 = _result("R41", _summary(suppressed=[SUPPRESSED_151_V2], rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[1]])

    def test_an_untracked_file_not_warned_fails(self) -> None:
        r42 = _result("R42", _summary(rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_a_clean_file_warned_fails(self) -> None:
        r40 = _result("R40", _summary(response=UNCOMMITTED, rules_files_in_change=[],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r40=r40)[rules.S70_ASSERTIONS[3]])

    def test_both_versions_applied_or_another_reason_fails(self) -> None:
        # [CP2-2-C12] S70.1: the working tree REPLACES the committed file (no union), with its own reason.
        for suppressed in ([SUPPRESSED_151_V2, SUPPRESSED_135], [dict(SUPPRESSED_151_V2, reason="b-only")]):
            with self.subTest(suppressed=suppressed):
                r41 = _result("R41", _summary(response=UNCOMMITTED, suppressed=suppressed,
                                              rules_files_uncommitted=["rules/a.toml"]))
                self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[0]])

    def test_a_working_tree_edit_named_as_part_of_the_change_fails(self) -> None:
        # [CP2-2-C12] S70.2: modified in the working tree is not "changed by the reviewed commit".
        r41 = _result("R41", _summary(response=UNCOMMITTED, suppressed=[SUPPRESSED_151_V2],
                                      rules_files_uncommitted=["rules/a.toml"],
                                      rules_files_in_change=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[1]])

    def test_an_untracked_file_named_but_not_applied_fails(self) -> None:
        # [CP2-2-C12] S70.3: the untracked file is warned about AND applied.
        r42 = _result("R42", _summary(response=UNCOMMITTED, suppressed=[],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_an_untracked_file_whose_suppression_names_another_file_fails(self) -> None:
        # [CP2-16-C4] S70.3's applied half names rules/a.toml: F135 attributed to another file is not it.
        r42 = _result("R42", _summary(response=UNCOMMITTED,
                                      suppressed=[dict(SUPPRESSED_135, suppress_file="rules/b.toml")],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_a_clean_file_warned_only_in_the_text_fails(self) -> None:
        # [CP2-2-C12] Absence is judged on the key and on the text.
        r40 = _result("R40", _summary(response=UNCOMMITTED, rules_files_in_change=[], rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r40=r40)[rules.S70_ASSERTIONS[3]])

    def test_an_uncommitted_warning_only_in_the_key_fails(self) -> None:
        # [CP2-4-C12] Presence (S70.2, S70.3) is judged on the key AND on the path in the text, as S69.1.
        r41 = _result("R41", _summary(response="## Review\n", suppressed=[SUPPRESSED_151_V2],
                                      rules_files_uncommitted=["rules/a.toml"], rules_files_in_change=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[1]])
        r42 = _result("R42", _summary(response="## Review\n", suppressed=[SUPPRESSED_135],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_an_uncommitted_warning_only_in_the_text_fails(self) -> None:
        # [CP2-7-C6] The key half of S70.2 and S70.3 (mirror of the text half pinned by [CP2-4-C12]).
        r41 = _result("R41", _summary(response=UNCOMMITTED, suppressed=[SUPPRESSED_151_V2],
                                      rules_files_uncommitted=[], rules_files_in_change=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[1]])
        r42 = _result("R42", _summary(response=UNCOMMITTED, suppressed=[SUPPRESSED_135],
                                      rules_files_uncommitted=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_a_clean_file_warned_only_in_the_key_fails(self) -> None:
        # [RD9-P3] Absence is judged on the key and on the text: the key half.
        r40 = _result("R40", _summary(response="## Review\n", rules_files_in_change=[],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r40=r40)[rules.S70_ASSERTIONS[3]])

    def test_a_clean_file_mentioned_outside_a_warning_line_passes(self) -> None:
        # [CP2-9-C2] S70.4 reads warning lines only.
        r40 = _result("R40", _summary(response=MENTIONS, rules_files_in_change=[], rules_files_uncommitted=[]))
        self.assertEqual(Outcome.PASS, self._outcomes(r40=r40)[rules.S70_ASSERTIONS[3]])

    def test_an_uncommitted_file_mentioned_only_outside_a_warning_line_fails(self) -> None:
        # [CP2-9-C2] S70.2 and S70.3: the C19 line and the Suppressed section are not the REQ-C17 warning.
        r41 = _result("R41", _summary(response=MENTIONS, suppressed=[SUPPRESSED_151_V2],
                                      rules_files_uncommitted=["rules/a.toml"], rules_files_in_change=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[1]])
        r42 = _result("R42", _summary(response=MENTIONS, suppressed=[SUPPRESSED_135],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_an_uncommitted_warning_that_names_another_path_fails(self) -> None:
        # [CP2-12-C1] S70.2 and S70.3: the warning line must name THIS path.
        r41 = _result("R41", _summary(response=OTHER_UNCOMMITTED, suppressed=[SUPPRESSED_151_V2],
                                      rules_files_uncommitted=["rules/a.toml"], rules_files_in_change=[]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r41=r41)[rules.S70_ASSERTIONS[1]])
        r42 = _result("R42", _summary(response=OTHER_UNCOMMITTED, suppressed=[SUPPRESSED_135],
                                      rules_files_uncommitted=["rules/a.toml"]))
        self.assertEqual(Outcome.FAIL, self._outcomes(r42=r42)[rules.S70_ASSERTIONS[2]])

    def test_a_clean_file_beside_an_uncommitted_warning_for_another_path_passes(self) -> None:
        # [CP2-12-C1] S70.4: a warning line of the key that names another path does not name this one.
        r40 = _result("R40", _summary(response=OTHER_UNCOMMITTED, rules_files_in_change=[],
                                      rules_files_uncommitted=[]))
        self.assertEqual(Outcome.PASS, self._outcomes(r40=r40)[rules.S70_ASSERTIONS[3]])


class S72Tests(unittest.TestCase):
    DOCUMENT = _summary(response="## Review\n\n## Findings\n- config.py:135\n- app.py:151\n",
                        findings=[KEPT_135, KEPT_151], suppressed=[], suppressions_unused=[],
                        suppressed_reported_by={}, verdict_may_rest_on_suppressed=[], rules_files_in_change=[],
                        rules_files_uncommitted=[], gate_dropped=[], context_file=None, suppress_file=None)

    def _outcomes(self, document=DOCUMENT):
        return support.scenario_outcomes("S72", _result("R47", document, [_chat("review")]))

    def _with(self, **section):
        document = dict(self.DOCUMENT)
        document["code_review"] = dict(document["code_review"], **section)
        return document

    def test_a_review_without_options_keeps_the_v0_27_2_report(self) -> None:
        self.assertEqual({a: Outcome.PASS for a in rules.S72_ASSERTIONS}, self._outcomes())

    def test_a_suppressed_finding_without_options_fails(self) -> None:
        outcomes = self._outcomes(self._with(suppressed=[SUPPRESSED_135]))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S72_ASSERTIONS[0]])

    def test_a_missing_new_key_fails(self) -> None:
        document = self._with()
        del document["code_review"]["gate_dropped"]
        self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S72_ASSERTIONS[0]])

    def test_a_rules_path_reported_without_options_fails(self) -> None:
        # [CP2-4-C14] S72.1 "with value null": present but non-null is a FAIL too, not only absent.
        for key in ("context_file", "suppress_file"):
            with self.subTest(key=key):
                outcomes = self._outcomes(self._with(**{key: "docs/rules.md"}))
                self.assertEqual(Outcome.FAIL, outcomes[rules.S72_ASSERTIONS[0]])

    def test_a_suppressed_section_in_the_text_fails(self) -> None:
        document = dict(self.DOCUMENT, response=self.DOCUMENT["response"] + "\n## Suppressed\n")
        self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S72_ASSERTIONS[1]])

    def test_a_finding_lost_from_the_main_list_fails(self) -> None:
        outcomes = self._outcomes(self._with(findings=[KEPT_151]))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S72_ASSERTIONS[1]])

    def test_a_finding_swapped_for_another_fails_even_with_two_findings(self) -> None:
        # [CP2-1-C24] Membership, not count: F135 lost and another finding gained is still a FAIL.
        swapped = dict(KEPT_135, line=KEPT_135["line"] + 1)
        outcomes = self._outcomes(self._with(findings=[swapped, KEPT_151]))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S72_ASSERTIONS[1]])

    def test_an_extra_finding_beside_both_expected_ones_fails(self) -> None:
        # [CP2-2-C14] "Exactly": both expected locations present plus a third is still a FAIL.
        extra = {"file": "scripted/other.py", "line": 7, "title": "Unexpected"}
        outcomes = self._outcomes(self._with(findings=[KEPT_135, KEPT_151, extra]))
        self.assertEqual(Outcome.FAIL, outcomes[rules.S72_ASSERTIONS[1]])

    def test_each_new_key_is_judged_present_and_empty_on_its_own(self) -> None:
        # [CP2-8-C7] S72.1 clause by clause: every list or map key, absent or non-empty, is a FAIL alone.
        non_empty = {"suppressed": [SUPPRESSED_135], "suppressions_unused": [UNUSED],
                     "suppressed_reported_by": {"melchior": 1},
                     "verdict_may_rest_on_suppressed": [{"mage": "melchior", "verdict": "reject", "entries": [0]}],
                     "rules_files_in_change": ["rules/a.toml"], "rules_files_uncommitted": ["rules/a.toml"],
                     "gate_dropped": [{"model": "gate-b", "causes": ["http_5xx"] * 3}]}
        for key, value in non_empty.items():
            with self.subTest(key=key, case="non-empty"):
                outcomes = self._outcomes(self._with(**{key: value}))
                self.assertEqual(Outcome.FAIL, outcomes[rules.S72_ASSERTIONS[0]])
            with self.subTest(key=key, case="absent"):
                document = self._with()
                del document["code_review"][key]
                self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S72_ASSERTIONS[0]])

    def test_an_absent_rules_path_key_fails_rather_than_reading_as_null(self) -> None:
        # [CP2-1-C23] 2.G fixes `null`, present: an absent key is a wire change.
        for key in ("context_file", "suppress_file"):
            with self.subTest(key=key):
                document = self._with()
                del document["code_review"][key]
                self.assertEqual(Outcome.FAIL, self._outcomes(document)[rules.S72_ASSERTIONS[0]])

class RulesDefinitionTests(unittest.TestCase):

    @staticmethod
    def _commits(run_id):
        return [step for step in runs.DEFINITIONS[run_id].setup if isinstance(step, runs.Commit)]

    @staticmethod
    def _paths(commit):
        return {path for path, _ in commit.files}

    def test_r39_commits_the_rules_file_with_the_reviewed_change_and_r40_before_it(self) -> None:
        self.assertIn(runs.RULES_A, self._paths(self._commits("R39")[-1]))
        self.assertNotIn(runs.RULES_A, self._paths(self._commits("R39")[0]))
        self.assertNotIn(runs.RULES_A, self._paths(self._commits("R40")[-1]))
        self.assertIn(runs.RULES_A, self._paths(self._commits("R40")[0]))

    def test_r41_writes_a_rules_file_unlike_the_committed_one(self) -> None:
        committed = dict(self._commits("R41")[0].files)[runs.RULES_A]
        written = dict(runs.DEFINITIONS["R41"].files)[runs.RULES_A]
        self.assertNotEqual(committed, written)

    def test_r42_never_commits_the_rules_file_it_writes(self) -> None:
        self.assertTrue(all(runs.RULES_A not in self._paths(c) for c in self._commits("R42")))
        self.assertIn(runs.RULES_A, dict(runs.DEFINITIONS["R42"].files))
