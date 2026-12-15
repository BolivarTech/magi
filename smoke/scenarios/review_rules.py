# Author: Julian Bolivar
# Version: 0.28.1
# Date: 2026-12-15

"""Scenarios S61-S70: the context and suppression files of a code review (U2, REQ-C01-C08, C11-C17).

Every run is answered by the scripted backend (``runs.ScriptedBackend``), whose
record holds every request the review sent, so what reached the trio, the gate
or nothing at all is read off the bytes that left the process:

* S61 (R25, C-S1, C-S12): a review of three batches or more with
  ``--context``; the context file's text reaches every trio request, the
  summary names the file, and no gate request carries it.
* S62 (R26 and R27, C-S2): a one-line key in the context is masked, the rest
  of the context still reaches the trio; a key block is refused before any
  model call, naming ``--context``.
* S63 (R28, C-S3): a context one byte over :data:`MAX_CONTEXT_FILE_BYTES` is
  refused before any model call, naming the limit.
* S64 (R29-R32, C-S9): the toml's ``suppress_file`` applies, ``--suppress``
  replaces it for the run, and a ``--suppress`` outside the workspace or a
  missing ``context_file`` is refused before any model call, naming it; so is a
  ``--context`` outside the workspace beside a valid ``context_file`` (R48),
  naming the option, which shows the option replaced the key. A ``--suppress``
  file the workspace's ``.gitignore`` excludes still applies (R49).
* S65 (R29, C-S5, C-S6, C-S15): the suppressed finding leaves the main list
  for ``suppressed`` and the text's ``## Suppressed``, never reaches the gate,
  the entry that matched nothing is reported, and every entry reaches the
  trio's prompt.
* S66 (R34, C-S16): the mage that reported the suppressed finding is counted in
  ``suppressed_reported_by``, named in ``verdict_may_rest_on_suppressed`` with its
  verdict, and in the text's REQ-C16 line; no verdict or consensus is recomputed.
* S67 (R35, C-S16 observation): the same review against the real trio, which
  asserts only that the report carries ``suppressed_reported_by`` as an object;
  what the models chose to report is observed, never judged.
* S68 (R36-R38, C-S7): an unknown key, an empty reason and an entry with only
  ``file`` and ``reason`` are each refused before any model call, naming the
  file.
* S69 (R39 and R40, C-S13): a suppression file the reviewed commit changes is named
  under ``rules_files_in_change`` and in the text's warning line; one it leaves alone
  is named in neither.
* S70 (R41, R42 and R40, C-S17, C-S18): the working tree's version of the file is the
  one applied; a file modified there or never committed is named under
  ``rules_files_uncommitted`` and in the text's warning line (the untracked one is
  applied too); a clean file raises no such warning.
* S72 (R47, C-S8): a review given no context and no suppression file keeps the v0.27.2 report: the
  new summary keys are present and empty (the two file paths ``null``), the text has no
  ``## Suppressed`` section and both findings stay in the main list.

A refusal is one definition here (:func:`_refused`): the misuse exit **and** no
model call, so a crash before the first request never reads as one. A review is
read once per run (:func:`_reviewed`), whatever the scenario that judges it.

The copies of the product's limit and cause are pinned against
``src/review/rules.rs`` by ``smoke/tests/test_rust_sync.py``
(``ReviewRulesSyncTests``), and the summary keys read here by
``ReportKeyTests``.
"""

import re

from smoke import runs
from smoke.errors import HarnessError, ProductOutputError
from smoke.outcome import Finding, Outcome
from smoke.registry import scenario

S61_ASSERTIONS = (
    "the context file's text reaches every trio request of the review",
    "the review planned at least three batches with the context charged and lost none",
    "code_review.context_file names the file in use",
    "no gate request carries text of the context file",
)
S62_ASSERTIONS = (
    "a single-line secret in the context reaches no trio request in clear",
    "the rest of a masked context still reaches the trio",
    "a context holding a key block is refused before any model call",
    "the key-block refusal names --context",
)
S63_ASSERTIONS = (
    "a context over MAX_CONTEXT_FILE_BYTES is refused before any model call",
    "the size refusal names the limit",
)
S64_ASSERTIONS = (
    "the suppress_file of the toml applies when no option is given",
    "--suppress replaces the toml's suppress_file for the run",
    "a --suppress path outside the workspace is refused before any model call, naming --suppress",
    "a context_file that does not exist is refused before any model call, naming context_file",
    "a --context path outside the workspace is refused before any model call, naming --context, "
    "though the toml's context_file is valid",
    "a --suppress file .gitignore excludes still applies for the run and is named under "
    "code_review.rules_files_uncommitted",
)
S65_ASSERTIONS = (
    "the suppressed finding is listed under code_review.suppressed with its reason, entry and suppress_file",
    "the suppressed finding is not in the main findings list",
    "the suppressed finding never reaches the gate",
    "an entry that suppressed nothing is listed under code_review.suppressions_unused",
    "the text report lists the suppressed finding with its reason",
    "the suppression entries reach the batch prompt",
)
S66_ASSERTIONS = (
    "code_review.suppressed_reported_by counts the suppressed finding against the mage that reported it",
    "code_review.verdict_may_rest_on_suppressed names that mage, its verdict and the entry",
    "the text report says <mage> reported N suppressed findings despite the suppression list",
)
S67_ASSERTIONS = (
    "a review with suppressions against the real trio exits 0 and reports suppressed_reported_by",
    "observation: suppressed findings the real mages reported despite the list (no verdict)",
)
S68_ASSERTIONS = (
    "a suppression entry with an unknown key is a load error before any model call",
    "a suppression entry with an empty reason is a load error before any model call",
    "an entry with only file and reason is refused as too broad before any model call",
)
S69_ASSERTIONS = (
    "a suppression file changed by the reviewed commit is named under code_review.rules_files_in_change",
    "a suppression file the reviewed commit leaves alone is not named",
)
S70_ASSERTIONS = (
    "the working tree's version of the suppression file is the one applied",
    "a suppression file modified in the working tree is named under code_review.rules_files_uncommitted",
    "a suppression file never committed is named under code_review.rules_files_uncommitted",
    "a clean suppression file raises no uncommitted warning",
)
S72_ASSERTIONS = (
    "without options the new keys are present and empty: no suppression, no rules file, no dropped model",
    "without options the text report has no Suppressed section and both findings stay in the main list",
)

#: Copy of MAX_CONTEXT_FILE_BYTES (B); test_rust_sync.py fails on drift.
MAX_CONTEXT_FILE_BYTES = 8192

#: The envelope's key for the code review summary, and for the text report.
CODE_REVIEW_KEY = "code_review"
RESPONSE_KEY = "response"

#: The product's exit codes: a review that completed, and one refused for what the caller asked
#: (``review_error_exit`` in ``src/main.rs``; ``RulesFile`` is one of them).
EXIT_OK = 0
EXIT_MISUSE = 2

#: How a trio request's and a gate request's paths end (the scripted backend's wire).
TRIO_PATH_SUFFIX = "/api/chat"
GATE_PATH_SUFFIX = "/systemone"

#: The option that names the context file on the command line; a refusal names it.
RULES_CONTEXT_OPTION = "--context"

#: The fewest batches R25 must plan, and so the fewest trio requests: one per seat and batch.
MIN_BATCHES = runs.REVIEW_MIN_BATCHES
MIN_TRIO_REQUESTS = MIN_BATCHES * len(runs.SEATS)

#: The fewest trio requests R26 must send: a one-line token is masked, not refused (C-S2), so
#: the review reaches the trio at least once, and S62.2 is never vacuous.
MIN_MASKED_TRIO_REQUESTS = 1

#: The context file's mark in a request body, and R26's toy key.
SENTINEL = runs.RULES_CONTEXT_SENTINEL.encode("utf-8")
MASKED_KEY = runs.REVIEW_MASKED_KEY

#: The option and the key a rules-file refusal names (``SUPPRESS_OPTION`` and ``RULES_CONTEXT_FILE_KEY``
#: in ``src/review/rules.rs``): the product's ``RulesFile`` error starts with the one in use.
SUPPRESS_OPTION = "--suppress"
RULES_CONTEXT_FILE_KEY = "context_file"

#: The heading of the text report's suppressed list (``write_suppressed`` in ``src/review/report.rs``).
SUPPRESSED_HEADING = "## Suppressed"

#: R29's and R30's two findings, F135 (suppressed by ``RULES_A``) and F151 (by ``RULES_B`` only).
F135, F151 = runs.SUPPRESSION_FINDINGS

#: The REQ-C16 line of the text report (``write_suppressed`` in ``src/review/report.rs``); the
#: first placeholder is the mage's serialized (lowercase) name, the second the count.
#: test_rust_sync.py fails on drift of the product's format string.
REPORTED_DESPITE = "%s reported %d suppressed findings despite the suppression list"

#: The mage R34 scripts to report the covered finding and reject, and its verdict (its serialized
#: name is the seat's, lowercase).
REPORTING_MAGE = runs.REPORTING_SEAT
REPORTING_VERDICT = "reject"

#: The start of the text report's two rules-file warning lines (REQ-C14, C17; ``write_rules_notices`` in
#: ``src/review/report.rs``): the paths follow, joined by ``", "``. Copies of the C6 warning lines;
#: test_rust_sync.py fails on drift.
CHANGED_WARNING = "rules files changed by the reviewed change: "
UNCOMMITTED_WARNING = "rules files with uncommitted changes: "

#: The reason of the working tree's version of the rules file in R41 (the committed one's is APPLIED_REASON).
WORKING_TREE_REASON = runs.RULES_A_V2_REASON

#: The unknown key R36's suppression file declares (``runs.RULES_BAD``'s body for R36).
S68_UNKNOWN_KEY = "colour"

#: The cause each S68 refusal names, in the order of :data:`S68_ASSERTIONS` (R36, R37, R38): copies
#: of ``parse_entry``'s causes (src/review/rules.rs); test_rust_sync.py fails on drift. MAGI FIX
#: (S6 A loop3): the file name alone was the needle of all three, so a refusal for another cause
#: passed the wrong assertion.
S68_CAUSES = (
    "unknown key `%s`" % S68_UNKNOWN_KEY,
    "key `reason` is missing or empty",
    "too broad: declare",
)

#: How much of a failed real run's stderr a ``CANNOT_TEST`` detail carries.
MAX_STDERR_DETAIL_CHARS = 300

#: The reasons of ``RULES_A``'s two entries, as they reach a prompt or the report.
APPLIED_REASON = runs.REASON_SENTINEL
STALE_REASON = runs.STALE_REASON


def _finding(texts, index, outcome, run_id, detail=""):
    """Build the finding for assertion *index* of *texts*.

    Args:
        texts: The scenario's assertion texts.
        index: Position in *texts*.
        outcome: What became of it.
        run_id: The shared run it came from.
        detail: The cause when the outcome is not ``PASS``, or an observation on a ``PASS``.

    Returns:
        Finding: The finding.
    """
    return Finding(assertion=texts[index], outcome=outcome, detail=detail, run_id=run_id)


def _verdict(texts, index, run_id, held, detail):
    """Turn a boolean check into a ``PASS`` or ``FAIL`` finding.

    Args:
        texts: The scenario's assertion texts.
        index: Position in *texts*.
        run_id: The shared run it came from.
        held: Whether the property held.
        detail: The cause reported when it did not.

    Returns:
        Finding: ``PASS`` when *held*, otherwise ``FAIL`` carrying *detail*.
    """
    return _finding(texts, index, Outcome.PASS if held else Outcome.FAIL, run_id, "" if held else detail)


def _no_capture(texts, indexes, run_id):
    """``CANNOT_TEST`` findings for the assertions of *indexes*: their run produced no capture.

    Args:
        texts: The scenario's assertion texts.
        indexes: The positions in *texts* the run feeds.
        run_id: The run that produced nothing.

    Returns:
        list: One :class:`Finding` per entry of *indexes*, in order.
    """
    return [_finding(texts, index, Outcome.CANNOT_TEST, run_id, "run %s produced no capture to inspect" % run_id)
            for index in indexes]


def _requests(run, run_id):
    """The scripted record of *run*.

    Args:
        run: A ``RunResult`` of a scripted definition.
        run_id: Its id, for the error.

    Returns:
        tuple: Its ``ScriptedRequest`` entries, in arrival order.

    Raises:
        HarnessError: When the run carries no scripted record: its definition is not scripted.
    """
    if run.scripted_requests is None:
        raise HarnessError("run %s carries no scripted record; its definition must be scripted" % run_id)
    return run.scripted_requests


def _bodies(requests, suffix):
    """The bodies of the requests among *requests* whose path ends with *suffix*.

    Args:
        requests: ``ScriptedRequest`` entries.
        suffix: :data:`TRIO_PATH_SUFFIX` or :data:`GATE_PATH_SUFFIX`.

    Returns:
        list: Their bodies, in order.
    """
    return [request.body for request in requests if request.path.endswith(suffix)]


def _refused(run, requests):
    """Whether *run* was refused before any model call: the misuse exit and no model request.

    The one definition every refusal of these scenarios reads: an exit other than
    :data:`EXIT_MISUSE` with no model call is a crash, not a refusal.

    Args:
        run: The ``RunResult``.
        requests: Its scripted record.

    Returns:
        bool: ``True`` when it exited :data:`EXIT_MISUSE` and ``runs.model_calls`` is empty.
    """
    return run.output.exit_code == EXIT_MISUSE and len(runs.model_calls(requests)) == 0


def _refusal_detail(run, requests):
    """Why *run* is not a refusal, for a ``FAIL`` finding.

    Args:
        run: The ``RunResult``.
        requests: Its scripted record.

    Returns:
        str: The exit code and the model requests it sent.
    """
    return ("exited %d (expected %d) after %d model requests (expected none): %s"
            % (run.output.exit_code, EXIT_MISUSE, len(runs.model_calls(requests)),
               [request.path for request in runs.model_calls(requests)]))


def _judge(texts, run):
    """Hand *run* to the checks of the scenario *texts* names.

    Args:
        texts: One of the module's ``S6n_ASSERTIONS`` tuples.
        run: R25's or R28's ``RunResult``, or a dict of them by run id for a scenario that
            declares several runs (S62, S64, S68-S70); ``None`` (or a ``None`` entry) when a run
            produced no capture.

    Returns:
        list: One :class:`Finding` per entry of *texts*, in order.

    Raises:
        HarnessError: When a run carries no scripted record, or *texts* is no scenario's tuple.
    """
    if texts is S61_ASSERTIONS:
        return _reviewed(texts, range(len(texts)), "R25", run)
    if texts is S62_ASSERTIONS:
        return _check_s62(run)
    if texts is S63_ASSERTIONS:
        return _check_s63(run)
    if texts is S64_ASSERTIONS:
        return _check_s64(run)
    if texts is S65_ASSERTIONS:
        return _reviewed(texts, range(len(texts)), "R29", run)
    if texts is S66_ASSERTIONS:
        return _reviewed(texts, range(len(texts)), "R34", run)
    if texts is S67_ASSERTIONS:
        return _observed(texts, run)
    if texts is S69_ASSERTIONS:
        return _check_s69(run)
    if texts is S70_ASSERTIONS:
        return _check_s70(run)
    if texts is S72_ASSERTIONS:
        return _reviewed(texts, range(len(texts)), "R47", run)
    # MAGI FIX (S6 A loop2): S68 is named, so a tuple with no checks is a harness defect (exit 3)
    # rather than being judged as S68's refusals.
    if texts is S68_ASSERTIONS:
        return [_refusal(texts, index, run_id, run.get(run_id), (runs.RULES_BAD, cause))
                for index, run_id, cause in zip(range(len(texts)), ("R36", "R37", "R38"), S68_CAUSES)]
    raise HarnessError("no checks judge the assertions %r" % (texts,))


def _observed(texts, run):
    """Judge S67 over R35, the review against the real trio.

    A run that did not exit 0 is ``CANNOT_TEST`` with its stderr: the backend or the trio was
    not there to observe, which is not a verdict on the product.

    Args:
        texts: :data:`S67_ASSERTIONS`.
        run: R35's ``RunResult``, or ``None``.

    Returns:
        list: One :class:`Finding` per entry of *texts*, in order.
    """
    if run is not None and run.output.exit_code != EXIT_OK:
        detail = "exited %d: %s" % (run.output.exit_code,
                                    run.output.stderr.decode("utf-8", "replace")[:MAX_STDERR_DETAIL_CHARS])
        return [_finding(texts, index, Outcome.CANNOT_TEST, "R35", detail) for index in range(len(texts))]
    return _reviewed(texts, range(len(texts)), "R35", run)


def _reviewed(texts, indexes, run_id, run):
    """Read the review *run* once and judge the assertions *indexes* of *texts* over it.

    The one place the summary and the text report are read: every scenario that judges a
    completed review (S61 over R25, S64 over R29, R30 and R49, S65 over R29, S66 over R34, S67 over
    R35, S69 over R39 and R40, S70 over R41, R42 and R40, S72 over R47) goes through here.

    Args:
        texts: The scenario's assertion texts.
        indexes: The positions in *texts* this run feeds.
        run_id: The run (``R25``, ``R29``, ``R30``, ``R34``, ``R35``, ``R39`` to ``R42``, ``R47`` or ``R49``); with *texts*,
            picks the checks.
        run: Its ``RunResult``, or ``None``.

    Returns:
        list: One :class:`Finding` per entry of *indexes*, in order: every one ``CANNOT_TEST``
        without a capture, every one ``FAIL`` when the review did not exit 0 or its stdout is
        not JSON.

    Raises:
        HarnessError: When the run carries no scripted record, or no checks read *run_id* for *texts*.
    """
    if run is None:
        return _no_capture(texts, indexes, run_id)
    # R35 runs the real trio: nothing is scripted, so it carries no record to read.
    requests = () if texts is S67_ASSERTIONS else _requests(run, run_id)
    code = run.output.exit_code
    try:
        document = run.output.json()
    except ProductOutputError as exc:
        return [_finding(texts, index, Outcome.FAIL, run_id,
                         "exited %d; stdout is not a JSON document: %s" % (code, exc)) for index in indexes]
    if code != EXIT_OK:
        return [_finding(texts, index, Outcome.FAIL, run_id, "exited %d, expected %d" % (code, EXIT_OK))
                for index in indexes]
    section = document.get(CODE_REVIEW_KEY)
    if not isinstance(section, dict):
        section = {}
    text = document.get(RESPONSE_KEY)
    if not isinstance(text, str):
        text = ""
    if texts is S61_ASSERTIONS:
        return _check_s61(section, requests)
    if texts is S65_ASSERTIONS:
        return _check_s65(section, text, requests)
    if texts is S66_ASSERTIONS:
        return _check_s66(section, text)
    if texts is S67_ASSERTIONS:
        return _check_s67(section)
    if texts is S69_ASSERTIONS:
        return _check_s69_run(run_id, section, text)
    if texts is S70_ASSERTIONS:
        return _check_s70_run(run_id, section, text)
    if texts is S72_ASSERTIONS:
        return _check_s72(section, text, run.output.stdout)
    # MAGI FIX (S6 A loop3): S64 is named with both of its runs, so any other pairing is a harness
    # defect (exit 3) rather than being judged as S64.2.
    if texts is S64_ASSERTIONS and run_id == "R29":
        return [_check_s64_toml(section)]
    if texts is S64_ASSERTIONS and run_id in ("R30", "R49"):
        return [_check_s64_option(section, run_id)]
    raise HarnessError("no checks read run %s for the assertions %r" % (run_id, texts))


def _check_s61(section, requests):
    """Judge S61 over R25's summary and scripted record.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).
        requests: R25's scripted record.

    Returns:
        list: One :class:`Finding` per entry of :data:`S61_ASSERTIONS`, in order.
    """
    texts, run_id = S61_ASSERTIONS, "R25"
    trio = _bodies(requests, TRIO_PATH_SUFFIX)
    without = len([body for body in trio if SENTINEL not in body])
    planned = section.get("batches_planned")
    failed = section.get("failed_batches")
    planned_ok = isinstance(planned, int) and not isinstance(planned, bool) and planned >= MIN_BATCHES
    return [
        _verdict(texts, 0, run_id, len(trio) >= MIN_TRIO_REQUESTS and without == 0,
                 "%d trio requests (at least %d expected), %d of them without the context file's text"
                 % (len(trio), MIN_TRIO_REQUESTS, without)),
        _verdict(texts, 1, run_id, planned_ok and failed == [],
                 "code_review.batches_planned is %r (at least %d expected) and failed_batches is %r (expected [])"
                 % (planned, MIN_BATCHES, failed)),
        _verdict(texts, 2, run_id, section.get("context_file") == runs.RULES_CONTEXT_PATH,
                 "code_review.context_file is %r, expected %r"
                 % (section.get("context_file"), runs.RULES_CONTEXT_PATH)),
        _gate_finding(requests, run_id),
    ]


def _gate_finding(requests, run_id):
    """Judge S61.4: no gate request carries the context file's text.

    Args:
        requests: R25's scripted record.
        run_id: The shared run, for the finding.

    Returns:
        Finding: ``FAIL`` when a gate request carries :data:`SENTINEL`; ``PASS`` otherwise, with
        an observation when R25 sent no gate request at all (its mages report nothing, so the
        check is vacuous there: C-S12's coverage is the suite of B and C).
    """
    gate = _bodies(requests, GATE_PATH_SUFFIX)
    carrying = len([body for body in gate if SENTINEL in body])
    if carrying:
        return _finding(S61_ASSERTIONS, 3, Outcome.FAIL, run_id,
                        "%d of %d gate requests carry the context file's text" % (carrying, len(gate)))
    if not gate:
        return _finding(S61_ASSERTIONS, 3, Outcome.PASS, run_id,
                        "vacuous: the review sent no gate request; C-S12 is covered by the unit suite")
    return _finding(S61_ASSERTIONS, 3, Outcome.PASS, run_id)


def _check_s62(pair):
    """Judge S62 over R26 (masked) and R27 (refused).

    Args:
        pair: ``{"R26": ..., "R27": ...}``, a ``None`` entry for a run without a capture.

    Returns:
        list: One :class:`Finding` per entry of :data:`S62_ASSERTIONS`, in order.

    Raises:
        HarnessError: When a run carries no scripted record.
    """
    texts = S62_ASSERTIONS
    masked, refused = pair.get("R26"), pair.get("R27")
    findings = []
    if masked is None:
        findings.extend(_no_capture(texts, (0, 1), "R26"))
    else:
        requests = _requests(masked, "R26")
        clear = len([request for request in requests if MASKED_KEY in request.body])
        trio = _bodies(requests, TRIO_PATH_SUFFIX)
        without = len([body for body in trio if SENTINEL not in body])
        findings.append(_verdict(texts, 0, "R26", clear == 0,
                                 "%d of %d requests carry the context's key in clear" % (clear, len(requests))))
        findings.append(_verdict(texts, 1, "R26", len(trio) >= MIN_MASKED_TRIO_REQUESTS and without == 0,
                                 "%d trio requests (at least %d expected), %d of them without the context "
                                 "file's text" % (len(trio), MIN_MASKED_TRIO_REQUESTS, without)))
    if refused is None:
        findings.extend(_no_capture(texts, (2, 3), "R27"))
    else:
        requests = _requests(refused, "R27")
        findings.append(_verdict(texts, 2, "R27", _refused(refused, requests),
                                 _refusal_detail(refused, requests)))
        findings.append(_verdict(texts, 3, "R27", RULES_CONTEXT_OPTION.encode("utf-8") in refused.output.stderr,
                                 "stderr does not name %s" % RULES_CONTEXT_OPTION))
    return findings


def _check_s63(run):
    """Judge S63 over R28.

    Args:
        run: R28's ``RunResult``, or ``None``.

    Returns:
        list: One :class:`Finding` per entry of :data:`S63_ASSERTIONS`, in order.

    Raises:
        HarnessError: When R28 carries no scripted record.
    """
    texts, run_id = S63_ASSERTIONS, "R28"
    if run is None:
        return _no_capture(texts, range(len(texts)), run_id)
    requests = _requests(run, run_id)
    limit = str(MAX_CONTEXT_FILE_BYTES).encode("utf-8")
    return [
        _verdict(texts, 0, run_id, _refused(run, requests), _refusal_detail(run, requests)),
        _verdict(texts, 1, run_id, limit in run.output.stderr,
                 "stderr does not name the limit of %d bytes" % MAX_CONTEXT_FILE_BYTES),
    ]


def _refusal(texts, index, run_id, run, needles):
    """Judge one refusal assertion: *run* refused before any model call, its stderr naming *needles*.

    Args:
        texts: The scenario's assertion texts.
        index: Position in *texts*.
        run_id: The run.
        run: Its ``RunResult``, or ``None``.
        needles: The texts its stderr must all carry (the option or key, the file, the cause).

    Returns:
        Finding: ``CANNOT_TEST`` without a capture; ``PASS`` when it was refused (:func:`_refused`)
        and its stderr carries every needle; ``FAIL`` otherwise, naming each half that broke.

    Raises:
        HarnessError: When the run carries no scripted record.
    """
    if run is None:
        return _no_capture(texts, (index,), run_id)[0]
    requests = _requests(run, run_id)
    missing = [needle for needle in needles if needle.encode("utf-8") not in run.output.stderr]
    refused = _refused(run, requests)
    problems = ([] if refused else [_refusal_detail(run, requests)]) + (
        ["stderr does not name %s" % ", ".join(missing)] if missing else [])
    return _verdict(texts, index, run_id, refused and not missing, "; ".join(problems))


def _entries(value):
    """The elements of a summary list, ``[]`` when *value* is not a list.

    Args:
        value: What the summary holds under a list key.

    Returns:
        list: Its elements, whatever their type.
    """
    return value if isinstance(value, list) else []


def _field(entry, key):
    """The value *entry* holds under *key*, ``None`` when *entry* is not a dict.

    Args:
        entry: One element of a summary list.
        key: The field.

    Returns:
        object: The value, or ``None``.
    """
    return entry.get(key) if isinstance(entry, dict) else None


def _at(entry, finding):
    """Whether *entry* sits at the file and line of the scripted *finding*.

    Args:
        entry: One element of ``findings``, ``suppressed`` or the like.
        finding: :data:`F135` or :data:`F151`.

    Returns:
        bool: ``True`` when both its ``file`` and its ``line`` are the finding's.
    """
    return _field(entry, "file") == finding.get("file") and _field(entry, "line") == finding.get("line")


def _check_s64_toml(section):
    """Judge S64.1 over R29: a suppression attributed to the toml's file applied.

    Args:
        section: R29's ``code_review`` summary (``{}`` when absent).

    Returns:
        Finding: S64.1's.
    """
    suppressed = _entries(section.get("suppressed"))
    held = any(_field(entry, "suppress_file") == runs.RULES_A for entry in suppressed)
    return _verdict(S64_ASSERTIONS, 0, "R29", held,
                    "code_review.suppressed holds no finding suppressed by %s: %r" % (runs.RULES_A, suppressed))


#: The S64 assertion each ``--suppress`` run feeds: R30 the replacement of the toml's file, R49 the
#: same replacement with ``RULES_B`` excluded by ``.gitignore`` (hotfix 0.28.1).
_S64_OPTION_INDEX = {"R30": 1, "R49": 5}


def _check_s64_option(section, run_id):
    """Judge S64.2 over R30, or S64.6 over R49: ``--suppress`` replaced the toml's file.

    Every suppressed finding is attributed to ``RULES_B``, there is at least one and one is F151;
    F135 (``RULES_A``'s, unapplied) stays in ``findings`` and F151 is not there. In R49 ``RULES_B``
    is excluded by the workspace's ``.gitignore``, so the same check shows it was accepted, and
    ``rules_files_uncommitted`` must name it (REQ-C17 counts an ignored file).

    Args:
        section: The run's ``code_review`` summary (``{}`` when absent).
        run_id: ``R30`` or ``R49``.

    Returns:
        Finding: S64.2's or S64.6's.
    """
    suppressed = _entries(section.get("suppressed"))
    findings = _entries(section.get("findings"))
    only_b = bool(suppressed) and all(_field(entry, "suppress_file") == runs.RULES_B for entry in suppressed)
    held = (only_b and any(_at(entry, F151) for entry in suppressed)
            and any(_at(entry, F135) for entry in findings) and not any(_at(entry, F151) for entry in findings))
    uncommitted = section.get("rules_files_uncommitted")
    if run_id == "R49":
        held = held and isinstance(uncommitted, list) and runs.RULES_B in uncommitted
    return _verdict(S64_ASSERTIONS, _S64_OPTION_INDEX[run_id], run_id, held,
                    "expected only %s's suppression of F151 and F135 kept%s; suppressed is %r, findings %r, "
                    "rules_files_uncommitted %r"
                    % (runs.RULES_B, " and the file named uncommitted" if run_id == "R49" else "",
                       suppressed, findings, uncommitted))


def _check_s64(pair):
    """Judge S64 over R29-R32, R48 and R49.

    Args:
        pair: ``{"R29": ..., "R30": ..., "R31": ..., "R32": ..., "R48": ..., "R49": ...}``, a ``None`` entry for a
            run without a capture.

    Returns:
        list: One :class:`Finding` per entry of :data:`S64_ASSERTIONS`, in order.

    Raises:
        HarnessError: When a run carries no scripted record.
    """
    texts = S64_ASSERTIONS
    return (_reviewed(texts, (0,), "R29", pair.get("R29")) + _reviewed(texts, (1,), "R30", pair.get("R30"))
            + [_refusal(texts, 2, "R31", pair.get("R31"), (SUPPRESS_OPTION, runs.RULES_OUTSIDE_CAUSE)),
               _refusal(texts, 3, "R32", pair.get("R32"), (RULES_CONTEXT_FILE_KEY,)),
               # MAGI FIX (S6 B2 loop1): REQ-S01 «Contexto», an outside --context over a valid toml key.
               _refusal(texts, 4, "R48", pair.get("R48"), (RULES_CONTEXT_OPTION, runs.RULES_OUTSIDE_CAUSE))]
            + _reviewed(texts, (5,), "R49", pair.get("R49")))


def _check_s65(section, text, requests):
    """Judge S65 over R29's summary, text report and scripted record.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (``""`` when absent).
        requests: R29's scripted record.

    Returns:
        list: One :class:`Finding` per entry of :data:`S65_ASSERTIONS`, in order.
    """
    texts, run_id = S65_ASSERTIONS, "R29"
    suppressed = _entries(section.get("suppressed"))
    unused = _entries(section.get("suppressions_unused"))
    listed = any(_at(entry, F135) and _field(entry, "reason") == APPLIED_REASON
                 and isinstance(_field(entry, "entry"), int) and not isinstance(_field(entry, "entry"), bool)
                 and _field(entry, "suppress_file") == runs.RULES_A for entry in suppressed)
    kept = [entry for entry in _entries(section.get("findings")) if _at(entry, F135)]
    gate = _bodies(requests, GATE_PATH_SUFFIX)
    leaked = len([body for body in gate if F135.get("title").encode("utf-8") in body])
    judged = len([body for body in gate if F151.get("title").encode("utf-8") in body])
    reviewing = [body for body in _bodies(requests, TRIO_PATH_SUFFIX) if F135.get("file").encode("utf-8") in body]
    without = len([body for body in reviewing
                   if APPLIED_REASON.encode("utf-8") not in body or STALE_REASON.encode("utf-8") not in body])
    return [
        _verdict(texts, 0, run_id, listed,
                 "code_review.suppressed holds no entry for %s:%s with reason %r, an entry number and "
                 "suppress_file %s: %r" % (F135.get("file"), F135.get("line"), APPLIED_REASON, runs.RULES_A,
                                           suppressed)),
        _verdict(texts, 1, run_id, not kept, "the suppressed finding is still in findings: %r" % kept),
        _verdict(texts, 2, run_id, leaked == 0 and judged > 0,
                 "%d of %d gate requests carry the suppressed finding's title, %d the kept one's (at least 1 "
                 "expected)" % (leaked, len(gate), judged)),
        _verdict(texts, 3, run_id,
                 any(_field(entry, "file") == runs.UNUSED_SUPPRESSION_FILE
                     and _field(entry, "suppress_file") == runs.RULES_A for entry in unused),
                 "code_review.suppressions_unused holds no entry for %s of %s: %r"
                 % (runs.UNUSED_SUPPRESSION_FILE, runs.RULES_A, unused)),
        _verdict(texts, 4, run_id, SUPPRESSED_HEADING in text and APPLIED_REASON in text,
                 "the text report lacks %s or the reason %r" % (SUPPRESSED_HEADING, APPLIED_REASON)),
        _verdict(texts, 5, run_id, len(reviewing) > 0 and without == 0,
                 "%d trio requests review %s (at least 1 expected), %d of them without both entries' reasons"
                 % (len(reviewing), F135.get("file"), without)),
    ]


def _count(value, expected):
    """Whether *value* is the integer *expected* (a ``bool`` is not one).

    Args:
        value: What the summary holds for one mage.
        expected: The count.

    Returns:
        bool: ``True`` when *value* is an ``int`` equal to *expected*.
    """
    return isinstance(value, int) and not isinstance(value, bool) and value == expected


def _check_s66(section, text):
    """Judge S66 over R34's summary and text report.

    Only :data:`REPORTING_MAGE` reports the covered finding, once: it alone is counted (any other
    mage absent or at 0), it alone is warned about (exactly one element, with a non-empty
    ``entries``), and the text line carries its name and the count.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (``""`` when absent).

    Returns:
        list: One :class:`Finding` per entry of :data:`S66_ASSERTIONS`, in order.
    """
    texts, run_id = S66_ASSERTIONS, "R34"
    counts = section.get("suppressed_reported_by")
    rests = _entries(section.get("verdict_may_rest_on_suppressed"))
    only_reporter = isinstance(counts, dict) and _count(counts.get(REPORTING_MAGE), 1) and all(
        _count(value, 0) for mage, value in counts.items() if mage != REPORTING_MAGE)
    named = (len(rests) == 1 and _field(rests[0], "mage") == REPORTING_MAGE
             and _field(rests[0], "verdict") == REPORTING_VERDICT
             and bool(_entries(_field(rests[0], "entries"))))
    line = REPORTED_DESPITE % (REPORTING_MAGE, 1)
    return [
        _verdict(texts, 0, run_id, only_reporter,
                 "code_review.suppressed_reported_by is %r, expected only {%r: 1}" % (counts, REPORTING_MAGE)),
        _verdict(texts, 1, run_id, named,
                 "code_review.verdict_may_rest_on_suppressed is %r, expected exactly one warning for %s "
                 "(%s) with a non-empty entries list" % (rests, REPORTING_MAGE, REPORTING_VERDICT)),
        _verdict(texts, 2, run_id, line in text, "the text report lacks the line %r" % line),
    ]


def _warned(text, prefix, path):
    """Whether a warning line of the text report starting with *prefix* names *path*.

    Only lines that start with *prefix* count: the report also names the rules file in its
    ``suppression file:`` line and in ``## Suppressed``, which are no warning.

    Args:
        text: The text report.
        prefix: :data:`CHANGED_WARNING` or :data:`UNCOMMITTED_WARNING`.
        path: The rules file's workspace-relative path.

    Returns:
        bool: ``True`` when the list after *prefix*, split by ``", "``, holds *path* on any such line.
    """
    return any(path in line[len(prefix):].split(", ") for line in text.splitlines() if line.startswith(prefix))


def _check_s69_run(run_id, section, text):
    """Judge S69 over one run's summary and text report.

    Args:
        run_id: ``"R39"`` (the commit changes the rules file) or ``"R40"`` (it leaves it alone).
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (``""`` when absent).

    Returns:
        list: The one :class:`Finding` the run feeds: S69.1 for R39, S69.2 for R40. Presence needs
        the key to be exactly the file and a warning line naming it; absence needs the key empty
        (present) and no warning line naming it.
    """
    texts, named = S69_ASSERTIONS, runs.RULES_A
    listed = section.get("rules_files_in_change")
    warned = _warned(text, CHANGED_WARNING, named)
    if run_id == "R39":
        return [_verdict(texts, 0, run_id, listed == [named] and warned,
                         "rules_files_in_change is %r and the %r line %s %s, expected [%r] and a line naming it"
                         % (listed, CHANGED_WARNING, "names" if warned else "does not name", named, named))]
    return [_verdict(texts, 1, run_id, listed == [] and not warned,
                     "rules_files_in_change is %r and the %r line %s %s, expected [] and no line naming it"
                     % (listed, CHANGED_WARNING, "names" if warned else "does not name", named))]


def _check_s69(pair):
    """Judge S69 over R39 and R40.

    Args:
        pair: ``{"R39": ..., "R40": ...}``, a ``None`` entry for a run without a capture.

    Returns:
        list: One :class:`Finding` per entry of :data:`S69_ASSERTIONS`, in order.

    Raises:
        HarnessError: When a run carries no scripted record.
    """
    texts = S69_ASSERTIONS
    return _reviewed(texts, (0,), "R39", pair.get("R39")) + _reviewed(texts, (1,), "R40", pair.get("R40"))


def _check_s70_run(run_id, section, text):
    """Judge S70 over one run's summary and text report.

    Args:
        run_id: ``"R41"`` (modified in the working tree), ``"R42"`` (never committed) or ``"R40"`` (clean).
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (``""`` when absent).

    Returns:
        list: The findings the run feeds, in order: S70.1 and S70.2 for R41, S70.3 for R42, S70.4 for
        R40. S70.1: F151 suppressed with the working tree's reason and F135 not suppressed (the
        working tree replaces the committed file, no union). S70.2 and S70.3: the key is exactly the
        file and an uncommitted-warning line names it; S70.2 also leaves ``rules_files_in_change``
        empty; S70.3 also applies the untracked file (F135 suppressed by it). S70.4: the key empty
        (present) and no warning line naming the file.
    """
    texts, named = S70_ASSERTIONS, runs.RULES_A
    listed = section.get("rules_files_uncommitted")
    warned = _warned(text, UNCOMMITTED_WARNING, named)
    suppressed = _entries(section.get("suppressed"))
    seen = "rules_files_uncommitted is %r and the %r line %s %s" % (
        listed, UNCOMMITTED_WARNING, "names" if warned else "does not name", named)
    if run_id == "R41":
        applied = (any(_at(entry, F151) and _field(entry, "reason") == WORKING_TREE_REASON for entry in suppressed)
                   and not any(_at(entry, F135) for entry in suppressed))
        return [_verdict(texts, 0, run_id, applied,
                         "code_review.suppressed is %r, expected F151 with reason %r and no F135"
                         % (suppressed, WORKING_TREE_REASON)),
                _verdict(texts, 1, run_id,
                         listed == [named] and warned and section.get("rules_files_in_change") == [],
                         "%s, rules_files_in_change is %r; expected [%r], a line naming it and []"
                         % (seen, section.get("rules_files_in_change"), named))]
    if run_id == "R42":
        applied = any(_at(entry, F135) and _field(entry, "suppress_file") == named for entry in suppressed)
        return [_verdict(texts, 2, run_id, listed == [named] and warned and applied,
                         "%s, suppressed is %r; expected [%r], a line naming it and F135 suppressed by it"
                         % (seen, suppressed, named))]
    return [_verdict(texts, 3, run_id, listed == [] and not warned,
                     "%s; expected [] and no line naming it" % seen)]


def _check_s70(pair):
    """Judge S70 over R41, R42 and R40.

    Args:
        pair: ``{"R41": ..., "R42": ..., "R40": ...}``, a ``None`` entry for a run without a capture.

    Returns:
        list: One :class:`Finding` per entry of :data:`S70_ASSERTIONS`, in order.

    Raises:
        HarnessError: When a run carries no scripted record.
    """
    texts = S70_ASSERTIONS
    return (_reviewed(texts, (0, 1), "R41", pair.get("R41")) + _reviewed(texts, (2,), "R42", pair.get("R42"))
            + _reviewed(texts, (3,), "R40", pair.get("R40")))


def _null_present(stdout, key):
    """Whether the review's stdout carries *key* with the value ``null``.

    ``section.get`` cannot tell an absent key from a ``null`` one, and S72 needs the difference: the
    spec fixes both paths as ``null``, present. The raw document is read for it.

    Args:
        stdout: The review's standard output, as bytes.
        key: A summary key (a literal of the caller).

    Returns:
        bool: ``True`` when ``"<key>": null`` appears, whatever the whitespace around the colon. Declared
        limit: the same key null in another object of the document would also match; the product's
        summary holds each of these keys once.
    """
    return re.search(b'"' + re.escape(key.encode("utf-8")) + b'"\\s*:\\s*null', stdout) is not None


def _check_s72(section, text, stdout):
    """Judge S72 over R47's summary, text report and raw stdout.

    S72.1 holds when every new list or map key is present and empty, ``gate_dropped`` included, and both
    file paths are present as ``null``. S72.2 holds when the text has no ``## Suppressed`` section and the
    locations of ``findings`` are exactly F135's and F151's, by membership and not by count.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (``""`` when absent).
        stdout: The review's standard output, as bytes.

    Returns:
        list: One :class:`Finding` per entry of :data:`S72_ASSERTIONS`, in order.
    """
    texts, run_id = S72_ASSERTIONS, "R47"
    empty = (section.get("suppressed") == [] and section.get("suppressions_unused") == []
             and section.get("suppressed_reported_by") == {}
             and section.get("verdict_may_rest_on_suppressed") == []
             and section.get("rules_files_in_change") == [] and section.get("rules_files_uncommitted") == []
             and section.get("gate_dropped") == [])
    unset = (section.get("context_file") is None and _null_present(stdout, "context_file")
             and section.get("suppress_file") is None and _null_present(stdout, "suppress_file"))
    found = _entries(section.get("findings"))
    exact = (any(_at(entry, F135) for entry in found) and any(_at(entry, F151) for entry in found)
             and all(_at(entry, F135) or _at(entry, F151) for entry in found))
    return [
        _verdict(texts, 0, run_id, empty and unset,
                 "the new keys are not all present and empty: suppressed=%r suppressions_unused=%r "
                 "suppressed_reported_by=%r verdict_may_rest_on_suppressed=%r rules_files_in_change=%r "
                 "rules_files_uncommitted=%r gate_dropped=%r; context_file=%r suppress_file=%r "
                 "(expected null, present)"
                 % (section.get("suppressed"), section.get("suppressions_unused"),
                    section.get("suppressed_reported_by"), section.get("verdict_may_rest_on_suppressed"),
                    section.get("rules_files_in_change"), section.get("rules_files_uncommitted"),
                    section.get("gate_dropped"), section.get("context_file"), section.get("suppress_file"))),
        _verdict(texts, 1, run_id, SUPPRESSED_HEADING not in text and exact,
                 "the text %s %r and findings are %r, expected exactly the locations of %s:%s and %s:%s"
                 % ("holds" if SUPPRESSED_HEADING in text else "lacks", SUPPRESSED_HEADING, found,
                    F135.get("file"), F135.get("line"), F151.get("file"), F151.get("line"))),
    ]


def _check_s67(section):
    """Judge S67 over R35's summary: the key is there and an object; the rest is observed.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).

    Returns:
        list: One :class:`Finding` per entry of :data:`S67_ASSERTIONS`, in order: S67.1 ``FAIL``
        when the key is absent or not an object (never read with a default), S67.2 always ``PASS``
        carrying the observation, since what a model chose to report is not asserted.
    """
    texts, run_id = S67_ASSERTIONS, "R35"
    counts = section.get("suppressed_reported_by")
    rests = _entries(section.get("verdict_may_rest_on_suppressed"))
    return [
        _verdict(texts, 0, run_id, isinstance(counts, dict),
                 "code_review.suppressed_reported_by is %r, expected an object" % (counts,)),
        _finding(texts, 1, Outcome.PASS, run_id, "real trio: %r; may rest: %d mage(s)" % (counts, len(rests))),
    ]


@scenario("S61", assertions=S61_ASSERTIONS, run="R25")
def the_context_file_reaches_every_batch(run):
    """Check that the context file reaches every trio request of a multi-batch review and no gate request.

    Args:
        run: R25's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S61_ASSERTIONS`, in that order.
    """
    yield from _judge(S61_ASSERTIONS, run)


@scenario("S62", assertions=S62_ASSERTIONS, run=("R26", "R27"))
def a_secret_in_the_context_is_masked_or_refused(run):
    """Check that a one-line key in the context is masked and a key block refused before any model call.

    Args:
        run: ``{"R26": ..., "R27": ...}``, each a ``RunResult`` or ``None``.

    Yields:
        Finding: One per entry of :data:`S62_ASSERTIONS`, in that order.
    """
    yield from _judge(S62_ASSERTIONS, run)


@scenario("S63", assertions=S63_ASSERTIONS, run="R28")
def an_oversized_context_is_refused(run):
    """Check that a context over the product's limit is refused before any model call, naming the limit.

    Args:
        run: R28's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S63_ASSERTIONS`, in that order.
    """
    yield from _judge(S63_ASSERTIONS, run)


@scenario("S64", assertions=S64_ASSERTIONS, run=("R29", "R30", "R31", "R32", "R48", "R49"))
def the_suppression_file_follows_cli_over_toml(run):
    """Check the rules files' precedence and the refusal of an outside or missing rules path.

    Args:
        run: ``{"R29": ..., "R30": ..., "R31": ..., "R32": ..., "R48": ..., "R49": ...}``, each a ``RunResult`` or
            ``None``.

    Yields:
        Finding: One per entry of :data:`S64_ASSERTIONS`, in that order.
    """
    yield from _judge(S64_ASSERTIONS, run)


@scenario("S65", assertions=S65_ASSERTIONS, run="R29")
def a_suppressed_finding_is_reported_apart_and_skips_the_gate(run):
    """Check that a covered finding is listed apart, skips the gate, and every entry reaches the trio.

    Args:
        run: R29's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S65_ASSERTIONS`, in that order.
    """
    yield from _judge(S65_ASSERTIONS, run)


@scenario("S66", assertions=S66_ASSERTIONS, run="R34")
def the_mage_that_reported_a_suppressed_finding_is_named(run):
    """Check that the mage that reported a suppressed finding is counted, warned about and named in the text.

    Args:
        run: R34's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S66_ASSERTIONS`, in that order.
    """
    yield from _judge(S66_ASSERTIONS, run)


@scenario("S67", assertions=S67_ASSERTIONS, run="R35", needs_backend=True)
def the_real_trio_is_observed_on_suppressed_findings(run):
    """Observe, without a verdict, what the real trio reports against the suppression list.

    Args:
        run: R35's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S67_ASSERTIONS`, in that order.
    """
    yield from _judge(S67_ASSERTIONS, run)


@scenario("S68", assertions=S68_ASSERTIONS, run=("R36", "R37", "R38"))
def an_invalid_suppression_entry_is_a_load_error(run):
    """Check that an unknown key, an empty reason and a too broad entry are refused before any model call.

    Args:
        run: ``{"R36": ..., "R37": ..., "R38": ...}``, each a ``RunResult`` or ``None``.

    Yields:
        Finding: One per entry of :data:`S68_ASSERTIONS`, in that order.
    """
    yield from _judge(S68_ASSERTIONS, run)


@scenario("S69", assertions=S69_ASSERTIONS, run=("R39", "R40"))
def a_suppression_file_changed_by_the_commit_is_named(run):
    """Check that a rules file the reviewed commit changes is named, and one it leaves alone is not.

    Args:
        run: ``{"R39": ..., "R40": ...}``, each a ``RunResult`` or ``None``.

    Yields:
        Finding: One per entry of :data:`S69_ASSERTIONS`, in that order.
    """
    yield from _judge(S69_ASSERTIONS, run)


@scenario("S70", assertions=S70_ASSERTIONS, run=("R41", "R42", "R40"))
def an_uncommitted_suppression_file_is_applied_and_named(run):
    """Check that the working tree's rules file is applied and an uncommitted one is named, a clean one not.

    Args:
        run: ``{"R41": ..., "R42": ..., "R40": ...}``, each a ``RunResult`` or ``None``.

    Yields:
        Finding: One per entry of :data:`S70_ASSERTIONS`, in that order.
    """
    yield from _judge(S70_ASSERTIONS, run)


@scenario("S72", assertions=S72_ASSERTIONS, run="R47")
def a_review_without_options_keeps_the_v0_27_2_report(run):
    """Check that a review given no context and no suppression file reports as v0.27.2 did, plus empty new keys.

    Args:
        run: R47's ``RunResult``, or ``None``.

    Yields:
        Finding: One per entry of :data:`S72_ASSERTIONS`, in that order.
    """
    yield from _judge(S72_ASSERTIONS, run)
