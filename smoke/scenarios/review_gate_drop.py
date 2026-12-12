# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Scenarios S59 and S60: a gate model failing on the server is dropped for the rest of a review (U1).

Both runs are answered by the scripted backend (``runs.ScriptedBackend``), so the
gate model that fails does so on every request, deterministically:

* S59 (R23, G-S1): a chain of a model that leans under its threshold, one that
  fails with an HTTP 500 every time and one that keeps every finding. The
  failing model is asked exactly :data:`SERVER_FAILURE_LIMIT` times, never
  again after its third failure, and the report says so in JSON, in text and
  in the run log (REQ-G01, G01b, G03).
* S60 (R24, G-S5): the failing model is the whole chain, so once it is dropped
  no eligible model is left and the rest of the findings pass unfiltered with
  cause :data:`CAUSE_SERVER_FAILURES` (REQ-G07).

The copies of the product's contract below are pinned against
``src/review/gate.rs`` by ``smoke/tests/test_rust_sync.py``
(``GateDropSyncTests``), and the summary keys read here by ``ReportKeyTests``.
"""

from smoke import logs, runs
from smoke.errors import HarnessError, ProductOutputError
from smoke.outcome import Finding, Outcome
from smoke.registry import scenario

S59_ASSERTIONS = (
    "a gate model failing on the server every time is asked exactly SERVER_FAILURE_LIMIT times in one review",
    "after the drop the dropped model is never asked again and the next model judges the rest",
    "code_review.gate_dropped names the dropped model with one server-failure cause per failure",
    "the text report carries the line gate dropped: <model> (3 server failures: ...)",
    "the run log holds exactly one WARN entry for the dropped model",
)
S60_ASSERTIONS = (
    "the last eligible gate model is asked exactly SERVER_FAILURE_LIMIT times",
    "the findings past the drop pass unfiltered with cause server failures",
    "code_review.gate_dropped names the dropped model",
)

#: Copy of SERVER_FAILURE_LIMIT (src/review/gate.rs); test_rust_sync.py fails on drift.
SERVER_FAILURE_LIMIT = 3
#: Copy of CAUSE_SERVER_FAILURES (src/review/gate.rs); test_rust_sync.py fails on drift.
CAUSE_SERVER_FAILURES = "server failures"
#: The phrase of the drop's WARN entry (A1); test_rust_sync.py fails on drift.
DROP_LOG_PHRASE = "it is not asked again in this review"

#: The envelope's key for the code review summary, and for the text report.
CODE_REVIEW_KEY = "code_review"
RESPONSE_KEY = "response"

#: How the drop's line in the text report starts (``src/review/report.rs``): the model, then the count.
DROP_LINE_PREFIX = "gate dropped: %s (%d server failures: "

#: What a run-log line carries besides the run id to be the drop's entry: the level and the gate's
#: target (``GATE_LOG_TARGET`` in ``src/review/gate.rs``, followed by the header's separator).
LOG_LEVEL_NEEDLE = b" WARN "
LOG_TARGET_NEEDLE = b"magi_rs::review::gate:"

#: The product's exit code for a review that completed.
EXIT_OK = 0

#: How many findings of R24 pass as ``server failures``: every one but the
#: ``SERVER_FAILURE_LIMIT - 1`` judged (and failed) before the drop. The finding in flight when the
#: model falls says it too, because the gate judges REQ-G07 at the end of the walk (PM-P-5,
#: ``with_no_eligible_model_left_after_a_drop_the_rest_pass_as_server_failures`` in
#: ``src/review/gate.rs``).
S60_SERVER_FAILURE_FINDINGS = runs.LAST_ELIGIBLE_FINDING_COUNT - (SERVER_FAILURE_LIMIT - 1)


def _finding(texts, index, outcome, run_id, detail=""):
    """Build the finding for assertion *index* of *texts*.

    Args:
        texts: The scenario's assertion texts.
        index: Position in *texts*.
        outcome: What became of it.
        run_id: The shared run it came from.
        detail: The cause when the outcome is not ``PASS``.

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


def _all(texts, outcome, run_id, detail):
    """One finding per assertion of a scenario, all with the same outcome.

    Args:
        texts: The scenario's assertion texts.
        outcome: The outcome of every one.
        run_id: The shared run.
        detail: The cause.

    Returns:
        list: One :class:`Finding` per entry of *texts*, in order.
    """
    return [_finding(texts, index, outcome, run_id, detail) for index in range(len(texts))]


def _judge(texts, run_id, run):
    """Read *run* once and hand the summary, the text report and the run to the scenario's checks.

    Args:
        texts: :data:`S59_ASSERTIONS` or :data:`S60_ASSERTIONS`; picks the checks.
        run_id: The shared run.
        run: Its ``RunResult``, or ``None`` when the run produced no capture.

    Returns:
        list: One :class:`Finding` per entry of *texts*, in order: every one ``CANNOT_TEST`` without
        a capture, every one ``FAIL`` when the review did not exit 0 or its stdout is not JSON.

    Raises:
        HarnessError: When the run carries no scripted record: its definition is not scripted.
    """
    if run is None:
        return _all(texts, Outcome.CANNOT_TEST, run_id, "run %s produced no capture to inspect" % run_id)
    if run.scripted_requests is None:
        raise HarnessError("run %s carries no scripted record; its definition must be scripted" % run_id)
    code = run.output.exit_code
    try:
        document = run.output.json()
    except ProductOutputError as exc:
        return _all(texts, Outcome.FAIL, run_id, "exited %d; stdout is not a JSON document: %s" % (code, exc))
    if code != EXIT_OK:
        return _all(texts, Outcome.FAIL, run_id, "exited %d, expected %d" % (code, EXIT_OK))
    section = document.get(CODE_REVIEW_KEY)
    if not isinstance(section, dict):
        section = {}
    text = document.get(RESPONSE_KEY)
    if not isinstance(text, str):
        text = ""
    if texts is S59_ASSERTIONS:
        return _check_s59(section, text, run, run_id)
    return _check_s60(section, text, run, run_id)


def _check_s59(section, text, run, run_id):
    """Judge S59 over R23.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (``""`` when absent).
        run: R23's ``RunResult``.
        run_id: The shared run, for the findings.

    Returns:
        list: One :class:`Finding` per entry of :data:`S59_ASSERTIONS`, in order.
    """
    models = runs.gate_models(run.scripted_requests)
    failing = runs.DROP_FAILING_MODEL
    return [
        _verdict(S59_ASSERTIONS, 0, run_id, models.count(failing) == SERVER_FAILURE_LIMIT,
                 "%s was asked %d times, expected %d; gate requests: %s"
                 % (failing, models.count(failing), SERVER_FAILURE_LIMIT, list(models))),
        _after_the_drop(models, run_id),
        _verdict(S59_ASSERTIONS, 2, run_id, _one_drop_entry(section.get("gate_dropped"), failing),
                 "code_review.gate_dropped is not one entry for %s with %d non-empty causes: %r"
                 % (failing, SERVER_FAILURE_LIMIT, section.get("gate_dropped"))),
        _verdict(S59_ASSERTIONS, 3, run_id, _has_drop_line(text, failing),
                 "no line of the text report starts with %r" % (DROP_LINE_PREFIX % (failing, SERVER_FAILURE_LIMIT))),
        _log_finding(run, failing, run_id),
    ]


def _after_the_drop(models, run_id):
    """Judge S59.2: after the failing model's third request, it is never asked and the next model judges.

    Args:
        models: The ``model`` of each gate request, in order.
        run_id: The shared run, for the finding.

    Returns:
        Finding: ``PASS`` when the failing model was asked at least :data:`SERVER_FAILURE_LIMIT`
        times, never after its :data:`SERVER_FAILURE_LIMIT`-th request, and the keeping model was
        asked at least ``GATE_DROP_FINDING_COUNT - SERVER_FAILURE_LIMIT + 1`` times after it (the
        finding in flight at the drop plus every one left); ``FAIL`` otherwise, also with fewer
        requests to the failing model (no «after» to judge).
    """
    failing, keeping = runs.DROP_FAILING_MODEL, runs.DROP_KEEPING_MODEL
    positions = [index for index in range(len(models)) if models[index] == failing]
    if len(positions) < SERVER_FAILURE_LIMIT:
        return _finding(S59_ASSERTIONS, 1, Outcome.FAIL, run_id,
                        "%s was asked %d times, fewer than %d: there is no drop to look past; gate requests: %s"
                        % (failing, len(positions), SERVER_FAILURE_LIMIT, list(models)))
    after = models[positions[SERVER_FAILURE_LIMIT - 1] + 1:]
    expected = runs.GATE_DROP_FINDING_COUNT - SERVER_FAILURE_LIMIT + 1
    held = failing not in after and after.count(keeping) >= expected
    return _verdict(S59_ASSERTIONS, 1, run_id, held,
                    "after the drop the gate asked %s; expected no %s and at least %d %s"
                    % (list(after), failing, expected, keeping))


def _one_drop_entry(dropped, model):
    """Whether *dropped* is exactly one entry for *model* with one non-empty cause per server failure.

    Args:
        dropped: ``code_review.gate_dropped`` as published.
        model: The model that must be named.

    Returns:
        bool: ``True`` for ``[{"model": model, "causes": [c1, c2, c3]}]`` with each cause a
        non-empty string.
    """
    if not isinstance(dropped, list) or len(dropped) != 1 or not isinstance(dropped[0], dict):
        return False
    causes = dropped[0].get("causes")
    return (dropped[0].get("model") == model and isinstance(causes, list) and len(causes) == SERVER_FAILURE_LIMIT
            and all(isinstance(cause, str) and cause != "" for cause in causes))


def _has_drop_line(text, model):
    """Whether a line of the text report starts with the drop's line for *model*.

    Args:
        text: The text report.
        model: The dropped model.

    Returns:
        bool: ``True`` when some line starts with :data:`DROP_LINE_PREFIX` for *model* and
        :data:`SERVER_FAILURE_LIMIT`.
    """
    prefix = DROP_LINE_PREFIX % (model, SERVER_FAILURE_LIMIT)
    return any(line.startswith(prefix) for line in text.split("\n"))


def _log_finding(run, model, run_id):
    """Judge S59.5: exactly one run-log line is the drop's WARN entry for *model*.

    Args:
        run: R23's ``RunResult``.
        model: The dropped model.
        run_id: The shared run, for the finding.

    Returns:
        Finding: ``PASS`` with exactly one line carrying ``run=<id>``, ``WARN``, the gate's target,
        :data:`DROP_LOG_PHRASE` and *model*; ``CANNOT_TEST`` when none does and some log file could
        not be read; ``FAIL`` otherwise, also without a run id or a log directory.
    """
    published = logs.resolve_id(run.output)
    if published is None:
        return _finding(S59_ASSERTIONS, 4, Outcome.FAIL, run_id,
                        "the run published no run id, so its log lines cannot be told apart")
    if run.review_log is None:
        return _finding(S59_ASSERTIONS, 4, Outcome.FAIL, run_id,
                        "the review workspace has no %s directory, so the drop was never logged"
                        % "/".join(logs.LOG_DIR_PARTS))
    needles = (logs.run_needle(published), LOG_LEVEL_NEEDLE, LOG_TARGET_NEEDLE, DROP_LOG_PHRASE.encode("utf-8"),
               model.encode("utf-8"))
    count = len([line for data in run.review_log for line in data.split(b"\n")
                 if all(needle in line for needle in needles)])
    if count == 0 and run.review_log_unreadable:
        return _finding(S59_ASSERTIONS, 4, Outcome.CANNOT_TEST, run_id,
                        "no readable line of the run log is the drop's entry, and these files could not be read: %s"
                        % ", ".join(run.review_log_unreadable))
    return _verdict(S59_ASSERTIONS, 4, run_id, count == 1,
                    "%d lines of the run log are the WARN entry for dropping %s, expected exactly one"
                    % (count, model))


def _check_s60(section, text, run, run_id):
    """Judge S60 over R24.

    Args:
        section: The ``code_review`` summary (``{}`` when absent).
        text: The text report (unused: S60 reads the JSON only).
        run: R24's ``RunResult``.
        run_id: The shared run, for the findings.

    Returns:
        list: One :class:`Finding` per entry of :data:`S60_ASSERTIONS`, in order.
    """
    models = runs.gate_models(run.scripted_requests)
    failing = runs.DROP_FAILING_MODEL
    causes = section.get("gate_causes")
    server = causes.get(CAUSE_SERVER_FAILURES) if isinstance(causes, dict) else None
    dropped = section.get("gate_dropped")
    named = isinstance(dropped, list) and any(isinstance(entry, dict) and entry.get("model") == failing
                                              for entry in dropped)
    return [
        _verdict(S60_ASSERTIONS, 0, run_id, models.count(failing) == SERVER_FAILURE_LIMIT,
                 "%s was asked %d times, expected %d" % (failing, models.count(failing), SERVER_FAILURE_LIMIT)),
        _verdict(S60_ASSERTIONS, 1, run_id,
                 isinstance(server, int) and not isinstance(server, bool) and server == S60_SERVER_FAILURE_FINDINGS,
                 "code_review.gate_causes[%r] is %r, expected %d: %r"
                 % (CAUSE_SERVER_FAILURES, server, S60_SERVER_FAILURE_FINDINGS, causes)),
        _verdict(S60_ASSERTIONS, 2, run_id, named,
                 "code_review.gate_dropped does not name %s: %r" % (failing, dropped)),
    ]


@scenario("S59", assertions=S59_ASSERTIONS, run="R23")
def a_gate_model_failing_on_the_server_is_dropped(run):
    """Check that a gate model failing on the server is asked three times, then dropped and reported.

    Args:
        run: R23's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S59_ASSERTIONS`, in that order.
    """
    yield from _judge(S59_ASSERTIONS, "R23", run)


@scenario("S60", assertions=S60_ASSERTIONS, run="R24")
def the_last_eligible_model_dropped_leaves_the_rest_unfiltered(run):
    """Check that dropping the only gate model leaves the rest unfiltered with cause server failures.

    Args:
        run: R24's ``RunResult``, or ``None`` when the run produced no capture.

    Yields:
        Finding: One per entry of :data:`S60_ASSERTIONS`, in that order.
    """
    yield from _judge(S60_ASSERTIONS, "R24", run)
