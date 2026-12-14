# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Scenario S71: the agent's ``code-review`` tool with context and suppressions (C-S10, C-S20, REQ-C09, C11).

The principal is a script (``runs.Script.tool_call``): it asks for the ``code-review`` tool on its first
turn and answers text once the result is back, so what the tool did is read off ``tool_calls[0]`` of the
``query`` envelope and off the scripted record of every request the process sent.

* R44: the tool is called with a ``suppress`` field, which the agent may not choose (D4).
* R45: its ``context`` path leaves the workspace.
* R46: no argument beyond the path, with ``suppress_file`` in the toml; the tool applies it like the
  subcommand does.
* R45b: its ``context`` path is a file the review never sends (``.magi/magi.toml``).

Binding rule: assertion *i* of :data:`S71_ASSERTIONS` is judged with run *i* of the scenario's
``run=("R44", "R45", "R46", "R45b")``. Reordering one tuple without the other mislabels every outcome;
``test_each_assertion_is_judged_by_its_own_run`` fails on it.

A *model call* is a recorded request whose path **ends** in :data:`TRIO_PATH_SUFFIX` or
:data:`GATE_PATH_SUFFIX` (``/v1/systemone`` counts). ``query`` also probes the trio at startup
(``/api/show``, ``/api/tags``), the agent's memory may embed the turn (``/embeddings``) and the principal
itself speaks ``/chat/completions``; none of those is the review, so none counts. Every recorded request
is counted, wherever it sits in the record.

``--auto`` is passed to every run because, in the default tier, the product denies the ``code-review``
tool; with it, the tool is allowed and R46 expects ``ok == true``. It is not ``--auto`` that denies it.

This scenario lives in a module of its own on purpose. The key guard of ``test_rust_sync.py`` admits one
read of the summary per module, and here the summary is the JSON text inside the tool's ``result``, bound
to ``document``; the ``query`` envelope is bound to ``envelope``, a name the guard does not restrict.

The copies of the product's causes are pinned against ``src/review/rules.rs`` by
``smoke/tests/test_rust_sync.py`` (``ReviewRulesSyncTests``), and the summary key read here by
``ReportKeyTests``.
"""

from smoke import runs
from smoke.errors import HarnessError, ProductOutputError
from smoke.outcome import Finding, Outcome
from smoke.registry import scenario

S71_ASSERTIONS = (
    "the agent tool refuses a suppress field before any model call",
    "the agent tool refuses a context path outside the workspace before any model call",
    "the agent tool applies the toml's suppress_file like the subcommand",
    "the agent tool refuses a context path the review never sends before any model call",
)

#: The envelope's key for the tool records, and the summary's key inside the tool's result.
TOOL_CALLS_KEY = "tool_calls"
CODE_REVIEW_KEY = "code_review"

#: How a model request's path ends (the scripted backend's wire): the trio and the gate.
TRIO_PATH_SUFFIX = "/api/chat"
GATE_PATH_SUFFIX = "/systemone"

#: The field a refusal names: R44 refuses ``suppress``, R45 and R45b refuse ``context``
#: (``RULES_CONTEXT_FIELD`` and the unknown-field error in ``src/tools/code_review.rs``).
SUPPRESS_FIELD = "suppress"
RULES_CONTEXT_FIELD = "context"

#: R46's finding: the first of the scripted findings, which ``runs.RULES_A`` suppresses.
F135 = runs.SUPPRESSION_FINDINGS[0]


def _model_calls(requests):
    """The requests among *requests* that are trio or gate calls.

    Complexity: ``O(len(requests))``.

    Args:
        requests: ``ScriptedRequest`` entries.

    Returns:
        list: Those whose path ends in :data:`TRIO_PATH_SUFFIX` or :data:`GATE_PATH_SUFFIX`.
    """
    return [request for request in requests
            if request.path.endswith(TRIO_PATH_SUFFIX) or request.path.endswith(GATE_PATH_SUFFIX)]


def _finding(index, outcome, run_id, detail=""):
    """Build the finding for assertion *index* of :data:`S71_ASSERTIONS`.

    Args:
        index: Position in :data:`S71_ASSERTIONS`.
        outcome: What became of it.
        run_id: The shared run it came from.
        detail: The cause when the outcome is not ``PASS``.

    Returns:
        Finding: The finding.
    """
    return Finding(assertion=S71_ASSERTIONS[index], outcome=outcome, detail=detail, run_id=run_id)


def _first_call(run, run_id):
    """The first ``tool_calls`` record of *run*, or why there is none.

    Args:
        run: A ``RunResult`` of a scripted definition.
        run_id: Its id, for the messages.

    Returns:
        tuple: ``(record, problem)``: the record and ``""``, or ``None`` and the reason the run is
        not a valid observation (stdout not JSON, no ``tool_calls``, the tool never ran, a record that
        is not an object).

    Raises:
        HarnessError: When the run carries no scripted record.
    """
    if run.scripted_requests is None:
        raise HarnessError("run %s carries no scripted record; its definition must be scripted" % run_id)
    try:
        envelope = run.output.json()
    except ProductOutputError as exc:
        return None, "exited %d; stdout is not a JSON document: %s" % (run.output.exit_code, exc)
    calls = envelope.get(TOOL_CALLS_KEY)
    if not isinstance(calls, list) or len(calls) == 0:
        return None, ("the product ran no tool (tool_calls is %r): the principal is a script, so the tool "
                      "call it asked for was not executed" % (calls,))
    if not isinstance(calls[0], dict):
        return None, "tool_calls[0] is not an object: %r" % (calls[0],)
    return calls[0], ""


def _refusal(index, run_id, run, needles):
    """Judge one refusal: the tool refused, naming every needle, before any model call.

    Args:
        index: Position in :data:`S71_ASSERTIONS`.
        run_id: The run (``R44``, ``R45`` or ``R45b``).
        run: Its ``RunResult``, or ``None`` when it produced no capture.
        needles: The texts the refusal's ``result`` must all carry (the field and, where there is
            one, the cause).

    Returns:
        Finding: ``CANNOT_TEST`` without a capture; ``FAIL`` when the tool did not run, ran ok,
        did not name every needle or a model call was recorded; ``PASS`` otherwise.

    Raises:
        HarnessError: When the run carries no scripted record.
    """
    if run is None:
        return _finding(index, Outcome.CANNOT_TEST, run_id, "run %s produced no capture to inspect" % run_id)
    record, problem = _first_call(run, run_id)
    if record is None:
        return _finding(index, Outcome.FAIL, run_id, problem)
    result = record.get("result")
    text = result if isinstance(result, str) else ""
    problems = []
    if record.get("ok") is not False:
        problems.append("the tool call was not refused (ok is %r)" % (record.get("ok"),))
    missing = [needle for needle in needles if needle not in text]
    if missing:
        problems.append("the refusal does not name %s: %r" % (", ".join(missing), text[:200]))
    calls = _model_calls(run.scripted_requests)
    if calls:
        problems.append("%d model call(s) before the refusal: %s" % (len(calls), [c.path for c in calls]))
    return _finding(index, Outcome.FAIL if problems else Outcome.PASS, run_id, "; ".join(problems))


def _suppressed_entries(result):
    """The ``suppressed`` list of the summary inside a tool *result*.

    Args:
        result: The record's ``result``: JSON text ``{"report": ..., "code_review": {...}}`` when the
            review ran.

    Returns:
        list | None: The entries of ``code_review.suppressed`` (``[]`` when the key is absent or not a
        list), or ``None`` when *result* is not a JSON object.
    """
    if not isinstance(result, str):
        return None
    try:
        document = runs.ProductOutput(stdout=result.encode("utf-8"), stderr=b"", exit_code=0, command=[]).json()
    except ProductOutputError:
        return None
    section = document.get(CODE_REVIEW_KEY)
    if not isinstance(section, dict):
        section = {}
    suppressed = section.get("suppressed")
    return suppressed if isinstance(suppressed, list) else []


def _suppresses_f135(entry):
    """Whether *entry* is the suppression of F135 by ``runs.RULES_A``.

    Args:
        entry: One element of ``code_review.suppressed``.

    Returns:
        bool: ``True`` when its ``file`` and ``line`` are F135's and its ``suppress_file`` is
        ``runs.RULES_A``.
    """
    # ``suppress_file`` inside an entry is not a summary key, so the key guard does not see this read:
    # its sync with ``report.rs`` is indirect (the key is pinned in review_rules.py, and S71 fails if
    # the product renames it).
    return (isinstance(entry, dict) and entry.get("file") == F135.get("file")
            and entry.get("line") == F135.get("line") and entry.get("suppress_file") == runs.RULES_A)


def _check_toml_suppression(run):
    """Judge S71.3 over R46: the tool ran and its review suppressed F135 by the toml's file.

    Args:
        run: R46's ``RunResult``, or ``None``.

    Returns:
        Finding: ``CANNOT_TEST`` without a capture; ``PASS`` when ``tool_calls[0]`` is ok and
        ``code_review.suppressed`` holds F135 attributed to ``runs.RULES_A``; ``FAIL`` otherwise.

    Raises:
        HarnessError: When the run carries no scripted record.
    """
    index, run_id = 2, "R46"
    if run is None:
        return _finding(index, Outcome.CANNOT_TEST, run_id, "run %s produced no capture to inspect" % run_id)
    record, problem = _first_call(run, run_id)
    if record is None:
        return _finding(index, Outcome.FAIL, run_id, problem)
    if record.get("ok") is not True:
        return _finding(index, Outcome.FAIL, run_id,
                        "the tool call failed (ok is %r): %r" % (record.get("ok"), str(record.get("result"))[:200]))
    suppressed = _suppressed_entries(record.get("result"))
    if suppressed is None:
        return _finding(index, Outcome.FAIL, run_id, "the tool's result is not a JSON object")
    held = any(_suppresses_f135(entry) for entry in suppressed)
    return _finding(index, Outcome.PASS if held else Outcome.FAIL, run_id,
                    "" if held else "code_review.suppressed has no entry for %s:%s from %s: %r"
                    % (F135.get("file"), F135.get("line"), runs.RULES_A, suppressed))


@scenario("S71", assertions=S71_ASSERTIONS, run=("R44", "R45", "R46", "R45b"))
def the_agent_tool_takes_context_and_the_tomls_suppressions(run):
    """Check the agent tool's context and suppression handling.

    Args:
        run: ``{"R44": ..., "R45": ..., "R46": ..., "R45b": ...}``, each a ``RunResult`` or ``None``.

    Yields:
        Finding: One per entry of :data:`S71_ASSERTIONS`, in that order.

    Raises:
        HarnessError: When a run carries no scripted record.
    """
    yield _refusal(0, "R44", run.get("R44"), (SUPPRESS_FIELD,))
    yield _refusal(1, "R45", run.get("R45"), (RULES_CONTEXT_FIELD, runs.RULES_OUTSIDE_CAUSE))
    yield _check_toml_suppression(run.get("R46"))
    yield _refusal(3, "R45b", run.get("R45b"), (RULES_CONTEXT_FIELD, runs.RULES_NEVER_SENT_CAUSE))
