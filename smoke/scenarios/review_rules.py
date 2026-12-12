"""Scenarios S61-S63: the context file of a code review (U2, REQ-C01-C04, C11, C12).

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

A refusal is one definition here (:func:`_refused`): the misuse exit **and** no
model call, so a crash before the first request never reads as one.

The copy of the product's limit below is pinned against
``src/review/rules.rs`` by ``smoke/tests/test_rust_sync.py``
(``ReviewRulesSyncTests``), and the summary keys read here by
``ReportKeyTests``.
"""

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

#: Copy of MAX_CONTEXT_FILE_BYTES (B); test_rust_sync.py fails on drift.
MAX_CONTEXT_FILE_BYTES = 8192

#: The envelope's key for the code review summary.
CODE_REVIEW_KEY = "code_review"

#: The product's exit codes: a review that completed, and one refused for what the caller asked
#: (``review_error_exit`` in ``src/main.rs``; ``RulesFile`` is one of them).
EXIT_OK = 0
EXIT_MISUSE = 2

#: How a trio request's and a gate request's paths end (the scripted backend's wire).
TRIO_PATH_SUFFIX = "/api/chat"
GATE_PATH_SUFFIX = "/systemone"

#: The option that names the context file on the command line; a refusal names it.
CONTEXT_OPTION = "--context"

#: The fewest batches R25 must plan, and so the fewest trio requests: one per seat and batch.
MIN_BATCHES = runs.REVIEW_MIN_BATCHES
MIN_TRIO_REQUESTS = MIN_BATCHES * len(runs.SEATS)

#: The fewest trio requests R26 must send: a one-line token is masked, not refused (C-S2), so
#: the review reaches the trio at least once, and S62.2 is never vacuous.
MIN_MASKED_TRIO_REQUESTS = 1

#: The context file's mark in a request body, and R26's toy key.
SENTINEL = runs.CONTEXT_SENTINEL.encode("utf-8")
MASKED_KEY = runs.REVIEW_MASKED_KEY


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
        texts: :data:`S61_ASSERTIONS`, :data:`S62_ASSERTIONS` or :data:`S63_ASSERTIONS`.
        run: R25's or R28's ``RunResult``, or ``{"R26": ..., "R27": ...}`` for S62; ``None``
            (or a ``None`` entry) when a run produced no capture.

    Returns:
        list: One :class:`Finding` per entry of *texts*, in order.

    Raises:
        HarnessError: When a run carries no scripted record.
    """
    if texts is S61_ASSERTIONS:
        return _check_s61(run)
    if texts is S62_ASSERTIONS:
        return _check_s62(run)
    return _check_s63(run)


def _check_s61(run):
    """Judge S61 over R25.

    Args:
        run: R25's ``RunResult``, or ``None``.

    Returns:
        list: One :class:`Finding` per entry of :data:`S61_ASSERTIONS`, in order: every one
        ``CANNOT_TEST`` without a capture, every one ``FAIL`` when the review did not exit 0 or
        its stdout is not JSON.

    Raises:
        HarnessError: When R25 carries no scripted record.
    """
    texts, run_id = S61_ASSERTIONS, "R25"
    if run is None:
        return _no_capture(texts, range(len(texts)), run_id)
    requests = _requests(run, run_id)
    code = run.output.exit_code
    try:
        document = run.output.json()
    except ProductOutputError as exc:
        return [_finding(texts, index, Outcome.FAIL, run_id,
                         "exited %d; stdout is not a JSON document: %s" % (code, exc)) for index in range(len(texts))]
    if code != EXIT_OK:
        return [_finding(texts, index, Outcome.FAIL, run_id, "exited %d, expected %d" % (code, EXIT_OK))
                for index in range(len(texts))]
    section = document.get(CODE_REVIEW_KEY)
    if not isinstance(section, dict):
        section = {}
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
        _verdict(texts, 2, run_id, section.get("context_file") == runs.CONTEXT_PATH,
                 "code_review.context_file is %r, expected %r" % (section.get("context_file"), runs.CONTEXT_PATH)),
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
        findings.append(_verdict(texts, 3, "R27", CONTEXT_OPTION.encode("utf-8") in refused.output.stderr,
                                 "stderr does not name %s" % CONTEXT_OPTION))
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
