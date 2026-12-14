# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""A loopback backend that answers every wire a code review speaks from a fixed script.

The other stand-ins either refuse everything (the counter, the error backend)
or forward to a real backend (the relay), so a scenario that needs a mage to
vote ``reject`` or a gate model to fail three times in a row had nothing to ask.
:class:`ScriptedBackend` answers each wire the product speaks, from a
:class:`Script` the scenario writes, and keeps every request it was sent:

* ``POST …/api/chat`` -- a trio seat (magi-core's ``OllamaProvider``, native
  wire, ``stream: false``): the seat's :class:`MageReply` between the verdict
  markers. The seat is the one whose :data:`SEAT_MARKER` the only ``system``
  message carries exactly once.
* ``POST /api/show`` and ``GET /api/tags`` -- the capability probe: a measured
  window of :data:`SCRIPTED_WINDOW_TOKENS` and no digest.
* ``POST …/embeddings`` -- the embedder: one vector of the configured
  dimension per input.
* ``POST …/systemone`` -- the code review's gate: the scripted action of the
  requested model (:class:`GateModel`).
* ``POST …/chat/completions`` -- the principal agent (SSE): the scripted
  :class:`ToolCall` on its first turn, plain text once a tool result is back.

Anything else is answered 404, and recorded like the rest.

Imports only :mod:`smoke.runs.loopback`. Scenarios never import it; they reach
these names through the :mod:`smoke.runs` facade.
"""

import dataclasses
import json
import math
import threading

from smoke.errors import HarnessError
from smoke.runs.loopback import (ERROR_BACKEND_TIMEOUT_S, MODEL_COUNTER_CHUNK_BYTES,
                                 PROBE_PATHS, RELAY_MAX_BODY_BYTES, _BoundedThreadingServer, _declared_body_length,
                                 _drain_backlog, _RecordingHandler)

#: Requests the scripted backend keeps. It answers a whole review, not the three probes the model
#: counter's :data:`~smoke.runs.loopback.MODEL_COUNTER_MAX_RECORDED` (64) is sized for: R25 measured
#: 98 in SMOKE #1 of 0.28.0 (16 ``/api/show`` and 16 ``/api/tags`` for the eight pool models, 48
#: ``/embeddings`` for the documentation index, 18 ``/api/chat`` for six batches). 256 leaves
#: room past that; a product that loops still overflows it and the run is a harness failure.
SCRIPTED_MAX_RECORDED = 256

#: The trio's seats, in the order magi-core names them.
SEATS = ("melchior", "balthasar", "caspar")

#: The window ``/api/show`` reports, in tokens. Small on purpose: the review sizes its batches from
#: it, so a scenario's few files already fill more than one batch.
SCRIPTED_WINDOW_TOKENS = 32768

#: What a gate model of the script does: fail with an HTTP 500, lean to ``real_defect`` with low
#: confidence, or keep the finding with high confidence.
SCRIPTED_GATE_FAIL, SCRIPTED_GATE_LEAN, SCRIPTED_GATE_KEEP = "fail", "lean", "keep"

#: The line that picks a seat: the example verdict every magi-core seat prompt carries once
#: (``src/prompts_md/<seat>.md``, pinned by ``ScriptedSeatMarkerTests``).
SEAT_MARKER = '"agent": "%s"'

#: The verdicts magi-core accepts. A script with any other is the script's defect, refused before
#: any run, never a FAIL of the product.
SCRIPTED_VERDICTS = ("approve", "reject", "conditional")

#: The gate actions a :class:`GateModel` may name.
SCRIPTED_GATE_ACTIONS = (SCRIPTED_GATE_FAIL, SCRIPTED_GATE_LEAN, SCRIPTED_GATE_KEEP)

#: The probabilities a ``lean`` and a ``keep`` model answer, summing to 1 as System One requires.
SCRIPTED_GATE_PROBABILITIES = {
    SCRIPTED_GATE_LEAN: {"real_defect": 0.6, "false_positive": 0.4},
    SCRIPTED_GATE_KEEP: {"real_defect": 0.99, "false_positive": 0.01},
}

#: The option every answering gate model chooses.
SCRIPTED_GATE_CHOICE = "real_defect"

#: The name of the gate's one question (``GATE_QUESTION_NAME``, ``src/review/gate.rs``).
GATE_QUESTION_NAME = "gate"

#: The confidence every scripted mage reports; any value in [0, 1] passes magi-core's validation.
SCRIPTED_CONFIDENCE = 0.9

#: The text of a mage's ``summary``, ``reasoning`` and ``recommendation``, and of the principal's
#: answer once a tool result is back.
SCRIPTED_TEXT = "done"

#: The markers magi-core reads a verdict between, each on a line of its own.
VERDICT_OPEN, VERDICT_CLOSE = "<MAGI_VERDICT>", "</MAGI_VERDICT>"

#: The id of the principal's scripted tool call.
SCRIPTED_TOOL_CALL_ID = "call_scripted"

#: What :meth:`ScriptedBackend.gate_models` reports for a gate request with no readable ``model``.
NO_MODEL = "<no model>"

#: The path endings each wire is recognised by.
CHAT_SUFFIX, EMBEDDINGS_SUFFIX, SYSTEMONE_SUFFIX, COMPLETIONS_SUFFIX = (
    "/api/chat", "/embeddings", "/systemone", "/chat/completions")

#: The probe's two paths (:data:`PROBE_PATHS`), by request.
SHOW_PATH, TAGS_PATH = "/api/show", "/api/tags"


@dataclasses.dataclass(frozen=True)
class MageReply:
    """What one seat answers.

    Attributes:
        verdict: One of :data:`SCRIPTED_VERDICTS`.
        findings: The finding dicts the verdict carries, as magi-core reads them.
    """

    verdict: str
    findings: tuple = ()


@dataclasses.dataclass(frozen=True)
class GateModel:
    """One model of the gate's chain.

    Attributes:
        name: The model name the gate sends.
        action: One of :data:`SCRIPTED_GATE_ACTIONS`.
        min_confidence: The threshold written to the toml; ``None`` leaves it out.
    """

    name: str
    action: str
    min_confidence: float | None = None


@dataclasses.dataclass(frozen=True)
class ToolCall:
    """What the scripted principal asks for on its first turn.

    Attributes:
        name: The tool's name.
        arguments: Its arguments as JSON text, sent verbatim.
    """

    name: str
    arguments: str


@dataclasses.dataclass(frozen=True)
class Script:
    """Everything a :class:`ScriptedBackend` answers.

    Attributes:
        mages: ``(seat, MageReply)`` pairs, one for every seat of :data:`SEATS`.
        gate_chain: The gate's :class:`GateModel` entries, in chain order.
        tool_call: What the principal calls first; ``None`` answers text at once.
        toml_keys: ``(key, value)`` pairs set in ``[code_review]``.
    """

    mages: tuple
    gate_chain: tuple = ()
    tool_call: ToolCall | None = None
    toml_keys: tuple = ()


@dataclasses.dataclass(frozen=True)
class ScriptedRequest:
    """One request the backend received.

    Attributes:
        method: Its method, or the unparsed marker of :data:`UNPARSED_REQUEST`.
        path: Its path, without the query.
        body: Its body as received (empty when it had none or could not be read).
    """

    method: str
    path: str
    body: bytes


def model_calls(requests) -> tuple:
    """The requests that are not the capability probe.

    Args:
        requests: :class:`ScriptedRequest` entries, as :meth:`ScriptedBackend.requests` returns them.

    Returns:
        tuple: Those whose path is not in :data:`PROBE_PATHS`, in order.
    """
    return tuple(request for request in requests if request.path not in PROBE_PATHS)


def gate_models(requests) -> tuple:
    """The ``model`` of each gate request among *requests*, in order.

    Args:
        requests: :class:`ScriptedRequest` entries, as :meth:`ScriptedBackend.requests` returns
            them or as a scripted run's result carries them.

    Returns:
        tuple[str, ...]: One entry per ``/systemone`` request; :data:`NO_MODEL` when its body
        names none.

    Example:
        >>> gate_models((ScriptedRequest("POST", "/v1/systemone", b'{"model": "gate-a"}'),
        ...              ScriptedRequest("POST", "/api/chat", b"{}")))
        ('gate-a',)
    """
    names = []
    for request in requests:
        if request.path.endswith(SYSTEMONE_SUFFIX):
            decoded = _load(request.body)
            name = decoded.get("model") if decoded is not None else None
            names.append(name if isinstance(name, str) else NO_MODEL)
    return tuple(names)


def _json(value) -> bytes:
    """Encode *value* as a JSON body.

    Args:
        value: Any JSON-serialisable value.

    Returns:
        bytes: Its UTF-8 JSON text.
    """
    return json.dumps(value).encode("utf-8")


def _load(body: bytes):
    """Decode a JSON request body, or ``None`` when it is not a JSON object.

    Args:
        body: The raw body.

    Returns:
        dict | None: The decoded object.
    """
    try:
        value = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


class _Responder:
    """Turns one request into the scripted answer: the wire half of :class:`ScriptedBackend`.

    Every method is O(1) in the script and O(bytes) in the request body.
    """

    #: The content types of a JSON answer and of the principal's event stream.
    JSON_TYPE, SSE_TYPE = "application/json", "text/event-stream"

    def __init__(self, script: Script, embedding_dim: int) -> None:
        """Keep the script, already validated by :class:`ScriptedBackend`.

        Args:
            script: The validated script.
            embedding_dim: The embedder's dimension, at least 1.
        """
        self._mages = dict(script.mages)
        self._gate = {model.name: model for model in script.gate_chain}
        self._tool_call = script.tool_call
        self._vector = [1.0 / math.sqrt(embedding_dim)] * embedding_dim

    def answer(self, path: str, body: bytes) -> tuple[int, str, bytes]:
        """The scripted answer to a request for *path* carrying *body*.

        Args:
            path: The request's path, without the query.
            body: Its body.

        Returns:
            tuple: ``(status, content type, body)``.
        """
        if path == SHOW_PATH:
            return 200, self.JSON_TYPE, _json({"model_info": {"scripted.context_length": SCRIPTED_WINDOW_TOKENS}})
        if path == TAGS_PATH:
            return 200, self.JSON_TYPE, _json({"models": []})
        if path.endswith(CHAT_SUFFIX):
            return self._mage(_load(body))
        if path.endswith(COMPLETIONS_SUFFIX):
            return self._principal(_load(body))
        if path.endswith(EMBEDDINGS_SUFFIX):
            return self._embeddings(_load(body))
        if path.endswith(SYSTEMONE_SUFFIX):
            return self._gate_answer(_load(body))
        return 404, self.JSON_TYPE, _json({"error": "no scripted answer for this path"})

    def _mage(self, request) -> tuple[int, str, bytes]:
        """A seat's verdict, or 500 when no single seat is named.

        Args:
            request: The decoded ``/api/chat`` body, or ``None``.

        Returns:
            tuple: ``(status, content type, body)``.
        """
        seat = self._seat(request)
        if seat is None:
            return 500, self.JSON_TYPE, _json({"error": "no single seat marker in the only system message"})
        reply = self._mages[seat]
        verdict = {"agent": seat, "verdict": reply.verdict, "confidence": SCRIPTED_CONFIDENCE,
                   "summary": SCRIPTED_TEXT, "reasoning": SCRIPTED_TEXT, "findings": list(reply.findings),
                   "recommendation": SCRIPTED_TEXT}
        content = "%s\n%s\n%s" % (VERDICT_OPEN, json.dumps(verdict), VERDICT_CLOSE)
        return 200, self.JSON_TYPE, _json({"message": {"role": "assistant", "content": content}, "done": True,
                                           "done_reason": "stop", "eval_count": 1, "prompt_eval_count": 1})

    @staticmethod
    def _seat(request) -> str | None:
        """The seat the request's only ``system`` message names exactly once.

        Args:
            request: The decoded ``/api/chat`` body, or ``None``.

        Returns:
            str | None: The seat, or ``None`` with no system message, more than one, or a count of
            seat markers other than one; ``user`` messages are never read.
        """
        messages = request.get("messages") if request is not None else None
        if not isinstance(messages, list):
            return None
        systems = [m for m in messages if isinstance(m, dict) and m.get("role") == "system"]
        if len(systems) != 1 or not isinstance(systems[0].get("content"), str):
            return None
        content = systems[0]["content"]
        # MAGI FIX (S6 A loop3): counted per seat, so a marker repeated many times builds no list.
        counts = {seat: content.count(SEAT_MARKER % seat) for seat in SEATS}
        if sum(counts.values()) != 1:
            return None
        return next(seat for seat, count in counts.items() if count)

    def _principal(self, request) -> tuple[int, str, bytes]:
        """The principal's SSE turn: the scripted tool call first, text once a tool result is back.

        Args:
            request: The decoded ``/chat/completions`` body, or ``None``.

        Returns:
            tuple: ``(status, content type, body)``.
        """
        if request is None:
            return 400, self.JSON_TYPE, _json({"error": "the request body is not a JSON object"})
        messages = request.get("messages")
        answered = isinstance(messages, list) and any(
            isinstance(m, dict) and m.get("role") == "tool" for m in messages)
        if self._tool_call is not None and not answered:
            call = {"index": 0, "id": SCRIPTED_TOOL_CALL_ID, "type": "function",
                    "function": {"name": self._tool_call.name, "arguments": self._tool_call.arguments}}
            delta, finish = {"tool_calls": [call]}, "tool_calls"
        else:
            delta, finish = {"role": "assistant", "content": SCRIPTED_TEXT}, "stop"
        frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
        stream = "".join("data: %s\n\n" % json.dumps(frame) for frame in frames) + "data: [DONE]\n\n"
        return 200, self.SSE_TYPE, stream.encode("utf-8")

    def _embeddings(self, request) -> tuple[int, str, bytes]:
        """One vector of the configured dimension per input.

        Args:
            request: The decoded ``/embeddings`` body, or ``None``.

        Returns:
            tuple: ``(status, content type, body)``.
        """
        inputs = request.get("input") if request is not None else None
        if isinstance(inputs, str):
            inputs = [inputs]
        if not isinstance(inputs, list):
            return 400, self.JSON_TYPE, _json({"error": "no input list"})
        data = [{"object": "embedding", "embedding": self._vector, "index": i} for i in range(len(inputs))]
        return 200, self.JSON_TYPE, _json({"object": "list", "data": data})

    def _gate_answer(self, request) -> tuple[int, str, bytes]:
        """The requested gate model's scripted action; 404 for a model the script does not name.

        Args:
            request: The decoded ``/systemone`` body, or ``None``.

        Returns:
            tuple: ``(status, content type, body)``.
        """
        name = request.get("model") if request is not None else None
        model = self._gate.get(name) if isinstance(name, str) else None
        if model is None:
            return 404, self.JSON_TYPE, _json({"error": "model not found"})
        if model.action == SCRIPTED_GATE_FAIL:
            return 500, self.JSON_TYPE, _json({"error": "scripted server failure"})
        answer = {"type": "choice", "choice": SCRIPTED_GATE_CHOICE,
                  "probabilities": dict(SCRIPTED_GATE_PROBABILITIES[model.action])}
        return 200, self.JSON_TYPE, _json({"model": model.name, "answers": {GATE_QUESTION_NAME: answer}})


class _ScriptedHandler(_RecordingHandler):
    """Records each request with its body, then answers it from the script.

    The request line is held when it is read (:meth:`_record`) and kept with
    whatever part of its body arrived, before any answer: a body that stalls,
    is reset or ends short is kept with the bytes read so far. A request that
    never reaches :meth:`_answer` (its line or headers unparsed or cut short)
    is kept with an empty body. Every request that carried a byte is recorded
    exactly once.
    """

    #: Bounds each read, so a stuck client cannot hold the server's shutdown open.
    timeout = ERROR_BACKEND_TIMEOUT_S

    def handle_one_request(self) -> None:
        """Read, record and answer one request; keep one that was never answered."""
        self._pending = None
        super().handle_one_request()
        if self._pending is not None:
            self.server.scripted._keep(*self._pending, b"")
            self._pending = None

    def _record(self, key: tuple[str, str]) -> None:
        """Hold *key* until its body is read.

        Args:
            key: The request's ``(method, path)``.
        """
        self._pending = key

    def _read_body(self, declared: int) -> tuple[bytes, bool]:
        """Read up to *declared* body bytes, keeping what arrived even when the read fails.

        Args:
            declared: The body's ``Content-Length``.

        Returns:
            tuple[bytes, bool]: The bytes read, and whether the read stopped on an error (a
            timeout or a reset) rather than at the declared length or the end of the stream.
        """
        chunks, received = [], 0
        try:
            while received < declared:
                chunk = self.rfile.read1(min(MODEL_COUNTER_CHUNK_BYTES, declared - received))
                if not chunk:
                    break
                chunks.append(chunk)
                received += len(chunk)
        except OSError:
            return b"".join(chunks), True
        return b"".join(chunks), False

    def _answer(self) -> None:
        """Read the body, keep the request, and send the scripted answer.

        The request is kept before anything is answered, with whatever part of its body arrived:
        a body that stalls past :attr:`timeout`, is reset, or ends short is kept with the bytes
        read so far, and only the answer is skipped (nobody is left to read it) or is a 400.
        """
        method, path = self._pending
        self._pending = None
        self.close_connection = True
        declared = _declared_body_length(self.headers)
        usable = (declared is not None and declared <= RELAY_MAX_BODY_BYTES
                  and not self.headers.get("Transfer-Encoding"))
        body, failed = self._read_body(declared) if usable else (b"", False)
        self.server.scripted._keep(method, path, body)
        if failed:
            return
        try:
            if not usable or len(body) != declared:
                status, kind, payload = 400, _Responder.JSON_TYPE, _json({"error": "unreadable body"})
            else:
                status, kind, payload = self.server.scripted._responder.answer(path, body)
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(payload)
        except OSError:
            # The client hung up while being answered: the request is already kept.
            pass

    def log_message(self, fmt: str, *args) -> None:
        """Swallow the access log, as the other stand-ins do.

        Args:
            fmt: The format string the base class passes.
            *args: Its arguments.
        """


class ScriptedBackend:
    """A loopback server answering every wire of a code review from a :class:`Script`.

    A context manager: the server runs inside ``with``, on a thread of its own
    with bounded handler threads; leaving the block stops it, serves what was
    still waiting to be accepted, and joins every thread, so :meth:`requests`
    read afterwards is complete.

    Example:
        >>> mages = tuple((seat, MageReply("approve")) for seat in SEATS)
        >>> with ScriptedBackend(Script(mages), 4) as backend:
        ...     backend.url.startswith("http://127.0.0.1:")
        True
        >>> backend.requests()
        ()
    """

    def __init__(self, script: Script, embedding_dim: int) -> None:
        """Validate *script* and prepare the server (not started yet).

        Args:
            script: What to answer.
            embedding_dim: The embedder's vector dimension (``[embedding].dim``).

        Raises:
            HarnessError: When a seat is missing or repeated, a verdict is not one of
                :data:`SCRIPTED_VERDICTS`, a gate action is not one of
                :data:`SCRIPTED_GATE_ACTIONS`, a gate model is named twice, or *embedding_dim* is not an
                integer of at least 1.
        """
        seats = [seat for seat, _ in script.mages]
        if sorted(seats) != sorted(SEATS):
            raise HarnessError("a script names every seat once (%s), not %r" % (", ".join(SEATS), seats))
        for seat, reply in script.mages:
            if reply.verdict not in SCRIPTED_VERDICTS:
                raise HarnessError("the scripted verdict of %s is %r, not one of %s"
                                   % (seat, reply.verdict, ", ".join(SCRIPTED_VERDICTS)))
        named = set()
        for model in script.gate_chain:
            if model.action not in SCRIPTED_GATE_ACTIONS:
                raise HarnessError("gate model %r has action %r, not one of %s"
                                   % (model.name, model.action, ", ".join(SCRIPTED_GATE_ACTIONS)))
            # MAGI FIX (S6 A loop1): the responder keys the chain by name, so a repeated name
            # silently replaced the earlier entry's action.
            if model.name in named:
                raise HarnessError("gate model %r is named twice in the chain" % (model.name,))
            named.add(model.name)
        if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim < 1:
            raise HarnessError("the embedding dimension must be an integer of at least 1, not %r" % (embedding_dim,))
        self._responder = _Responder(script, embedding_dim)
        self._lock = threading.Lock()
        self._kept: list[ScriptedRequest] = []
        self._overflowed = False
        self._server = None
        self._thread = None
        self.url = None

    def __enter__(self) -> "ScriptedBackend":
        """Start the server on an ephemeral loopback port.

        Returns:
            ScriptedBackend: This backend, with :attr:`url` set to ``http://127.0.0.1:<port>/v1``.

        Raises:
            OSError: When the port cannot be bound.
        """
        server = _BoundedThreadingServer(("127.0.0.1", 0), _ScriptedHandler)
        # Joined on close, so the record is complete when the block ends; the handlers' per-read
        # timeout bounds the join.
        server.daemon_threads = False
        server.scripted = self
        self._server = server
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)
        self._thread.start()
        self.url = "http://127.0.0.1:%d/v1" % server.server_address[1]
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        """Stop the server, serve what was waiting, and join every thread.

        Args:
            exc_type: The exception type leaving the block, if any.
            exc: The exception, if any.
            traceback: Its traceback, if any.

        Raises:
            HarnessError: When the serving thread outlived the shutdown (only when no other
                exception is leaving the block).
        """
        server, thread = self._server, self._thread
        if server is None:
            return
        server.shutdown()
        _drain_backlog(server)
        server.server_close()
        thread.join(timeout=ERROR_BACKEND_TIMEOUT_S)
        self._server = None
        if thread.is_alive() and exc_type is None:
            raise HarnessError("the scripted backend's serving thread outlived its shutdown")

    def _keep(self, method: str, path: str, body: bytes) -> None:
        """Keep one request, or mark the record overflowed past :data:`SCRIPTED_MAX_RECORDED`.

        Args:
            method: The request's method.
            path: Its path, without the query.
            body: Its body.
        """
        with self._lock:
            if len(self._kept) < SCRIPTED_MAX_RECORDED:
                self._kept.append(ScriptedRequest(method, path, body))
            else:
                self._overflowed = True

    def requests(self) -> tuple:
        """Every request received, in the order its body was read.

        Returns:
            tuple[ScriptedRequest, ...]: The record.

        Raises:
            HarnessError: When more than :data:`SCRIPTED_MAX_RECORDED` arrived: the record is
                incomplete and the scenario's script outgrew the cap.
        """
        with self._lock:
            if self._overflowed:
                raise HarnessError("the scripted backend received more than %d requests; raise the cap or "
                                   "split the scenario" % SCRIPTED_MAX_RECORDED)
            return tuple(self._kept)

    def gate_models(self) -> tuple:
        """The ``model`` of each gate request, in order.

        Returns:
            tuple[str, ...]: One entry per ``/systemone`` request; :data:`NO_MODEL` when its body
            names none.

        Raises:
            HarnessError: When the record overflowed (:meth:`requests`).
        """
        return gate_models(self.requests())
