# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Loopback HTTP servers a run points the product at.

An error backend that answers every request with a fixed status, a counter
that records what reached it and refuses it, and a recording relay that
forwards to the real backend while keeping the bodies it saw: each is a
bounded, threaded server on ``127.0.0.1`` whose record a scenario can judge.
The filters at the end split recorded bodies by the endpoint they went to.

Imports no other submodule of :mod:`smoke.runs`. Scenarios never import it;
they reach these names through the :mod:`smoke.runs` facade.
"""

import contextlib
import http.client
import http.server
import json
import selectors
import socket
import threading
import time
import urllib.parse

from smoke.binary import LOOPBACK_HOSTS, NO_PROXY_VARIABLE
from smoke.errors import HarnessError


#: The token standing for the endpoint R6 fails against. It is resolved when
#: the run executes and never written into the table: a fixed URL is a promise
#: about whichever machine the harness happens to run on, and two versions of
#: that promise have already been measured false here.
#:
#: It replaced ``http://127.0.0.1:9/v1``, chosen as "the discard service,
#: reserved and unused". Where that service is actually RUNNING -- Windows
#: ships it and this repository measured it live -- the connection is accepted
#: and never answered, so R6 hung past its ceiling, was killed with no output,
#: and S10 reported CANNOT_TEST over three assertions it never got to search.
#: An ephemeral port bound and released fails the same way here: the machine
#: drops the packet rather than refusing it. And bounding the run with the
#: product's own ``--timeout`` finishes but carries neither the credential nor
#: the endpoint into the output, so all three assertions would pass over
#: nothing.
ERROR_BACKEND_TOKEN = "<error-backend>"

#: What the product substitutes from the vault into an authenticated URL.
#: Literals, because they are the product's own spelling and it refuses a
#: base_url that carries anything else.
USER_PLACEHOLDER = "[user]"
PASSWORD_PLACEHOLDER = "[password]"

#: The account name the placeholders resolve to. Only the PASSWORD is the
#: planted secret; the user half is ordinary and carries no marker.
BACKEND_USER = "smoke-probe"

#: What the local endpoint answers. 401 is what a real provider returns for a
#: credential it rejects, which is the path the redaction defect lived on.
ERROR_BACKEND_STATUS = 401

#: How long the handler waits on a request before giving up on reading it.
ERROR_BACKEND_TIMEOUT_S = 5.0


#: The most digits of a Content-Length :func:`_drain_body` converts: every
#: length a 64-bit size can hold, and far below the integer-conversion limit.
MAX_CONTENT_LENGTH_DIGITS = 19


def _declared_body_length(headers) -> int | None:
    """The request's ``Content-Length`` as a non-negative integer, or ``None`` when it is unusable.

    An absent header is a length of 0. Anything other than ASCII digits, or
    more than :data:`MAX_CONTENT_LENGTH_DIGITS` of them, is unusable: a value
    past Python's integer-conversion limit would raise instead of answering.
    Every loopback handler reads the length through here.

    Args:
        headers: The request's headers.

    Returns:
        int | None: The declared length, or ``None``.

    Example:
        >>> _declared_body_length({"Content-Length": " 12 "}), _declared_body_length({})
        (12, 0)
        >>> _declared_body_length({"Content-Length": "-1"}) is None
        True
    """
    declared = (headers.get("Content-Length") or "0").strip()
    if declared.isascii() and declared.isdigit() and len(declared) <= MAX_CONTENT_LENGTH_DIGITS:
        return int(declared)
    return None


def _drain_body(rfile, headers) -> None:
    """Read and discard a request body, never holding more than one chunk.

    MAGI FIX (S6 loop 28): the error backend read ``int(Content-Length)``
    bytes in one call, so a non-numeric value raised in the handler (the
    product got no answer), a negative one read to the end of the stream,
    and a huge one asked the reader for that many bytes at once. The length
    is read as a non-negative integer, anything else counting as no body,
    and the body is read :data:`MODEL_COUNTER_CHUNK_BYTES` at a time until it
    is spent or the client stops sending. Both loopback handlers drain
    through here.

    Args:
        rfile: The request's input stream.
        headers: Its headers.

    Raises:
        OSError: When a read fails or times out.
    """
    # MAGI FIX (S6 loop 29): a decimal length past Python's integer-conversion
    # limit (4300 digits) raised ValueError, which neither handler catches, so
    # the request got a traceback instead of an answer (F1a1b-melchior,
    # F1a1b-caspar). A length longer than MAX_CONTENT_LENGTH_DIGITS counts as
    # no body like any other unusable value; both stand-ins answer HTTP/1.0
    # and close, so an undrained body never reaches a later request.
    declared = _declared_body_length(headers)
    left = declared if declared is not None else 0
    while left > 0:
        chunk = rfile.read(min(MODEL_COUNTER_CHUNK_BYTES, left))
        if not chunk:
            return
        left -= len(chunk)


class _RecordingHandler(http.server.BaseHTTPRequestHandler):
    """Reads one request, records it whatever its shape, and hands it to :meth:`_answer`.

    The loopback stand-ins share this: every connection that carries a byte
    leaves exactly one record in the server's ``log`` (a :class:`RequestLog`,
    or ``None`` to record nothing), by method and path when the request line
    parsed and as :data:`UNPARSED_REQUEST` when it did not, and every method is
    answered alike. A subclass implements :meth:`_answer`, which must catch
    the ``OSError`` of a client that hung up.
    """

    def handle_one_request(self) -> None:
        """Read one request, record it whatever its shape, and answer it.

        MAGI FIX (S6 loop 28): the request was recorded from the ``do_*``
        methods, so a method the handler does not implement (``OPTIONS``,
        ``TRACE``, an unknown verb) got the base class's 501, and a malformed
        or over-long request line its 400 or 414, all unrecorded: a refusal
        run whose product sent one passed (F1a1-melchior). MAGI FIX (F1a1b):
        the error backend kept that old shape; both stand-ins read requests
        here now.
        """
        try:
            carried = self.rfile.peek(1)[:1]
        except OSError:
            carried = b""
        if not carried:
            self.close_connection = True
            return
        self.command = self.path = None
        try:
            self.raw_requestline = self.rfile.readline(MAX_REQUEST_LINE_BYTES + 1)
        except OSError:
            self._record(UNPARSED_REQUEST)
            self.close_connection = True
            return
        parsed = False
        try:
            if len(self.raw_requestline) <= MAX_REQUEST_LINE_BYTES:
                parsed = self.parse_request()
        except OSError:
            parsed = False
        finally:
            self._record(self._parsed_key())
        if not parsed:
            self.close_connection = True
            return
        self._answer()
        try:
            self.wfile.flush()
        except OSError:
            self.close_connection = True

    def _record(self, key: tuple[str, str]) -> None:
        """Record *key* in the server's log, when it has one.

        Args:
            key: The ``(method, path)`` pair :meth:`RequestLog.record` takes.
        """
        log = getattr(self.server, "log", None)
        if log is not None:
            log.record(*key)

    def _parsed_key(self) -> tuple[str, str]:
        """The ``(method, path)`` of the request just parsed, or :data:`UNPARSED_REQUEST`.

        ``parse_request`` sets the method and the path together, so a method
        means the path is this request's. The path is kept without its query,
        and a path that does not split as a URL is kept as unparsed rather
        than raw: the authority of an absolute-form target may hold a
        credential.

        Returns:
            tuple[str, str]: What :meth:`RequestLog.record` takes.
        """
        if not self.command or self.path is None:
            return UNPARSED_REQUEST
        try:
            return self.command, urllib.parse.urlsplit(self.path).path
        except ValueError:
            return self.command, UNPARSED_REQUEST[1]

    def _answer(self) -> None:
        """Answer the request just recorded.

        Raises:
            NotImplementedError: Always; each stand-in answers its own way.
        """
        raise NotImplementedError


class _ConnectionDeadline:
    """Arms a total deadline per connection, for a handler whose server joins its threads.

    MAGI FIX (S6 A loop1): the per-read :attr:`timeout` does not bound a client that sends a
    byte at a time; after :data:`MODEL_COUNTER_CONNECTION_DEADLINE_S` the socket is shut down,
    which ends any read in progress, so a join on close is bounded.
    """

    def setup(self) -> None:
        """Open the connection's streams and arm its total deadline."""
        super().setup()
        self._deadline = threading.Timer(MODEL_COUNTER_CONNECTION_DEADLINE_S, self._cut)
        self._deadline.daemon = True
        self._deadline.start()

    def _cut(self) -> None:
        """Shut the connection down once its deadline passes."""
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # already closed by the client or by finish()

    def finish(self) -> None:
        """Disarm the deadline, then close the connection's streams."""
        self._deadline.cancel()
        super().finish()


class _EchoingHandler(_ConnectionDeadline, _RecordingHandler):
    """Answers every request with an error that repeats what it was sent.

    Echoing the Authorization header is the whole point rather than a
    convenience: it PLANTS the credential on the product's error path, which
    is where the redaction defect this repository already fixed once actually
    lived. A backend that answered 401 with an empty body would only show that
    the product invents no leak; this one shows it does not repeat one it was
    handed.
    """

    #: Bounds a request that stops mid-headers, so a stuck client cannot hold
    #: the run open past its ceiling.
    timeout = ERROR_BACKEND_TIMEOUT_S

    def _answer(self) -> None:
        """Drain the request's body and answer it :data:`ERROR_BACKEND_STATUS`, echoing it."""
        try:
            _drain_body(self.rfile, self.headers)
            body = json.dumps({
                "error": {
                    "message": "unauthorized",
                    "authorization": self.headers.get("Authorization", ""),
                    "url": self.path,
                }
            }).encode("utf-8")
            self.send_response(ERROR_BACKEND_STATUS)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except OSError:
            # The client stopped mid-body or hung up: nobody is left to answer.
            self.close_connection = True

    def log_message(self, fmt: str, *args) -> None:
        """Swallow the access log.

        The default writes every request to stderr, and the request line
        carries whatever the product put in the URL. That is the harness
        printing a credential the scenario is about to search for.

        Args:
            fmt: The format string the base class passes.
            *args: Its arguments.
        """


#: The most connections a loopback stand-in serves on threads of their own at
#: once. A run talks to it over a handful; past this, a connection is served
#: on the accepting thread (:class:`BoundedThreadsMixIn`).
MAX_LOOPBACK_HANDLER_THREADS = 32


class BoundedThreadsMixIn:
    """Mixed in before a ``socketserver.ThreadingMixIn`` server: never more than a fixed number of handler threads.

    MAGI FIX (S6 loop 29): a threading server starts a thread per
    connection, and each lives until its deadline, so a product that opened
    connections faster than they closed grew the harness's thread count
    without bound (F1a1b-caspar). Up to :data:`MAX_LOOPBACK_HANDLER_THREADS`
    connections run on threads; past that, a connection is served on the
    accepting thread itself, so accepting slows down while every request is
    still answered and, by the counter, recorded. A connection's own deadline
    (the handlers' ``timeout``, the counter's total deadline, a silent
    listener's release) bounds how long one served inline holds the
    accepting thread.

    Example:
        >>> server = _BoundedThreadingServer(("127.0.0.1", 0), _EchoingHandler)
        >>> server._slots.acquire(blocking=False)
        True
        >>> server.server_close()
    """

    def __init__(self, *args, **kwargs) -> None:
        """Build the server, with :data:`MAX_LOOPBACK_HANDLER_THREADS` read now.

        Args:
            *args: The server's own positional arguments.
            **kwargs: Its keyword arguments.

        Raises:
            OSError: When the server's address cannot be bound.
        """
        super().__init__(*args, **kwargs)
        self._slots = threading.BoundedSemaphore(MAX_LOOPBACK_HANDLER_THREADS)

    def process_request(self, request, client_address) -> None:
        """Serve one accepted connection on a thread of its own, or here when every slot is taken.

        Args:
            request: The accepted socket.
            client_address: The peer's address.
        """
        if self._slots.acquire(blocking=False):
            try:
                super().process_request(request, client_address)
            except BaseException:
                self._slots.release()
                raise
            return
        try:
            self.finish_request(request, client_address)
        except Exception:  # noqa: BLE001 - reported the way a handler thread reports it
            self.handle_error(request, client_address)
        finally:
            self.shutdown_request(request)

    def process_request_thread(self, request, client_address) -> None:
        """Serve one connection on its thread, then give the thread's slot back.

        Args:
            request: The accepted socket.
            client_address: The peer's address.
        """
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._slots.release()


class _BoundedThreadingServer(BoundedThreadsMixIn, http.server.ThreadingHTTPServer):
    """The loopback stand-ins' HTTP server, its handler threads bounded (:class:`BoundedThreadsMixIn`)."""


@contextlib.contextmanager
def error_backend(log=None):
    """Serve an error-answering endpoint on loopback for the block's duration.

    Args:
        log: A :class:`RequestLog` that records every request the backend
            answers, so a caller can tell a backend the product reached from
            one it never did; ``None`` records nothing.

    Yields:
        str: The base URL to point the product at, already ending in ``/v1``.
    """
    server = _BoundedThreadingServer(("127.0.0.1", 0), _EchoingHandler)
    # MAGI FIX (S6 A loop1): joined on close and drained like the counter, so a request still
    # waiting at shutdown is counted before the block ends; each connection's total deadline
    # (MODEL_COUNTER_CONNECTION_DEADLINE_S) bounds the join.
    server.daemon_threads = False
    server.log = log
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d/v1" % server.server_address[1]
    finally:
        server.shutdown()
        _drain_backlog(server)
        server.server_close()
        thread.join(timeout=ERROR_BACKEND_TIMEOUT_S)

_BACKEND_URL_VARIABLE = "OPENAI_BASE_URL"
_BACKEND_KEY_VARIABLE = "OPENAI_API_KEY"

#: The variable that overrides the root ``provider``. A refusal run blanks it,
#: which the product reads as absent, so the harness's own shell cannot steer
#: the run to a provider the counter does not stand in for.
_PROVIDER_VARIABLE = "MAGI_PROVIDER"

#: The variables through which the product's HTTP client (reqwest, system proxy
#: on by default) sends a request to a proxy, matched in either case. A refusal
#: run removes them: reqwest does not exempt ``127.0.0.1``, so an inherited
#: ``HTTP_PROXY`` sends the counter's traffic to the proxy, the counter sees
#: nothing, and the "no model call" proof passes vacuously.
_PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")

#: The proxy exemption list a refusal run sets, replacing any inherited one, so
#: loopback is exempt even if a proxy variable reached the child some other way.
_NO_PROXY_VARIABLE = NO_PROXY_VARIABLE

#: Every spelling of the loopback host the counter may be reached by.
_LOOPBACK_HOSTS = ",".join(LOOPBACK_HOSTS)

#: The only provider kind a refusal run may name. The harness writes the
#: product's own scaffold (``provider = "ollama"``, no ``[magi].kind``), and the
#: counter is built for it: :data:`PROBE_PATHS` are Ollama's, and an
#: ``anthropic`` seat posts to a fixed URL that no ``base_url`` steers
#: (magi-core's ``ClaudeProvider``). Any other kind is a setup the counter was
#: not measured against, so it is refused rather than assumed countable.
_COUNTED_KIND = "ollama"

#: Where the product reads a provider kind: the root ``provider`` and
#: ``[magi].kind`` (``src/config.rs``, ``ProviderKind::parse``, trimmed and
#: case-sensitive, blank meaning absent). ``[embedding].provider`` is not one:
#: it is a label with its own vocabulary (``"openai"`` by default) that routes
#: nothing. No other section has a kind (``deny_unknown_fields`` everywhere).
_KIND_PATHS = (("provider",), ("magi", "kind"))

#: The only key :func:`point_config_at` may change, in any table.
_ENDPOINT_KEY = "base_url"

#: The paths a run that forbids model calls may still request: the capability
#: probe (``src/magi/probe.rs``), which sizes the batches from the root of an
#: Ollama daemon before the budget refusal and costs no completion. Anything
#: else -- a trio completion, a gate decision, an embedding, a path nobody
#: listed -- is counted. They are magi-core's ``OllamaProvider`` ``window()``
#: and ``digest()`` requests, under the daemon root (``/v1`` is normalised
#: away), and ``smoke/tests/test_rust_sync.py`` pins them to the version
#: ``Cargo.lock`` resolves.
PROBE_PATHS = frozenset({"/api/show", "/api/tags"})

#: What the counter answers: unavailable, so a probe fails open (the window
#: counts as unmeasured) and a completion fails at once instead of waiting.
MODEL_COUNTER_STATUS = 503

#: Bytes of a request body the counter drains at a time.
MODEL_COUNTER_CHUNK_BYTES = 64 * 1024

#: Requests the counter keeps by method and path. A product that floods the
#: loopback counter during a run would otherwise grow the record without
#: limit; past this many only the totals grow. 64 is far above the three
#: probes a refusal run sends, so a run inside the contract is kept whole.
MODEL_COUNTER_MAX_RECORDED = 64

#: The longest one connection to the counter may stay open, from accept to
#: close. A per-read timeout alone does not bound a client that keeps sending
#: a byte at a time, and the counter's shutdown joins every handler thread, so
#: without a total a trickling product would hold the smoke run open. Twice
#: the per-read timeout leaves a well-behaved request far more than it needs.
MODEL_COUNTER_CONNECTION_DEADLINE_S = 2 * ERROR_BACKEND_TIMEOUT_S

#: The longest request line the counter parses, the limit
#: ``BaseHTTPRequestHandler`` applies; a longer one is recorded unparsed.
MAX_REQUEST_LINE_BYTES = 65536

#: How the counter records a connection whose request line did not parse (or
#: whose path did not split as a URL). Its path is in no probe list, so it
#: always counts as a request past the probe.
UNPARSED_REQUEST = ("UNPARSED", "<request line that did not parse>")


class RequestLog:
    """A bounded, thread-safe record of the requests :func:`model_counter` saw.

    Every request is counted, and classified against :data:`PROBE_PATHS` as it
    arrives, but only the first *cap* are kept by method and path. A request
    past the probe therefore always counts, even one past the cap whose path
    was not kept, so a dropped record can never let a run pass.

    Example:
        >>> log = RequestLog(cap=1)
        >>> log.record("POST", "/api/show")
        >>> log.record("POST", "/api/chat")
        >>> log.recorded, log.total, log.past_the_probe_total, log.overflowed
        ((('POST', '/api/show'),), 2, 1, True)
    """

    def __init__(self, cap: int | None = None) -> None:
        """Start an empty log.

        Args:
            cap: Requests kept by method and path; ``None`` reads
                :data:`MODEL_COUNTER_MAX_RECORDED` at construction.
        """
        self._cap = MODEL_COUNTER_MAX_RECORDED if cap is None else cap
        self._lock = threading.Lock()
        self._recorded: list[tuple[str, str]] = []
        self._total = 0
        self._past_the_probe_total = 0

    def record(self, method: str, path: str) -> None:
        """Count one request and keep it while the log is under its cap.

        Args:
            method: The request's method.
            path: Its path, without the query.
        """
        with self._lock:
            self._total += 1
            if path not in PROBE_PATHS:
                self._past_the_probe_total += 1
            if len(self._recorded) < self._cap:
                self._recorded.append((method, path))

    @property
    def recorded(self) -> tuple[tuple[str, str], ...]:
        """tuple: The kept ``(method, path)`` pairs, in arrival order."""
        with self._lock:
            return tuple(self._recorded)

    @property
    def total(self) -> int:
        """int: Every request seen, kept or not."""
        with self._lock:
            return self._total

    @property
    def past_the_probe_total(self) -> int:
        """int: Every request seen whose path is not in :data:`PROBE_PATHS`."""
        with self._lock:
            return self._past_the_probe_total

    @property
    def overflowed(self) -> bool:
        """bool: Whether any request was counted but not kept."""
        with self._lock:
            return self._total > len(self._recorded)


class _CountingHandler(_RecordingHandler):
    """Records every request, then answers it :data:`MODEL_COUNTER_STATUS`.

    The request is recorded as soon as its line and headers are read, before
    its body, so one the product abandons half-sent still counts. Only the
    method and the path are kept: no header, query or body, which is where a
    credential would travel.
    """

    #: Bounds a request that stops mid-body, so a stuck client cannot hold the
    #: run (or the server's shutdown, which joins its threads) open.
    timeout = ERROR_BACKEND_TIMEOUT_S

    def setup(self) -> None:
        """Open the connection's streams and arm its total deadline.

        MAGI FIX (S6 loop 27): the per-read :attr:`timeout` does not bound a
        client that sends a byte at a time, and the counter's shutdown joins
        this thread, so a trickling product held the smoke run open
        (F1a1-caspar). After :data:`MODEL_COUNTER_CONNECTION_DEADLINE_S` the
        socket is shut down, which ends any read in progress; the request,
        recorded once its headers arrived, still counts.
        """
        super().setup()
        self._deadline = threading.Timer(MODEL_COUNTER_CONNECTION_DEADLINE_S,
                                         self._cut)
        self._deadline.daemon = True
        self._deadline.start()

    def _cut(self) -> None:
        """Shut the connection down once its deadline passes."""
        try:
            self.connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass  # already closed by the client or by finish()

    def finish(self) -> None:
        """Disarm the deadline, then close the connection's streams."""
        self._deadline.cancel()
        super().finish()

    def _answer(self) -> None:
        """Drain this request's body and answer it unavailable."""
        try:
            _drain_body(self.rfile, self.headers)
            self.send_response(MODEL_COUNTER_STATUS)
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.end_headers()
        except OSError:
            # The deadline cut the connection, or the client hung up: the
            # request is recorded, and there is nobody left to answer.
            self.close_connection = True

    def log_message(self, fmt: str, *args) -> None:
        """Swallow the access log, as :class:`_EchoingHandler` does.

        Args:
            fmt: The format string the base class passes.
            *args: Its arguments.
        """


@contextlib.contextmanager
def model_counter():
    """Serve a loopback endpoint that records every request, for the block.

    Yields:
        tuple: The base URL to point the product at, ending in ``/v1``, and
        the :class:`RequestLog` that counts every request and keeps the first
        :data:`MODEL_COUNTER_MAX_RECORDED` by ``(method, path)``. Read it
        after the block: leaving it joins every request's thread.
    """
    server = _BoundedThreadingServer(("127.0.0.1", 0), _CountingHandler)
    # Joined on close, unlike ThreadingHTTPServer's default, so the log is
    # complete when the block ends; each connection's total deadline
    # (MODEL_COUNTER_CONNECTION_DEADLINE_S) bounds the join.
    server.daemon_threads = False
    server.log = RequestLog()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d/v1" % server.server_address[1], server.log
    finally:
        server.shutdown()
        _drain_backlog(server)
        server.server_close()
        thread.join(timeout=ERROR_BACKEND_TIMEOUT_S)


def _drain_backlog(server: http.server.ThreadingHTTPServer) -> None:
    """Handle every connection still waiting to be accepted by *server*.

    MAGI FIX (S6 loop 25): ``serve_forever`` stops as soon as shutdown is
    requested, even with a connection ready to accept, and ``server_close``
    then drops it, so a request the product sent just before it exited was
    never counted (F1a1-caspar). Each one is accepted and handled here, on a
    thread ``server_close`` joins, before the listening socket is closed.

    The drain stops once nothing is waiting, or after
    :data:`ERROR_BACKEND_TIMEOUT_S`, so a client that keeps connecting cannot
    hold the run open; the product has exited by then, so whatever arrives
    later is not this run's.

    Args:
        server: The counter, already shut down (its loop has returned).
    """
    server.timeout = 0
    deadline = time.monotonic() + ERROR_BACKEND_TIMEOUT_S
    with selectors.DefaultSelector() as selector:
        selector.register(server.socket, selectors.EVENT_READ)
        while selector.select(0) and time.monotonic() < deadline:
            server.handle_request()


def requests_past_the_probe(log: RequestLog) -> tuple[str, ...]:
    """The requests *log* saw that are not the capability probe.

    Empty exactly when no request past the probe arrived, whether or not it
    was kept: a request the log counted but did not keep is still reported,
    by a trailing entry with the total and the fact that the log overflowed.

    Args:
        log: The :class:`RequestLog` :func:`model_counter` yields.

    Returns:
        tuple[str, ...]: ``"<METHOD> <path>"`` of each kept request whose path
        is not in :data:`PROBE_PATHS`, in order, then, when some were not
        kept, one entry naming how many there were in all.

    Example:
        >>> log = RequestLog(cap=2)
        >>> for path in ("/api/show", "/api/chat", "/api/chat"):
        ...     log.record("POST", path)
        >>> for entry in requests_past_the_probe(log):
        ...     print(entry)
        POST /api/chat
        2 requests past the probe in all; the counter overflowed after recording the first 2 requests
    """
    recorded = log.recorded
    named = tuple("%s %s" % (method, path) for method, path in recorded
                  if path not in PROBE_PATHS)
    seen = log.past_the_probe_total
    if seen == len(named):
        return named
    return named + ("%d %s past the probe in all; the counter overflowed after "
                    "recording the first %d requests"
                    % (seen, "request" if seen == 1 else "requests", len(recorded)),)


#: Requests the recording relay keeps; past this its record is incomplete, and
#: a scenario reading it says ``CANNOT_TEST``, never ``PASS``.
RELAY_MAX_REQUESTS = 512

#: The largest request body the relay reads (far above any review prompt); a
#: larger one, or a chunked one, is refused and leaves the record incomplete.
RELAY_MAX_BODY_BYTES = 32 * 1024 * 1024

#: Seconds the relay waits on its upstream per read: a trio completion streams
#: for minutes, and the run's own timeout bounds the whole.
RELAY_UPSTREAM_TIMEOUT_S = 900

#: Seconds a closing relay waits for the requests still in flight before it marks its record
#: incomplete (MAGI FIX, MS3 §6 loop17, R7a1).
RELAY_SETTLE_TIMEOUT_S = ERROR_BACKEND_TIMEOUT_S

#: Seconds the relay waits for a request's body: it is sent at once, so a body
#: that stalls is a broken client, and its record is incomplete.
RELAY_BODY_TIMEOUT_S = 30

#: Seconds the relay waits for a byte past the declared body before taking the
#: request as whole; a client waiting for the answer sends nothing more.
RELAY_EXTRA_BYTES_WAIT_S = 0.2

#: Headers never copied across the relay: hop by hop, or framing it writes.
_RELAY_DROPPED_HEADERS = frozenset({"connection", "keep-alive", "proxy-connection",
                                    "transfer-encoding", "te", "trailer", "upgrade",
                                    "content-length", "host"})


#: The status codes the relay never forwards (a redirect could take the product off the relay).
HTTP_REDIRECT_FIRST, HTTP_REDIRECT_LAST = 300, 399

#: What the relay answers instead of a redirect: the observation is incomplete, never a pass.
RELAY_REDIRECT_REFUSED = 502


class RelayUnavailable(HarnessError):
    """The environment cannot be relayed (more than one endpoint): ``CANNOT_TEST``, never exit 3."""


#: Header names whose values are credentials: kept as a marker, never as sent.
_CREDENTIAL_HEADERS = frozenset({"authorization", "proxy-authorization", "x-api-key", "api-key",
                                 "cookie", "x-auth-token"})

#: What stands in for a credential header's value in the record.
CREDENTIAL_PLACEHOLDER = "<credential not kept>"


class RequestBodies:
    """A bounded, thread-safe record of the requests :func:`recording_relay` forwarded.

    Example:
        >>> rec = RequestBodies(cap=1)
        >>> rec.record("/v1/embeddings", b"a"); rec.record("/api/chat", b"b")
        >>> rec.recorded, rec.complete
        ((('/v1/embeddings', b'a'),), False)
    """

    def __init__(self, cap: int | None = None) -> None:
        """Start an empty record.

        Args:
            cap: Requests kept; ``None`` reads :data:`RELAY_MAX_REQUESTS`.
        """
        self._cap = RELAY_MAX_REQUESTS if cap is None else cap
        self._lock = threading.Lock()
        self._recorded: list[tuple[str, bytes]] = []
        self._headers: list[bytes] = []
        self._lost = False
        self._in_flight = 0
        self._idle = threading.Condition(self._lock)

    def record(self, path: str, body: bytes, headers: bytes = b"") -> None:
        """Keep one request, or mark the record incomplete past the cap.

        MAGI FIX (MS3 §6 loop11): the headers are kept too, apart from the
        ``(path, body)`` pairs, so the leak checks read them (never printed).

        Args:
            path: Its target: the path with its query, never the authority.
            body: Its body.
            headers: Its header lines, as sent (``Name: value`` per line).
        """
        with self._lock:
            if len(self._recorded) < self._cap:
                self._recorded.append((path, body))
                self._headers.append(headers)
            else:
                self._lost = True

    def lose(self) -> None:
        """Mark the record incomplete: a request reached the relay unrecorded."""
        with self._lock:
            self._lost = True

    @property
    def recorded(self) -> tuple[tuple[str, bytes], ...]:
        """tuple: The kept ``(path, body)`` pairs, in arrival order."""
        with self._lock:
            return tuple(self._recorded)

    @property
    def headers(self) -> tuple[bytes, ...]:
        """tuple: The kept requests' header lines, in the order of :attr:`recorded`."""
        with self._lock:
            return tuple(self._headers)

    def snapshot(self) -> tuple[tuple[tuple[str, bytes], ...], tuple[bytes, ...], bool]:
        """The record as one locked read: ``(bodies, headers, complete)``.

        MAGI FIX (MS3 §6 loop16, R7a1): three separate reads let a handler thread
        losing the record between them keep the bodies and drop the headers.

        Returns:
            tuple: The kept ``(path, body)`` pairs, their header lines and completeness.
        """
        with self._lock:
            return tuple(self._recorded), tuple(self._headers), not self._lost

    def enter(self) -> None:
        """Count one connection the relay accepted (on the accepting thread, before its handler runs)."""
        with self._lock:
            self._in_flight += 1

    def leave(self) -> None:
        """Count one connection the relay is done with."""
        with self._idle:
            self._in_flight -= 1
            self._idle.notify_all()

    def settle(self, timeout: float) -> bool:
        """Wait for every accepted connection to finish; past *timeout*, mark the record incomplete.

        MAGI FIX (MS3 §6 loop17, R7a1 Caspar): the relay's handler threads are daemons that its
        shutdown does not wait for, so one still reading a body when the run ended recorded or
        lost after the result's snapshot, and the snapshot read complete.

        Args:
            timeout: Seconds to wait.

        Returns:
            bool: Whether every connection finished in time.
        """
        with self._idle:
            settled = self._idle.wait_for(lambda: self._in_flight == 0, timeout)
            if not settled:
                self._lost = True
            return settled

    @property
    def in_flight(self) -> int:
        """int: The connections the relay accepted and has not finished with."""
        with self._lock:
            return self._in_flight

    @property
    def complete(self) -> bool:
        """bool: Whether every request that reached the relay was kept whole."""
        with self._lock:
            return not self._lost


class _RelayHandler(_RecordingHandler):
    """Records each request's path and body, forwards it to the upstream, streams the answer back.

    Answers HTTP/1.0 and closes, so the streamed body needs no framing of its
    own (MAGI FIX, MS3 §6 loop13, declared: ``Content-Length`` and
    ``Transfer-Encoding`` are dropped from the reply and EOF delimits the body,
    so a reply cut short reads as complete to the product. MAGI FIX, loop17: an
    upstream reply that ends before its declared length, or a chunked one cut
    mid-chunk, marks the record incomplete, so the run is ``CANNOT_TEST``; one
    the upstream itself delimits by EOF cannot be told from a whole one, and
    stays undetected); a request it cannot keep whole (chunked, or over
    :data:`RELAY_MAX_BODY_BYTES`) is refused and marks the record incomplete.
    """

    timeout = RELAY_UPSTREAM_TIMEOUT_S

    def _answer(self) -> None:
        """Record the request, then relay it (see the class).

        MAGI FIX (MS3 §6 loop10): the target is kept with its query (never its
        authority), and a body shorter than its ``Content-Length``, one with
        bytes past it, or one not read within :data:`RELAY_BODY_TIMEOUT_S`
        marks the record incomplete and is not forwarded (R7a Caspar, Melchior).
        """
        rec = self.server.bodies
        declared = _declared_body_length(self.headers)
        self.close_connection = True
        try:
            if self.headers.get("Transfer-Encoding") or declared is None or declared > RELAY_MAX_BODY_BYTES:
                rec.lose()
                self.send_error(413)
                return
            self.connection.settimeout(RELAY_BODY_TIMEOUT_S)
            body = self.rfile.read(declared)
            if len(body) != declared or self._has_more():
                rec.lose()
                self.send_error(400)
                return
            self.connection.settimeout(RELAY_UPSTREAM_TIMEOUT_S)
            parts = urllib.parse.urlsplit(self.path)
            # MAGI FIX (MS3 §6 loop13): the forwarded credential is never kept in the record.
            sent = "".join("%s: %s\n" % (k, CREDENTIAL_PLACEHOLDER if k.lower() in _CREDENTIAL_HEADERS else v)
                           for k, v in self.headers.items())
            rec.record(parts.path + ("?" + parts.query if parts.query else ""), body,
                       sent.encode("utf-8", "surrogateescape"))
            self._forward(body)
        except (OSError, http.client.HTTPException, ValueError):
            rec.lose()

    def _has_more(self) -> bool:
        """Whether bytes follow the declared body (a framing anomaly), waiting at most briefly.

        Returns:
            bool: ``True`` when the client sent more than its ``Content-Length``.
        """
        self.connection.settimeout(RELAY_EXTRA_BYTES_WAIT_S)
        try:
            return bool(self.rfile.peek(1))
        except OSError:
            return False

    def _forward(self, body: bytes) -> None:
        """Send *body* to the upstream and stream its answer back.

        Args:
            body: The request body, already recorded.

        Raises:
            OSError: When either side fails.
            http.client.HTTPException: When the upstream answers no HTTP.
        """
        up = self.server.upstream
        kind = http.client.HTTPSConnection if up.scheme == "https" else http.client.HTTPConnection
        conn = kind(up.hostname, up.port, timeout=RELAY_UPSTREAM_TIMEOUT_S)
        try:
            # Authorization is forwarded (the upstream needs it): never log or print `headers`.
            headers = {k: v for k, v in self.headers.items() if k.lower() not in _RELAY_DROPPED_HEADERS}
            conn.request(self.command, self.path, body=body, headers=headers)
            reply = conn.getresponse()
            if HTTP_REDIRECT_FIRST <= reply.status <= HTTP_REDIRECT_LAST:
                # MAGI FIX (MS3 §6 loop11): a redirect the product followed would leave the
                # relay unrecorded; it is never forwarded, and the record is incomplete.
                self.server.bodies.lose()
                self.send_error(RELAY_REDIRECT_REFUSED)
                return
            self.send_response_only(reply.status, reply.reason)
            for key, value in reply.getheaders():
                if key.lower() not in _RELAY_DROPPED_HEADERS:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            while chunk := reply.read1(MODEL_COUNTER_CHUNK_BYTES):
                self.wfile.write(chunk)
                self.wfile.flush()
            if reply.length:
                # MAGI FIX (MS3 §6 loop17, R7a1 Caspar): the upstream closed before its declared
                # length; the product reads the relay's EOF as a whole reply, so the run is not a
                # verdict on it (a cut chunked reply raises IncompleteRead, caught by the caller).
                self.server.bodies.lose()
        finally:
            conn.close()

    def log_message(self, fmt: str, *args) -> None:
        """Swallow the access log, as :class:`_EchoingHandler` does.

        Args:
            fmt: The format string the base class passes.
            *args: Its arguments.
        """


class _RelayServer(_BoundedThreadingServer):
    """The relay's server: counts each accepted connection on its record until it is shut down."""

    def process_request(self, request, client_address) -> None:
        """Count the connection before its handler can run, then serve it.

        Args:
            request: The accepted socket.
            client_address: The peer's address.
        """
        self.bodies.enter()
        super().process_request(request, client_address)

    def shutdown_request(self, request) -> None:
        """Close the connection and count it done (every served or refused connection ends here).

        Args:
            request: The socket to close.
        """
        try:
            super().shutdown_request(request)
        finally:
            self.bodies.leave()


@contextlib.contextmanager
def recording_relay(upstream: str):
    """Serve a loopback relay to *upstream* that records every request, for the block.

    MAGI FIX (MS3 §6 loop9): S53 and S55 read only the product's own outputs, so
    a product that sent a secret, or never indexed a chunk, to a real backend
    passed (R7a Balthasar). The relay keeps each request's path and body
    before forwarding it. It observes what reaches it: an endpoint the
    configuration does not steer is outside it, as for :func:`model_counter`.

    Args:
        upstream: The endpoint every request goes on to, ``http`` or ``https``
            and without credentials (the relay cannot forward them).

    Yields:
        tuple: The URL to point the product at (*upstream*'s path on the
        relay's loopback port) and the :class:`RequestBodies` it fills.

    Raises:
        HarnessError: When *upstream* is not a plain http(s) URL.
    """
    parts = urllib.parse.urlsplit(upstream)
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        raise HarnessError("the recording relay needs a plain http(s) upstream without "
                           "credentials, not %r" % upstream)
    server = _RelayServer(("127.0.0.1", 0), _RelayHandler)
    server.daemon_threads = True
    server.bodies, server.upstream = RequestBodies(), parts
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield "http://127.0.0.1:%d%s" % (server.server_address[1], parts.path), server.bodies
    finally:
        server.shutdown()
        # MAGI FIX (MS3 §6 loop17, R7a1): a connection that outlives the settle, or an accept
        # loop that outlives its join, may still record or lose: the record is incomplete.
        server.bodies.settle(RELAY_SETTLE_TIMEOUT_S)
        server.server_close()
        thread.join(timeout=ERROR_BACKEND_TIMEOUT_S)
        if thread.is_alive():
            server.bodies.lose()


#: The path endings of a trio completion request (Ollama's native chat and the
#: OpenAI-compatible one); anything else the relay saw went to the embedder or the gate.
TRIO_PATH_SUFFIXES = ("/api/chat", "/chat/completions")


def trio_bodies(request_bodies) -> tuple:
    """The bodies of the trio's requests among *request_bodies* (MAGI FIX, MS3 §6 loop10).

    Args:
        request_bodies: ``(target, body)`` pairs, as :class:`RequestBodies` keeps them.

    Returns:
        tuple: The bodies whose target's path ends in one of :data:`TRIO_PATH_SUFFIXES`; never
        a gate request (:func:`gate_bodies`), which ends in a different path, so a check on
        "the trio's prompt" cannot be satisfied (or tripped) by the gate's state.

    Example:
        >>> trio_bodies((("/api/chat", b"a"), ("/v1/embeddings", b"b"), ("/v1/systemone", b"c")))
        (b'a',)
    """
    return _bodies_ending(request_bodies, TRIO_PATH_SUFFIXES)


#: The path ending of a gate request: the decision client's System One endpoint, which the
#: ``[code_review]`` chain calls with the finding and its code as the ``state``.
GATE_PATH_SUFFIXES = ("/systemone",)


def gate_bodies(request_bodies) -> tuple:
    """The bodies of the gate's requests among *request_bodies* (MAGI FIX, MS3 §6 loop12).

    Args:
        request_bodies: ``(target, body)`` pairs, as :class:`RequestBodies` keeps them.

    Returns:
        tuple: The bodies whose target's path ends in one of :data:`GATE_PATH_SUFFIXES`.

    Example:
        >>> gate_bodies((("/api/chat", b"a"), ("/v1/systemone?x=1", b"c")))
        (b'c',)
    """
    return _bodies_ending(request_bodies, GATE_PATH_SUFFIXES)


#: The path ending of an embedding request (the OpenAI-compatible ``/embeddings`` the product's
#: embedder calls).
EMBEDDING_PATH_SUFFIXES = ("/embeddings",)


def embedding_bodies(request_bodies) -> tuple:
    """The bodies of the embedder's requests among *request_bodies* (MAGI FIX, MS3 §6 loop17).

    Args:
        request_bodies: ``(target, body)`` pairs, as :class:`RequestBodies` keeps them.

    Returns:
        tuple: The bodies whose target's path ends in one of :data:`EMBEDDING_PATH_SUFFIXES`.

    Example:
        >>> embedding_bodies((("/api/chat", b"a"), ("/v1/embeddings", b"b")))
        (b'b',)
    """
    return _bodies_ending(request_bodies, EMBEDDING_PATH_SUFFIXES)


def relayed_headers(request_headers) -> tuple:
    """The header lines of the relay's record (MAGI FIX, MS3 §6 loop17, R7a1), as :func:`trio_bodies` reads bodies.

    Args:
        request_headers: A ``RunResult``'s ``request_headers``.

    Returns:
        tuple: *request_headers*.

    Raises:
        HarnessError: When it is ``None`` (no complete record), which is never "no header".
    """
    if request_headers is None:
        raise HarnessError("the relay's header record is missing or incomplete; a scenario must "
                           "check RunResult.requests_complete before reading it")
    return request_headers


def _bodies_ending(request_bodies, suffixes) -> tuple:
    """The bodies whose target, query dropped, ends in one of *suffixes*.

    Args:
        request_bodies: ``(target, body)`` pairs.
        suffixes: The path endings to keep.

    Returns:
        tuple: The matching bodies, in order.

    Raises:
        HarnessError: When *request_bodies* is ``None`` (no complete record).
    """
    if request_bodies is None:
        # MAGI FIX (MS3 §6 loop16, R7a1): no record is not "nothing was sent".
        raise HarnessError("the relay's record is missing or incomplete; a scenario must check "
                           "for it before reading the trio's or the gate's bodies")
    return tuple(b for t, b in request_bodies
                 if t.split("?", 1)[0].endswith(suffixes))
