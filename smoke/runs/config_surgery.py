"""Rewriting a run's ``magi.toml`` to point its endpoints somewhere else.

A run that must not reach a model, or must reach it through the recording
relay, gets its configuration rewritten before it starts and restored after.
The rewrite is checked rather than trusted: every endpoint has to land on the
loopback server, and nothing besides the endpoints may change.

Builds on :mod:`smoke.runs.loopback` for the servers it points at. Scenarios
never import it; they reach these names through the :mod:`smoke.runs` facade.
"""

import contextlib
import os
import pathlib
import stat
import tempfile
import time
import tomllib
import urllib.parse

from smoke.env import table_header
from smoke.errors import HarnessError
from smoke.runs.loopback import (RelayUnavailable, _BACKEND_URL_VARIABLE, _COUNTED_KIND, _ENDPOINT_KEY, _KIND_PATHS,
                                 error_backend)


@contextlib.contextmanager
def embedder_pointed_away(config_path, log=None):
    """Point the ``[embedding]`` of the ``magi.toml`` at *config_path* at a served error.

    For the block's duration, an :func:`error_backend` on loopback answers every
    request with an HTTP error at once, so documentation and history cannot be
    retrieved and the review must go on without them. (A guessed port such as 9
    could hang instead: the discard service accepts and never answers.)

    Args:
        config_path: The review workspace's configuration, rewritten for the
            block and restored byte for byte when it ends, however it ends; a
            failed restore is retried once, then raised naming ``--reset-env``.
        log: A :class:`RequestLog` the backend records every request in
            (:func:`error_backend`), or ``None``.

    Yields:
        str: The URL ``[embedding]`` now reaches.

    Raises:
        HarnessError: When the configuration cannot be read, written or restored.
    """
    # MAGI FIX (S6 MS3 loop2): R17 pointed at port 9, the discard service where it runs.
    # MAGI FIX (MS3 §6 loop8): the file is put back when the block ends, however it ends, so
    # the rewrite never outlives its run even on a reused workspace.
    try:
        original = pathlib.Path(config_path).read_bytes()
    except OSError as exc:
        raise HarnessError("could not read %s to point its embedder away: %s"
                           % (config_path, exc)) from exc
    with error_backend(log) as url:
        try:
            point_embedding_at(config_path, url)
            yield url
        finally:
            _restore(config_path, original)


#: The pause before :func:`_restore` retries, once: long enough for a transient file lock to
#: clear, short enough that a run never waits on it noticeably.
RESTORE_RETRY_DELAY_S = 0.5


def _restore(config_path, original: bytes) -> None:
    """Put *original* back at *config_path*, retrying once (MAGI FIX, MS3 §6 loop10).

    Args:
        config_path: The file to restore.
        original: Its bytes before the rewrite.

    Raises:
        HarnessError: When both attempts fail: the workspace still points
            ``[embedding]`` at a closed backend, and ``--reset-env`` rebuilds it.
    """
    try:
        _replace_bytes(config_path, original, "restore %s" % config_path)
    except HarnessError:
        # MAGI FIX (MS3 §6 loop11): one bounded pause first, so a lock an indexer or an
        # antivirus holds for a moment clears before the one retry.
        time.sleep(RESTORE_RETRY_DELAY_S)
        try:
            _replace_bytes(config_path, original, "restore %s" % config_path)
        except HarnessError as exc:
            raise HarnessError("%s; its [embedding] still points at a closed backend: run "
                               "with --reset-env" % exc) from exc


#: The table whose endpoint :func:`point_embedding_at` rewrites.
_EMBEDDING_TABLE = "[embedding]"

#: The same table as a parsed key.
_EMBEDDING_KEY = "embedding"


def _without_embedder_endpoint(document: dict) -> dict:
    """A parsed configuration without ``[embedding].base_url`` (and without an emptied table).

    Args:
        document: The parsed ``magi.toml``; it is not modified.

    Returns:
        dict: A copy to compare two configurations everywhere but the embedder's endpoint.
    """
    rest = {key: value for key, value in document.items() if key != _EMBEDDING_KEY}
    table = {key: value for key, value in document.get(_EMBEDDING_KEY, {}).items() if key != "base_url"}
    return dict(rest, **{_EMBEDDING_KEY: table}) if table else rest


def point_embedding_at(config_path, url: str) -> None:
    """Rewrite the ``magi.toml`` at *config_path* so ``[embedding]`` reaches *url*.

    Every other line is kept: the trio and the gate still reach the real
    backend. An active ``base_url`` inside ``[embedding]`` is replaced; without
    one the line is added right after the table header; without the table, the
    table is appended. Line-based like :func:`point_config_at`, and parsed back
    by the product, which refuses a duplicate key. The ``[embedding]`` table is
    the only form it knows (the one ``magi init`` writes); a dotted key or an
    inline table, its key bare or quoted, is refused, named, and the file is
    left as it was. The scan is line-based, not a TOML parse (MAGI FIX, MS3 §6
    loop12): a line inside a multi-line string that reads ``embedding = ...`` is
    refused too, loudly and by name, the safe direction; the harness's own
    ``magi.toml`` holds no multi-line string.

    The write is atomic (:func:`_replace_bytes`); :func:`embedder_pointed_away`
    puts the file back when its block ends, so the rewrite never outlives its
    run, whatever copy of the workspace the executor uses.

    Complexity: ``O(file bytes)``.

    Args:
        config_path: The configuration to rewrite in place.
        url: The endpoint ``[embedding]`` must reach.

    Raises:
        HarnessError: When the file cannot be read or written, or sets the
            embedder other than as the ``[embedding]`` table.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pathlib.Path(tmp) / "magi.toml"
        ...     _ = path.write_text('base_url = "r"\\n[embedding]\\nmodel = "m"\\n')
        ...     point_embedding_at(path, "http://127.0.0.1:9/v1")
        ...     path.read_text().splitlines()
        ['base_url = "r"', '[embedding]', 'base_url = "http://127.0.0.1:9/v1"', 'model = "m"']
    """
    line = 'base_url = "%s"' % url
    try:
        text = pathlib.Path(config_path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise HarnessError("could not read %s to point its embedder away: %s"
                           % (config_path, exc)) from exc
    # MAGI FIX (MS3 §6 loop4): a dotted key or an inline table got a second table appended,
    # and the product then refused the file with a parse error that hid the cause.
    # MAGI FIX (MS3 §6 loop7): a quoted key (`"embedding" = {...}`, `'embedding'.base_url`)
    # slipped past; the first dotted segment is compared with its quotes and spaces taken off.
    for original in text.splitlines():
        key = original.split("=", 1)[0].strip() if "=" in original else ""
        first = key.split(".", 1)[0].strip().strip("\"'")
        if first == "embedding":
            raise HarnessError(
                "%s sets the embedder as %r; point_embedding_at rewrites only the "
                "[embedding] table form the harness writes" % (config_path, key))
    lines, in_embedding, placed = [], False, False
    for original in text.splitlines():
        stripped = original.strip()
        if stripped.startswith("["):
            # MAGI FIX (S6 MS3 loop2): TOML allows spaces inside the brackets and a comment
            # after the header; an exact match appended a second [embedding] table.
            in_embedding = table_header(stripped) == _EMBEDDING_TABLE
            lines.append(original)
            if in_embedding:
                lines.append(line)
                placed = True
            continue
        # MAGI FIX (MS3 §6 loop9): a quoted `"base_url"` key was kept beside the added one.
        key = stripped.split("=", 1)[0].strip().strip("\"'") if "=" in stripped else ""
        is_endpoint = key == "base_url"
        if in_embedding and is_endpoint:
            continue
        lines.append(original)
    if not placed:
        lines.extend((_EMBEDDING_TABLE, line))
    rewritten = "\n".join(lines) + "\n"
    # MAGI FIX (MS3 §6 loop11): the line-based rewrite is parsed back before it is written; one
    # that is not TOML (a header inside a multi-line string, say) is a harness error, file intact.
    try:
        before, after = tomllib.loads(text), tomllib.loads(rewritten)
    except tomllib.TOMLDecodeError as exc:
        raise HarnessError("pointing %s's embedder away gave a file that is not TOML (%s); it is "
                           "left as it was" % (config_path, exc)) from exc
    # MAGI FIX (MS3 §6 loop17, R7a1): nothing but the embedder's endpoint may differ, read as TOML.
    if (after.get(_EMBEDDING_KEY, {}).get("base_url") != url
            or _without_embedder_endpoint(before) != _without_embedder_endpoint(after)):
        raise HarnessError("pointing %s's embedder away changed more than its endpoint; it is "
                           "left as it was" % config_path)
    _replace_bytes(config_path, rewritten.encode("utf-8"), "point %s's embedder away" % config_path)


def _replace_bytes(path, data: bytes, what: str) -> None:
    """Write *data* to *path* atomically: a sibling temporary file, then one replace.

    MAGI FIX (MS3 §6 loop8): the embedder rewrite wrote in place, so a failure
    part way left half a configuration. A failed write leaves *path* whole and
    no temporary file behind. MAGI FIX (MS3 §6 loop9): the temporary file took
    the umask's mode, so a ``0600`` configuration came back wider; it carries
    the target's mode now.

    Args:
        path: The file to replace.
        data: Its new content.
        what: What the write is for, for the error.

    Raises:
        HarnessError: When the temporary file cannot be written or replaced.
    """
    target = pathlib.Path(path)
    # MAGI FIX (MS3 §6 loop14, R7a1): a random name per call, so two writers of one file never
    # share the sibling (no module-level counter: the package's only mutable state is write-once).
    temporary = target.with_name("%s.%s.tmp" % (target.name, os.urandom(6).hex()))
    try:
        mode = stat.S_IMODE(os.stat(target).st_mode)
        temporary.write_bytes(data)
        os.chmod(temporary, mode)
        os.replace(temporary, target)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise HarnessError("could not %s: %s" % (what, exc)) from exc


def relay_upstream(config_path, environ=None) -> str:
    """The one endpoint every request of a run reaches, for :func:`recording_relay`.

    Args:
        config_path: The review workspace's ``magi.toml``.
        environ: The environment the product inherits; ``None`` reads ``os.environ``.

    Returns:
        str: The root ``base_url``, which every section inherits or repeats.

    Raises:
        RelayUnavailable: When a section names another endpoint, or
            ``OPENAI_BASE_URL`` overrides the root with another: one relay
            stands in for one endpoint (the run is ``CANNOT_TEST``).
        HarnessError: When the file has no root ``base_url``.
    """
    environ = os.environ if environ is None else environ
    document = _parsed_config(config_path)
    root = document.get(_ENDPOINT_KEY)
    if not isinstance(root, str) or not root.strip():
        raise HarnessError("%s has no root base_url for the relay to stand in for" % config_path)
    parts = urllib.parse.urlsplit(root)
    if parts.scheme not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        # MAGI FIX (MS3 §6 loop16, R7a1): the relay cannot forward it: the environment's limit.
        raise RelayUnavailable("%s names an endpoint the relay cannot stand in for (it needs "
                               "plain http(s), no credentials)" % config_path)
    others = {value for path, value in _config_leaves(document)
              if path[-1] == _ENDPOINT_KEY and len(path) > 1}
    override = (environ.get(_BACKEND_URL_VARIABLE) or "").strip()
    if others - {root} or override not in ("", root):
        # MAGI FIX (MS3 §6 loop13): the environment's limit, not a harness defect.
        raise RelayUnavailable("%s reaches more than one endpoint; the relay stands in for one"
                               % config_path)
    return root


#: The address the staging dry run points a copy of the configuration at; nothing listens there.
_STAGING_DRY_RUN_URL = "http://127.0.0.1:1/v1"


def _staging_problems(original_text: str, config, url: str) -> list:
    """Point *config* at a relay at *url* and say what could still reach past it.

    MAGI FIX (MS3 §6 loop17, R7a1 Balthasar): the one list of staging checks, run by the dry run
    (:func:`relay_staging_problems`) and by the live staging (:meth:`RunExecutor._recorded_requests`),
    so a check added to one is made by both.

    Args:
        original_text: The configuration before the rewrite.
        config: The configuration file, rewritten in place.
        url: The relay's URL.

    Returns:
        list: One text per problem; empty when every endpoint reaches the relay.

    Raises:
        HarnessError: When the file cannot be rewritten or read back.
    """
    point_config_at(config, url)
    return list(endpoints_off_the_counter(config, url) + changes_besides_endpoints(original_text, config))


def relay_staging_problems(config_path) -> list:
    """What :meth:`Executor._recorded_requests` would refuse, found on a copy before any setup.

    MAGI FIX (MS3 §6 loop15, R7a1 Melchior): the checks that run once the relay is up
    (:func:`point_config_at`, :func:`endpoints_off_the_counter`,
    :func:`changes_besides_endpoints`) ran after the setup reviews were paid for; the same checks
    run here on a temporary copy aimed at a placeholder address.

    Args:
        config_path: The review workspace's ``magi.toml``; it is only read.

    Returns:
        list: One text per problem; empty when the relay can be staged.
    """
    try:
        original = pathlib.Path(config_path).read_bytes()
        original_text = original.decode("utf-8")
        with tempfile.TemporaryDirectory() as scratch:
            copy = pathlib.Path(scratch) / "magi.toml"
            copy.write_bytes(original)
            return _staging_problems(original_text, copy, _STAGING_DRY_RUN_URL)
    # MAGI FIX (MS3 §6 loop17, R7a1): only what the environment can cause is a problem to report;
    # a plain HarnessError is a harness defect and propagates (exit 3, never a refusal).
    except (OSError, UnicodeError, RelayUnavailable) as exc:
        return ["could not stage %s: %s" % (config_path, exc)]


def point_config_at(config_path, url: str) -> None:
    """Rewrite the ``magi.toml`` at *config_path* so every endpoint is *url*.

    Every active ``base_url`` line, in any table, becomes ``base_url = "<url>"``
    (a commented one is left alone, and its table inherits the root). With no
    root ``base_url`` one is added first: the product's built-in default is a
    real local daemon.

    The rewrite reads lines, not TOML: any line starting with ``[`` ends the
    root table, so a root multi-line array whose element line starts with
    ``[`` (``  [1, 2],``) hides a root ``base_url`` after it, and the inserted
    one duplicates the key. The product's root holds no array, and the result
    is parsed back before the run (:func:`endpoints_off_the_counter`), so the
    duplicate is a :class:`HarnessError` (exit 3), never a miscount.

    Complexity: ``O(file bytes)``.

    Args:
        config_path: The configuration to rewrite in place.
        url: The endpoint every section must reach.

    Raises:
        HarnessError: When the file is missing or cannot be read or written.
            The workspace is the harness's own copy of the environment, so a
            missing file is a harness setup failure: :mod:`smoke.__main__`
            maps it to exit 3, never to a scenario ``FAIL``.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pathlib.Path(tmp) / "magi.toml"
        ...     _ = path.write_text('[magi]\\n  base_url = "http://x/v1"\\n')
        ...     point_config_at(path, "http://127.0.0.1:9/v1")
        ...     path.read_text().splitlines()
        ['base_url = "http://127.0.0.1:9/v1"', '[magi]', 'base_url = "http://127.0.0.1:9/v1"']
    """
    line = 'base_url = "%s"' % url
    try:
        text = pathlib.Path(config_path).read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise HarnessError("could not read %s to count its endpoints: %s"
                           % (config_path, exc)) from exc
    lines, in_root, root_declared = [], True, False
    for original in text.splitlines():
        stripped = original.strip()
        if stripped.startswith("["):
            in_root = False
        if stripped.startswith("base_url") and stripped[len("base_url"):].lstrip().startswith("="):
            root_declared = root_declared or in_root
            original = line
        lines.append(original)
    if not root_declared:
        lines.insert(0, line)
    try:
        pathlib.Path(config_path).write_text("\n".join(lines) + "\n",
                                             encoding="utf-8")
    except OSError as exc:
        raise HarnessError("could not point %s at the request counter: %s"
                           % (config_path, exc)) from exc


def endpoints_off_the_counter(config_path, url: str) -> tuple[str, ...]:
    """What in the ``magi.toml`` at *config_path* could reach past *url*.

    MAGI FIX (smoke review, Melchior): the counter proves only that it saw no
    request past the probe, so an endpoint :func:`point_config_at` missed (a
    quoted key, an inline table) would let a model call go elsewhere and the
    refusal run pass vacuously. Counting at least one request instead is not
    a proof: R13 is refused before the probe, and only ``kind = "ollama"``
    probes at all. So the file is parsed as the product parses it and every
    endpoint it declares is checked.

    Complexity: ``O(file bytes)``.

    Args:
        config_path: The rewritten configuration.
        url: The counter's URL, which every endpoint must be.

    The product's endpoint keys are exactly the ``base_url`` of the root,
    ``[magi]``, ``[embedding]``, ``[decision]`` and ``[code_review]``; every
    section is ``deny_unknown_fields``, so no ``endpoint``/``api_base``/``url``
    key can exist, and a ``[[magi.fallback]]`` or gate fallback names only a
    model, which is sent to its section's endpoint. The environment variables
    that steer one, ``OPENAI_BASE_URL``, ``MAGI_PROVIDER`` and the proxy
    variables (:data:`_PROXY_VARIABLES`, ``NO_PROXY``), are set or removed by
    :meth:`RunExecutor._counted_endpoints`.

    Returns:
        tuple[str, ...]: One entry per problem, table by table: the root
        ``base_url`` missing or not *url*, any other ``base_url`` that is not
        *url* (by dotted key), and a provider kind (:data:`_KIND_PATHS`) that
        is neither blank nor :data:`_COUNTED_KIND`. Empty when every endpoint
        is the counter.

    Raises:
        HarnessError: When the file cannot be read or is not valid TOML.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pathlib.Path(tmp) / "magi.toml"
        ...     _ = path.write_text('base_url = "u"\\n[magi]\\nkind = "anthropic"\\n')
        ...     endpoints_off_the_counter(path, "u")
        ('magi.kind = "anthropic", not "ollama", the only kind the counter stands in for',)
    """
    document = _parsed_config(config_path)
    problems = []
    if document.get(_ENDPOINT_KEY) != url:
        problems.append("the root base_url is %r, not the counter"
                        % document.get(_ENDPOINT_KEY))
    for path, value in _config_leaves(document):
        if path[-1] == _ENDPOINT_KEY and len(path) > 1 and value != url:
            problems.append("%s is %r, not the counter" % (".".join(path), value))
    for path in _KIND_PATHS:
        value = _config_value(document, path)
        # Absent or blank resolves to the product's default kind, which
        # smoke/tests/test_rust_sync.py (CountedKindTests) pins to _COUNTED_KIND.
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if not isinstance(value, str) or value.strip() != _COUNTED_KIND:
            problems.append('%s = "%s", not "%s", the only kind the counter '
                            "stands in for" % (".".join(path), value, _COUNTED_KIND))
    return tuple(problems)


#: Marks a key missing from one side of :func:`changes_besides_endpoints`.
_ABSENT = object()


def changes_besides_endpoints(original: str, config_path) -> tuple[str, ...]:
    """What :func:`point_config_at` changed in the config besides its endpoints.

    MAGI FIX (smoke review, Caspar): the rewrite is line-based, so a line that
    only looks like a ``base_url`` -- inside a multi-line string, say -- is
    rewritten too, and the run would then exercise a configuration nobody
    wrote. Both texts are parsed and compared with every ``base_url`` masked.

    Complexity: ``O(file bytes)``.

    Args:
        original: The configuration text before the rewrite.
        config_path: The rewritten configuration.

    Returns:
        tuple[str, ...]: One entry per dotted key whose value differs, was
        added or was removed, in sorted order. Empty when only endpoints moved.

    Raises:
        HarnessError: When either text cannot be read or is not valid TOML.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pathlib.Path(tmp) / "magi.toml"
        ...     _ = path.write_text('base_url = "u"\\nprovider = "b"\\n')
        ...     changes_besides_endpoints('provider = "a"\\n', path)
        ("provider is 'b', was 'a'",)
    """
    try:
        before = tomllib.loads(original)
    except tomllib.TOMLDecodeError as exc:
        raise HarnessError("could not parse the configuration before pointing "
                           "it at the counter: %s" % exc) from exc
    masked = [{path: value for path, value in _config_leaves(document)
               if path[-1] != _ENDPOINT_KEY}
              for document in (before, _parsed_config(config_path))]
    was, now = masked
    return tuple("%s is %r, was %r" % (".".join(path), now.get(path, "<absent>"),
                                      was.get(path, "<absent>"))
                 for path in sorted(was.keys() | now.keys())
                 if was.get(path, _ABSENT) != now.get(path, _ABSENT))



def _parsed_config(config_path) -> dict:
    """Read and parse the ``magi.toml`` at *config_path*.

    Args:
        config_path: The file.

    Returns:
        dict: The parsed document.

    Raises:
        HarnessError: When the file cannot be read or is not valid TOML.
    """
    try:
        return tomllib.loads(pathlib.Path(config_path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise HarnessError("could not read %s back to check its endpoints: %s"
                           % (config_path, exc)) from exc


def _config_leaves(document: dict):
    """Every scalar of a parsed TOML document, with its key path.

    Arrays are indexed by position (``"0"``, ``"1"``, ...); an empty table or
    array is a leaf of its own, so removing one is visible.

    Complexity: ``O(nodes)``.

    Args:
        document: A parsed document.

    Yields:
        tuple[tuple[str, ...], object]: The path and the value, breadth first.
    """
    pending = [((), document)]
    while pending:
        prefix, node = pending.pop(0)
        items = (node.items() if isinstance(node, dict)
                 else ((str(i), v) for i, v in enumerate(node)))
        for key, value in items:
            path = prefix + (key,)
            if isinstance(value, (dict, list)) and value:
                pending.append((path, value))
            else:
                yield path, value


def _config_value(document: dict, path: tuple):
    """The value at *path* in *document*, or ``None`` where any table is missing.

    Args:
        document: A parsed document.
        path: The key path.

    Returns:
        object: The value, or ``None``.
    """
    node = document
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node
