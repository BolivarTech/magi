# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Rewriting a run's ``magi.toml`` to point its endpoints somewhere else.

A run that must not reach a model, or must reach it through the recording
relay, gets its configuration rewritten before it starts and restored after.
The rewrite is checked rather than trusted: every endpoint has to land on the
loopback server, and nothing besides the endpoints may change.

Builds on :mod:`smoke.runs.loopback` for the servers it points at, and on
:mod:`smoke.runs.scripted` for the gate models it writes. Scenarios
never import it; they reach these names through the :mod:`smoke.runs` facade.
"""

import contextlib
import os
import pathlib
import re
import stat
import tempfile
import time
import tomllib
import urllib.parse

from smoke.env import table_header
from smoke.errors import HarnessError
from smoke.runs.loopback import (RelayUnavailable, _BACKEND_URL_VARIABLE, _COUNTED_KIND, _ENDPOINT_KEY, _KIND_PATHS,
                                 error_backend)
from smoke.runs.scripted import GateModel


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


#: The gate's table header, as :func:`~smoke.env.table_header` spells it.
_CODE_REVIEW_TABLE = "[code_review]"

#: The gate's fallback array-of-tables header, spelled the same way.
_CODE_REVIEW_FALLBACK_TABLE = "[[code_review.fallback]]"

#: The gate's table as a parsed key.
_CODE_REVIEW_KEY = "code_review"

#: The ``[code_review]`` keys only the chain writes (:func:`rewrite_code_review`); a script's extra
#: keys may not name them, or the written file would hold one twice or with a type the product refuses.
_CHAIN_KEYS = ("model", "min_confidence", "fallback")

#: A bare TOML key: the only spelling a script's extra key may take, so it can never open a table.
_BARE_KEY = re.compile(r"[A-Za-z0-9_-]+")

#: The code point TOML refuses raw in a basic string besides U+0000-U+001F (tab excepted).
_DELETE_CODE_POINT = 0x7F

#: The first code point that is not a control character.
_FIRST_PRINTABLE_CODE_POINT = 0x20


def _toml_string(value: str) -> str:
    """*value* as a TOML basic string that can only ever be read back as *value*.

    ``"`` and ``\\`` are escaped, and so is every control character TOML refuses
    raw (U+0000-U+001F except the tab, and U+007F), as ``\\uXXXX``: nothing in
    the value can close the string, start a key or open a table.

    Args:
        value: The text to quote.

    Returns:
        str: The quoted string, ready to follow ``key = ``.

    Example:
        >>> _toml_string('a"b\\n')
        '"a\\\\"b\\\\u000A"'
    """
    out = []
    for char in value:
        point = ord(char)
        if char in '"\\':
            out.append("\\" + char)
        elif (point < _FIRST_PRINTABLE_CODE_POINT and char != "\t") or point == _DELETE_CODE_POINT:
            out.append("\\u%04X" % point)
        else:
            out.append(char)
    return '"%s"' % "".join(out)


def _line_key(line: str) -> str:
    """The key a ``key = value`` line sets, unquoted; ``""`` for any other line.

    Args:
        line: One line of a ``magi.toml``.

    Returns:
        str: The key, or ``""`` for a comment, a blank or a line without ``=``.
    """
    stripped = line.strip()
    if stripped.startswith("#") or "=" not in stripped:
        return ""
    return stripped.split("=", 1)[0].strip().strip("\"'")


def _chain_entry(model: GateModel) -> dict:
    """What one gate model reads back as from the written file.

    Args:
        model: A gate model (``name`` and ``min_confidence``, as :class:`~smoke.runs.scripted.GateModel`).

    Returns:
        dict: ``{"model": name}``, plus ``min_confidence`` when it is not ``None``.
    """
    entry = {"model": model.name}
    if model.min_confidence is not None:
        entry["min_confidence"] = float(model.min_confidence)
    return entry


def _code_review_replacements(chain: tuple[GateModel, ...], keys: tuple[tuple[str, str], ...]) -> dict:
    """The ``[code_review]`` lines :func:`rewrite_code_review` writes, by key.

    Args:
        chain: The gate models, in chain order; empty keeps the configured chain.
        keys: ``(key, value)`` string pairs.

    Returns:
        dict: Key to its new line, or to ``None`` where the key must disappear
        (a head without a threshold, the inline ``fallback`` the tables replace).

    Raises:
        HarnessError: When a key is not a bare TOML key, names a chain key, is
            repeated, a key, value or model name is not a string, or a
            model's ``min_confidence`` is neither ``None`` nor a number.
    """
    replacements = {}
    for key, value in keys:
        if not isinstance(key, str) or not _BARE_KEY.fullmatch(key):
            raise HarnessError("the script's [code_review] key %r is not a bare TOML key" % (key,))
        if key in _CHAIN_KEYS:
            raise HarnessError("the script names the chain key %r in its [code_review] keys; only the "
                               "gate chain writes %s" % (key, ", ".join(_CHAIN_KEYS)))
        if key in replacements:
            raise HarnessError("the script sets the [code_review] key %r twice" % key)
        if not isinstance(value, str):
            raise HarnessError("the script's [code_review] value for %r is %r, not a string" % (key, value))
        replacements[key] = "%s = %s" % (key, _toml_string(value))
    for model in chain:
        if not isinstance(model.name, str):
            raise HarnessError("the gate model name %r is not a string" % (model.name,))
        threshold = model.min_confidence
        if threshold is not None and (isinstance(threshold, bool) or not isinstance(threshold, (int, float))):
            raise HarnessError("the gate model %r has min_confidence %r, not a number" % (model.name, threshold))
    if chain:
        head = chain[0]
        replacements["model"] = "model = %s" % _toml_string(head.name)
        replacements["min_confidence"] = (None if head.min_confidence is None
                                          else "min_confidence = %r" % float(head.min_confidence))
        replacements["fallback"] = None
    return replacements


def _without_code_review_keys(document: dict, removed) -> dict:
    """A parsed configuration without the named ``[code_review]`` keys.

    Args:
        document: The parsed ``magi.toml``; it is not modified.
        removed: The keys to leave out of ``[code_review]``.

    Returns:
        dict: A copy to compare two configurations everywhere but those keys.
    """
    table = {key: value for key, value in document.get(_CODE_REVIEW_KEY, {}).items() if key not in removed}
    return dict(document, **{_CODE_REVIEW_KEY: table})


def rewrite_code_review(config_path, chain: tuple[GateModel, ...], keys: tuple[tuple[str, str], ...]) -> None:
    """Rewrite the ``[code_review]`` of the ``magi.toml`` at *config_path* for a scripted run.

    With a non-empty *chain*, ``model`` becomes ``chain[0].name``, its
    ``min_confidence`` becomes the head's (removed when it is ``None``), and
    every ``[[code_review.fallback]]`` table is replaced by one per remaining
    model, in order. An empty *chain* leaves the configured chain alone. Each
    ``(key, value)`` of *keys* is set as a string, replacing the key where the
    table already has it (it appears once). Every value is written as an
    escaped TOML basic string (:func:`_toml_string`), so a value is data and
    never TOML. Everything else is kept line for line.

    Line-based like :func:`point_embedding_at`, and checked the same way: the
    result is parsed back and must read exactly as asked, and equal to the
    original everywhere else, or the file is left as it was. The write is
    atomic (:func:`_replace_bytes`).

    Complexity: ``O(file bytes + len(chain) + len(keys))``.

    Args:
        config_path: The configuration to rewrite in place.
        chain: The gate models (``name``, ``min_confidence``), in chain order.
        keys: ``(key, value)`` string pairs to set in ``[code_review]``.

    Raises:
        HarnessError: When the file cannot be read, parsed or written, has no
            ``[code_review]`` table header, a key is not a bare TOML key
            (``[A-Za-z0-9_-]+``), names a chain key (``model``,
            ``min_confidence``, ``fallback``) or is repeated, or the rewrite
            would read back other than asked.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pathlib.Path(tmp) / "magi.toml"
        ...     _ = path.write_text('[code_review]\\nmodel = "a"\\n')
        ...     rewrite_code_review(path, (), (("context_file", "c.md"),))
        ...     path.read_text().splitlines()
        ['[code_review]', 'context_file = "c.md"', 'model = "a"']
    """
    replacements = _code_review_replacements(chain, keys)
    try:
        text = pathlib.Path(config_path).read_text(encoding="utf-8")
        before = tomllib.loads(text)
    except (OSError, UnicodeError, tomllib.TOMLDecodeError) as exc:
        raise HarnessError("could not read %s to rewrite its [code_review]: %s" % (config_path, exc)) from exc
    pending = dict(replacements)
    lines, current, header_at = [], None, None
    for original in text.splitlines():
        header = table_header(original)
        if header is not None:
            current = header
            if chain and header == _CODE_REVIEW_FALLBACK_TABLE:
                continue
            lines.append(original)
            if header == _CODE_REVIEW_TABLE:
                header_at = len(lines)
            continue
        if chain and current == _CODE_REVIEW_FALLBACK_TABLE:
            # The old fallback table's body goes with its header, up to the next header.
            continue
        key = _line_key(original) if current == _CODE_REVIEW_TABLE else ""
        if key in pending:
            replacement = pending.pop(key)
            if replacement is not None:
                lines.append(replacement)
            continue
        lines.append(original)
    if header_at is None or not isinstance(before.get(_CODE_REVIEW_KEY), dict):
        raise HarnessError("%s has no [code_review] table for the scripted gate chain" % config_path)
    lines[header_at:header_at] = [line for line in pending.values() if line is not None]
    for model in chain[1:]:
        lines.append(_CODE_REVIEW_FALLBACK_TABLE)
        lines.extend("%s = %s" % (name, _toml_string(value) if isinstance(value, str) else repr(value))
                     for name, value in _chain_entry(model).items())
    rewritten = "\n".join(lines) + "\n"
    try:
        after = tomllib.loads(rewritten)
    except tomllib.TOMLDecodeError as exc:
        raise HarnessError("rewriting %s's [code_review] gave a file that is not TOML (%s); it is left "
                           "as it was" % (config_path, exc)) from exc
    section = after.get(_CODE_REVIEW_KEY, {})
    expected = {key: value for key, value in keys}
    if chain:
        head = _chain_entry(chain[0])
        expected.update(model=head["model"], fallback=[_chain_entry(model) for model in chain[1:]])
    read_back = {key: section.get(key, [] if key == "fallback" else None) for key in expected}
    head_threshold = section.get("min_confidence") if chain else None
    if (read_back != expected
            or (chain and head_threshold != _chain_entry(chain[0]).get("min_confidence"))
            or _without_code_review_keys(before, replacements) != _without_code_review_keys(after, replacements)):
        raise HarnessError("rewriting %s's [code_review] would not read back as the script asked; it is "
                           "left as it was" % config_path)
    _replace_bytes(config_path, rewritten.encode("utf-8"), "rewrite %s's [code_review]" % config_path)


AUTODETECT_EMBEDDING_DIM = 768
"""Vector size a scripted embedder answers with when ``[embedding].dim`` is 0.

``dim = 0`` makes the product take the size from the first response (``src/memory/embedding.rs``), so
any positive size works there; 768 is the size the product documents as its default
(``src/memory/config.rs``, "documented default dim = 768") and the one the default embedder
``nomic-embed-text-v2-moe`` (``DEFAULT_EMBEDDING_MODEL``) produces, so vectors already stored by a
real embedder in the copied ``.magi`` database keep matching.
"""


def embedding_dim(config_path) -> int:
    """The ``[embedding].dim`` of the ``magi.toml`` at *config_path*.

    Args:
        config_path: The configuration to read.

    Returns:
        int: The embedder's vector dimension, at least 1. A positive ``dim``
        is returned as written; ``dim = 0`` (the product's autodetect
        setting, which ``magi init`` writes) gives
        :data:`AUTODETECT_EMBEDDING_DIM`.

    Raises:
        HarnessError: When the file cannot be read or parsed, or ``dim`` is
            absent, negative, a boolean or not an integer.
    """
    table = _parsed_config(config_path).get("embedding")
    dim = table.get("dim") if isinstance(table, dict) else None
    if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
        raise HarnessError("%s has no non-negative integer [embedding].dim, only %r" % (config_path, dim))
    return dim or AUTODETECT_EMBEDDING_DIM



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
