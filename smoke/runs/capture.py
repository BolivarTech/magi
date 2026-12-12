# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Bounded reads of the product's log files.

A run's evidence is the product's own log directory, and the harness reads it
with a cap per file, a cap on the total and a cap on how many entries it lists,
refusing links and anything that changed between listing and opening. What
cannot be read is named, never skipped in silence.

Builds on :mod:`smoke.runs.workspace` for the link checks and the anchored
opens. Scenarios never import it; they reach these names through the
:mod:`smoke.runs` facade.
"""

import io  # noqa: F401 - the example of _read_at_most uses it
import os
import pathlib

from smoke.runs.workspace import (LINK_NOT_FOLLOWED, MAX_REVIEW_LOG_ENTRIES, NOT_A_REGULAR_FILE, READ_CHUNK_BYTES,
                                  _identity, _is_link, _linked_ancestor, _listed_directory, _name_under, _open_listed)


#: The largest run-log file :meth:`RunExecutor._capture_review_log` reads.
#: The review runs that scenarios inspect stop before any model call, so their
#: log is a few lines; a file this large means a faulty or hostile product,
#: and reading it whole could exhaust the harness before the scenario reports.
MAX_REVIEW_LOG_FILE_BYTES = 16 * 1024 * 1024

#: The most run-log bytes one capture keeps, over all files. Holds at least
#: one file of :data:`MAX_REVIEW_LOG_FILE_BYTES`.
MAX_REVIEW_LOG_TOTAL_BYTES = 64 * 1024 * 1024

#: Why a capture leaves out a file over :data:`MAX_REVIEW_LOG_FILE_BYTES`.
OVER_FILE_CAP = "larger than %d bytes, not read"

#: Why a capture leaves out a file once :data:`MAX_REVIEW_LOG_TOTAL_BYTES` is spent.
OVER_TOTAL_CAP = "past the %d byte capture total, not read"

#: Why a capture stops listing: the directory named holds entries past
#: :data:`MAX_REVIEW_LOG_ENTRIES`, which are neither listed nor read.
OVER_ENTRY_CAP = "more than %d entries under the log directory, the rest not listed"


def _regular_files_without_links(directory, refused, identities=None):
    """The files under *directory*, sorted, without descending into or reading a link.

    ``Path.rglob`` descends into a junction on Windows, and a file test follows
    a symlink, so neither bounds a walk to what is really under *directory*.
    This one lists each directory with :func:`_listed_directory` and tests
    every entry with :func:`_is_link` first.

    Complexity: ``O(entries)``, at most :data:`MAX_REVIEW_LOG_ENTRIES` listed
    in all; past that the walk stops and names the directory it stopped in.

    Args:
        directory: The directory to walk. It is listed like every nested
            directory (:func:`_listed_directory`), so a link there is refused
            and named, never listed; the chain above it is the caller's to
            test, as :meth:`RunExecutor._capture_review_log` does.
        refused: A list that receives ``"<path> (<why>)"``, *path* relative
            to *directory* (:func:`_name_under`), for each entry
            left out: a link (neither listed nor read), an entry that is
            neither a directory nor a regular file (a fifo, socket or device,
            never opened: reading a fifo can block), a directory that could
            not be listed, an entry whose test failed, or the directory where
            the entry cap (:data:`OVER_ENTRY_CAP`) stopped the walk.
        identities: A dict that receives, for each file returned, its
            :func:`_identity` as listed, so the read can refuse a file
            swapped in afterwards (:func:`_open_listed`). ``None`` records
            nothing.

    Returns:
        list[pathlib.Path]: The regular files found, in sorted path order.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = (pathlib.Path(tmp) / "a.log").write_bytes(b"x")
        ...     [p.name for p in _regular_files_without_links(tmp, [])]
        ['a.log']
    """
    root = pathlib.Path(directory)
    # MAGI FIX (S6 loop 15): entries were named by ``path.name``, so a nested
    # link lost the directory that says which one was left out (F1a1-b2).
    # A nested directory carries its identity from the listing of its parent,
    # so it is listed only while it is still that directory
    # (:func:`_listed_directory`).
    # MAGI FIX (S6 loop 27): the root was listed by path, so a link swapped
    # onto it after the caller's test was listed, and its files read, once
    # before the caller's second test dropped the capture (F1a1-melchior). The
    # root is listed the same way, which refuses a link.
    # MAGI FIX (S6 loop 28): the walk listed every entry whatever their number
    # (F1a1-melchior); it now stops at MAX_REVIEW_LOG_ENTRIES and names the
    # directory it stopped in, once.
    files, pending, budget = [], [(root, None)], MAX_REVIEW_LOG_ENTRIES
    stopped = False
    while pending:
        current, expected = pending.pop()
        try:
            entries = _listed_directory(current, expected, budget)
        except OSError as exc:
            refused.append("%s (%s)" % (_name_under(root, current), exc))
            continue
        if len(entries) > budget:
            refused.append("%s (%s)" % (_name_under(root, current),
                                        OVER_ENTRY_CAP % MAX_REVIEW_LOG_ENTRIES))
            entries, pending, stopped = entries[:budget], [], True
        budget -= len(entries)
        for name, entry, listed_identity in entries:
            path = current / name
            try:
                if _is_link(path):
                    refused.append("%s (%s)" % (_name_under(root, path),
                                                LINK_NOT_FOLLOWED))
                elif entry.is_dir(follow_symlinks=False):
                    if not stopped:
                        pending.append((path, listed_identity
                                        or _identity(os.lstat(path))))
                elif entry.is_file(follow_symlinks=False):
                    if identities is not None:
                        identities[path] = (listed_identity
                                            or _identity(os.lstat(path)))
                    files.append(path)
                else:
                    # MAGI FIX (S6 loop 16): a fifo, socket or device file was
                    # dropped unnamed, so a scenario could not tell it from a
                    # product that wrote nothing (F1a1-melchior).
                    refused.append("%s (%s)" % (_name_under(root, path),
                                                NOT_A_REGULAR_FILE))
            except OSError as exc:
                refused.append("%s (%s)" % (_name_under(root, path), exc))
    return sorted(files)


def _read_at_most(handle, limit: int) -> bytes:
    """Read the open file *handle*, stopping once it holds more than *limit* bytes.

    Args:
        handle: A binary file open for reading (:func:`_open_listed`).
        limit: The most bytes the caller can keep, at least 0.

    Returns:
        bytes: The whole file when it holds at most *limit* bytes; otherwise
        its first ``limit + 1`` bytes, which tell the caller it is over.

    Raises:
        OSError: When the file cannot be read.

    Example:
        >>> _read_at_most(io.BytesIO(b"12345"), 2), _read_at_most(io.BytesIO(b"12345"), 9)
        (b'123', b'12345')
    """
    chunks, held = [], 0
    while held <= limit:
        chunk = handle.read(min(READ_CHUNK_BYTES, limit + 1 - held))
        if not chunk:
            break
        chunks.append(chunk)
        held += len(chunk)
    return b"".join(chunks)


def _read_bounded(root, paths, refused, identities=None) -> list:
    """Read *paths* in order, within the per-file and total capture caps.

    MAGI FIX (S6 loop 16): every log file was read whole with no bound, so a
    huge or numerous log from a faulty product could exhaust the harness before
    the scenario reported ``CANNOT_TEST`` (F1a1-caspar).

    A file's size is read before the file is; one over
    :data:`MAX_REVIEW_LOG_FILE_BYTES`, or one that would take the capture past
    :data:`MAX_REVIEW_LOG_TOTAL_BYTES`, is named and not read. The read itself
    stops one byte past what is still allowed (:func:`_read_at_most`), because
    the file may have grown since its size was read, or still be growing: a
    file that turns out larger is named and dropped.

    MAGI FIX (S6 loop 17): the file was read whole after the size check, so a
    file that grew in between was held in memory unbounded (F1a1-caspar,
    F1a1-melchior, F1a1-balthasar).

    The size is read with ``os.lstat``, which never follows a link, and the
    file is opened only if it is still the file that was checked
    (:func:`_open_listed`): the one the walk listed when *identities* names
    it, otherwise the one ``os.lstat`` just saw.

    Complexity: ``O(bytes kept)``, at most :data:`MAX_REVIEW_LOG_TOTAL_BYTES`
    plus one chunk held at once.

    Args:
        root: The directory the files are named under (:func:`_name_under`).
        paths: The files to read, in the order they are kept.
        refused: A list that receives ``"<path> (<why>)"`` for each file that
            could not be read, was over a cap, or was not the file checked
            (:data:`CHANGED_AFTER_LISTING`).
        identities: Each path's :func:`_identity` as the walk listed it
            (:func:`_regular_files_without_links`), or ``None``.

    Returns:
        list[bytes]: The bytes of every file kept, in *paths* order.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = pathlib.Path(tmp) / "a.log"
        ...     _ = path.write_bytes(b"x")
        ...     _read_bounded(tmp, [path], [])
        [b'x']
    """
    kept, spent = [], 0
    for path in paths:
        name = _name_under(root, path)
        data = None
        try:
            checked = os.lstat(path)
            size = checked.st_size
            if (size <= MAX_REVIEW_LOG_FILE_BYTES
                    and spent + size <= MAX_REVIEW_LOG_TOTAL_BYTES):
                expected = (identities or {}).get(path, _identity(checked))
                with _open_listed(path, expected) as handle:
                    data = _read_at_most(handle, min(
                        MAX_REVIEW_LOG_FILE_BYTES,
                        MAX_REVIEW_LOG_TOTAL_BYTES - spent))
                size = len(data)
        except OSError as exc:
            refused.append("%s (%s)" % (name, exc))
            continue
        if size > MAX_REVIEW_LOG_FILE_BYTES:
            why = OVER_FILE_CAP % MAX_REVIEW_LOG_FILE_BYTES
        elif spent + size > MAX_REVIEW_LOG_TOTAL_BYTES:
            why = OVER_TOTAL_CAP % MAX_REVIEW_LOG_TOTAL_BYTES
        else:
            kept.append(data)
            spent += size
            continue
        refused.append("%s (%s)" % (name, why))
    return kept


#: The largest file :func:`read_log_files` reads from a log directory that is
#: read whole. The product writes one file per day, a few hundred KB in the
#: harness's environment; a file this large means a faulty or hostile product.
MAX_ENVIRONMENT_LOG_FILE_BYTES = 64 * 1024 * 1024

#: The most bytes one :func:`read_log_files` walk yields, over all files.
#: Holds the environment's whole history many times over, and at least one
#: file of :data:`MAX_ENVIRONMENT_LOG_FILE_BYTES`.
MAX_ENVIRONMENT_LOG_TOTAL_BYTES = 256 * 1024 * 1024


def _directory_chain_refusal(directory):
    """Why a read under *directory* must be dropped: it, or a component above it, is a link.

    Args:
        directory: The directory a walk read under.

    Returns:
        str | None: ``"<component> (<why>)"`` for the first linked component
        from the repository root down to *directory* itself, or for a test
        that failed; ``None`` when none is a link.
    """
    try:
        linked = _linked_ancestor(directory)
        if linked is None and _is_link(directory):
            linked = pathlib.Path(directory)
    except OSError as exc:
        return "%s (%s)" % (_name_under(directory, directory), exc)
    if linked is None:
        return None
    return "%s (%s)" % (linked, LINK_NOT_FOLLOWED)


def read_log_files(directory, unreadable, offsets=None):
    """Yield the bytes of each regular file under *directory*, in sorted path order, never through a link.

    For a log directory that is read whole, such as the persistent
    environment's ``.magi/logs`` (:func:`smoke.logs.scan`): the walk is
    :func:`_regular_files_without_links` and each file is opened by
    :func:`_open_listed`, so a link, a hard link or a file swapped after the
    listing is named, never read. The walk's entry cap
    (:data:`MAX_REVIEW_LOG_ENTRIES`) applies, and a directory past it is
    named in *unreadable*.

    MAGI FIX (S6 loop 28): ``smoke.logs.scan`` walked with ``rglob`` and read
    with ``read_bytes``, both of which follow a link (F1a1-melchior, the
    defect the review-log capture was fixed for).

    MAGI FIX (S6 loop 29): each file was read whole with no bound, so one huge
    file a faulty product wrote under the persistent directory exhausted the
    harness before a scenario could report it (F1a1b-melchior). A file is
    read only up to :data:`MAX_ENVIRONMENT_LOG_FILE_BYTES`, and the walk
    yields at most :data:`MAX_ENVIRONMENT_LOG_TOTAL_BYTES`; a file past
    either is named (:data:`OVER_FILE_CAP`, :data:`OVER_TOTAL_CAP`) and not
    yielded. Both caps sit far above what the environment writes, so a
    healthy one is read whole.

    Complexity: ``O(bytes yielded)``, one file of at most
    :data:`MAX_ENVIRONMENT_LOG_FILE_BYTES` held at a time.

    Args:
        directory: The directory to read.
        unreadable: A list that receives ``"<path> (<why>)"``, *path*
            relative to *directory*, for each entry left out or file that
            could not be read or was over a cap.
        offsets: For a file it names (by its path under *directory*, as
            :func:`_regular_files_without_links` builds it), where the read
            starts: the bytes before it are skipped and not counted. ``None``
            reads every file from its start.

    MAGI FIX (F1a1): Windows lists and opens by path, so a link swapped onto
    a component above *directory* during the read had a scenario see the
    bytes behind it; unlike :meth:`RunExecutor._capture_review_log`, nothing
    tested the chain again after reading. Each file's bytes are yielded only
    after the chain (:func:`_directory_chain_refusal`) is tested once more;
    when it fails, the refusal is named in *unreadable* and the walk stops,
    so nothing read since the last passing test is yielded.

    Yields:
        bytes: Each file's contents from its offset.
    """
    identities, spent = {}, 0
    files = _regular_files_without_links(directory, unreadable, identities)
    for path in files:
        limit = min(MAX_ENVIRONMENT_LOG_FILE_BYTES,
                    MAX_ENVIRONMENT_LOG_TOTAL_BYTES - spent)
        try:
            with _open_listed(path, identities[path]) as handle:
                handle.seek((offsets or {}).get(path, 0))
                data = _read_at_most(handle, limit)
        except OSError as exc:
            unreadable.append("%s (%s)" % (_name_under(directory, path), exc))
            continue
        refusal = _directory_chain_refusal(directory)
        if refusal is not None:
            unreadable.append(refusal)
            return
        if len(data) > limit:
            why = (OVER_FILE_CAP % MAX_ENVIRONMENT_LOG_FILE_BYTES
                   if limit == MAX_ENVIRONMENT_LOG_FILE_BYTES
                   else OVER_TOTAL_CAP % MAX_ENVIRONMENT_LOG_TOTAL_BYTES)
            unreadable.append("%s (%s)" % (_name_under(directory, path), why))
            continue
        spent += len(data)
        yield data
