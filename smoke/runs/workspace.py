# Author: Julian Bolivar
# Version: 0.28.1
# Date: 2026-12-15

"""The filesystem and git side of a run: links, copies without links, removal, git.

Everything here touches a directory the harness owns or reads: refusing a
link before following it, opening and listing a file or directory only when it
is still the entry that was checked, copying ``.magi`` without links, removing
a tree that a read-only file would otherwise keep alive, and running git with
an environment the harness decided rather than inherited.

It is the lowest layer of :mod:`smoke.runs`: it imports no other submodule, so
the bounded log reads (:mod:`smoke.runs.capture`) and the run executor
(:mod:`smoke.runs.core`) build on it without a cycle. Scenarios never import it;
they reach these names through the :mod:`smoke.runs` facade.
"""

import dataclasses
import itertools
import os
import pathlib
import shutil
import stat
import string
import subprocess
import sys

from smoke.env import MAGI_DIR_NAME
from smoke.errors import HarnessError


@dataclasses.dataclass(frozen=True)
class Commit:
    """A setup step: files written into the review workspace and committed, exactly them.

    Attributes:
        files: Workspace-relative ``(path, content)`` pairs.
        message: The commit message.
    """

    files: tuple[tuple[str, bytes], ...]
    message: str = "smoke setup"


#: Where the product writes its logs, relative to a workspace root. The one
#: definition: :mod:`smoke.logs` re-exports it, because it imports
#: :mod:`smoke.runs` and the package cannot import it back.
LOG_DIR_PARTS = (MAGI_DIR_NAME, "logs")

#: The git query the product's own enumeration is built on; the harness runs
#: it before a review so an input git cannot see is the harness's failure.
GIT_VISIBLE_QUERY = ("ls-files", "--others", "--exclude-standard", "-z")

#: The untracked files ``.gitignore`` excludes: what :func:`verify_hidden`
#: requires every hidden path of a run to be.
GIT_IGNORED_QUERY = ("ls-files", "--others", "--ignored", "--exclude-standard", "-z")

#: The ``-c`` settings of every git call the harness makes, the subset of the
#: product's ``NEUTRAL_GIT_CONFIG`` (``src/system/review_git.rs``) that applies
#: to ``init`` and ``ls-files``: no filesystem monitor and no hooks. The rest of
#: that list shapes diffs and fetches, which the harness never runs.
HARNESS_GIT_CONFIG = ("core.fsmonitor=false", "core.hooksPath=/dev/null")

#: The prefix of the environment variables that select or configure a git
#: repository (``GIT_DIR``, ``GIT_WORK_TREE``, ``GIT_INDEX_FILE``,
#: ``GIT_CONFIG_*``...). The product starts git from an allowlisted environment
#: that carries none of those, so the harness drops every one.
GIT_ENV_PREFIX = "GIT_"

#: Every ``GIT_*`` variable the product's git runs DO carry: the two its tool
#: allowlist inherits (``TOOL_ENV_ALLOWLIST``, ``src/tools/proc_group.rs``)
#: and the three its scrubbed spawn sets (``src/system/review_git.rs``). None
#: changes what :data:`GIT_VISIBLE_QUERY` lists: ``GIT_EXEC_PATH`` only says
#: where git's helpers live, ``GIT_TEMPLATE_DIR`` only feeds ``git init``
#: (the harness's, which drops it; the product never runs ``init``),
#: ``GIT_NO_LAZY_FETCH`` only stops a partial clone fetching, and
#: ``GIT_LITERAL_PATHSPECS`` only reads a pathspec, which the query has none
#: of, and ``GIT_GRAFT_FILE`` only changes commit ancestry, which a listing of
#: the index and the working tree never reads. So :func:`git_env` drops them
#: with the rest. The operator's own configuration variables are a separate set
#: (:data:`PRODUCT_OPERATOR_GIT_VARIABLES`), which :func:`git_env` forwards
#: because the product does. ``test_rust_sync.py`` fails when the product's set
#: moves, so a new variable is assessed here.
PRODUCT_GIT_VARIABLES = frozenset({"GIT_EXEC_PATH", "GIT_TEMPLATE_DIR",
                                   "GIT_NO_LAZY_FETCH", "GIT_LITERAL_PATHSPECS",
                                   "GIT_GRAFT_FILE"})

#: The ``GIT_*`` variables the product forwards from the operator's environment
#: to the review's git (``OPERATOR_GIT_LOCATION_ENV``, ``src/system/review_git.rs``,
#: since v0.27.0). They locate or add git configuration, so a
#: ``core.excludesFile`` set through them changes what git lists; the harness
#: forwards them too (REQ-T15 b) so its visibility check sees what the product
#: sees. ``test_rust_sync.py`` fails when the product's list moves.
PRODUCT_OPERATOR_GIT_VARIABLES = frozenset({"GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM",
                                            "GIT_CONFIG_NOSYSTEM", "GIT_CONFIG_PARAMETERS",
                                            "GIT_CONFIG_COUNT"})

#: The prefixes of the ``GIT_CONFIG_KEY_<n>`` / ``GIT_CONFIG_VALUE_<n>`` pairs
#: the product forwards for each ``n`` below the count.
PRODUCT_OPERATOR_GIT_PREFIXES = ("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")

#: The most config pairs the product forwards whatever the count says
#: (``MAX_OPERATOR_GIT_CONFIG_ENTRIES``); copied, and checked by
#: ``test_rust_sync.py``.
PRODUCT_MAX_OPERATOR_GIT_CONFIG_ENTRIES = 64

#: The largest value the product's ``usize`` count parse accepts (64-bit
#: target); a larger count reads as 0 there, so it does here.
_USIZE_MAX = 2**64 - 1

#: The digits of :data:`_USIZE_MAX`. A count longer than this once its leading
#: zeros are gone exceeds it, so it is skipped before ``int()``, which refuses
#: a string past ``sys.get_int_max_str_digits()`` (4300 by default).
_USIZE_MAX_DIGITS = len(str(_USIZE_MAX))

#: The count variable whose value bounds the forwarded pairs.
_GIT_CONFIG_COUNT_VARIABLE = "GIT_CONFIG_COUNT"


def git_command(workspace, *args) -> list[str]:
    """The command line of a harness git call run inside *workspace*.

    Args:
        workspace: The directory git runs in (``-C``).
        *args: The git subcommand and its arguments.

    Returns:
        list: ``git -C <workspace>``, the :data:`HARNESS_GIT_CONFIG` settings,
        then *args*.
    """
    command = ["git", "-C", str(workspace)]
    for setting in HARNESS_GIT_CONFIG:
        command += ["-c", setting]
    return command + list(args)


def git_env() -> dict[str, str]:
    """The environment of a harness git call: this process's, without git's own.

    An inherited ``GIT_DIR`` or ``GIT_WORK_TREE`` would point git at another
    repository, so the visibility check could approve an input other than the
    one the product sees, and ``git init`` could initialise somewhere else;
    those stay out. The operator's configuration variables are the exception:
    the product forwards them to the review's git (REQ-T15 b), so the harness
    does too, or a ``core.excludesFile`` set there would make the two disagree
    about what is visible. Entries follow the product's rule: the count is read
    as ASCII digits only (else 0), capped at
    :data:`PRODUCT_MAX_OPERATOR_GIT_CONFIG_ENTRIES`.

    Returns:
        dict: ``os.environ`` without any variable starting with
        :data:`GIT_ENV_PREFIX`, except :data:`PRODUCT_OPERATOR_GIT_VARIABLES`
        and the ``GIT_CONFIG_KEY_<n>``/``GIT_CONFIG_VALUE_<n>`` pairs below
        the count. ``XDG_CONFIG_HOME`` is not a ``GIT_*`` name and always stays.
    """
    count_text = os.environ.get(_GIT_CONFIG_COUNT_VARIABLE, "")
    count = 0
    # MAGI FIX (S6 A loop4): the product's usize parse accepts leading zeros at any length, so the
    # length bound applies to the significant digits only.
    significant = count_text.lstrip("0") or "0"
    if count_text.isascii() and count_text.isdigit() and len(significant) <= _USIZE_MAX_DIGITS:
        count = int(significant)
        if count > _USIZE_MAX:
            count = 0  # the product's usize parse fails and reads 0
    forwarded = set(PRODUCT_OPERATOR_GIT_VARIABLES)
    for n in range(min(count, PRODUCT_MAX_OPERATOR_GIT_CONFIG_ENTRIES)):
        forwarded.update(prefix + str(n) for prefix in PRODUCT_OPERATOR_GIT_PREFIXES)
    return {name: value for name, value in os.environ.items()
            if name in forwarded or not name.upper().startswith(GIT_ENV_PREFIX)}

#: Seconds the harness gives each git command it runs.
GIT_TIMEOUT_S = 60


def _error_detail(exc: BaseException) -> str:
    """The text of *exc*, with the stderr a subprocess error captured.

    ``CalledProcessError`` and ``TimeoutExpired`` keep the child's stderr on
    the exception but leave it out of ``str()``, so a harness error built from
    ``str(exc)`` alone loses the child's own reason.

    Args:
        exc: The error to describe.

    Returns:
        str: ``str(exc)``, then ``": <stderr>"`` when the error carries a
        non-empty captured stderr, decoded as UTF-8 with replacement.

    Example:
        >>> _error_detail(subprocess.CalledProcessError(1, "git", stderr=b"bad"))
        "Command 'git' returned non-zero exit status 1.: bad"
    """
    stderr = getattr(exc, "stderr", None)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    stderr = (stderr or "").strip()
    return "%s: %s" % (exc, stderr) if stderr else str(exc)


def visible_paths(workspace) -> frozenset[str]:
    """The paths git, run from *workspace*, lists as the product would.

    The product enumerates a directory with ``git ls-files --others
    --exclude-standard`` (:data:`GIT_VISIBLE_QUERY`), so a file this query does
    not list is invisible to a review.

    Complexity: ``O(output bytes)``.

    Args:
        workspace: The review workspace (a git repository of its own).

    Returns:
        frozenset[str]: The listed paths, ``/``-separated and relative to
        *workspace*. The empty string the ``-z`` terminator leaves is dropped.

    Raises:
        HarnessError: If git cannot be run or fails.
    """
    return _git_listing(workspace, GIT_VISIBLE_QUERY)


def ignored_paths(workspace) -> frozenset[str]:
    """The untracked paths git, run from *workspace*, reports as ignored.

    A tracked file is never in this set, whatever ``.gitignore`` says, and
    neither is a path that does not exist (:data:`GIT_IGNORED_QUERY`).

    Complexity: ``O(output bytes)``.

    Args:
        workspace: The review workspace (a git repository of its own).

    Returns:
        frozenset[str]: The listed paths, ``/``-separated and relative to
        *workspace*.

    Raises:
        HarnessError: If git cannot be run or fails.
    """
    return _git_listing(workspace, GIT_IGNORED_QUERY)


def _git_listing(workspace, query) -> frozenset[str]:
    """Run a NUL-separated ``git ls-files`` *query* from *workspace*.

    Complexity: ``O(output bytes)``.

    Args:
        workspace: The review workspace (a git repository of its own).
        query: The ``git`` arguments, ending in ``-z``.

    Returns:
        frozenset[str]: The listed paths; the empty string the ``-z``
        terminator leaves is dropped.

    Raises:
        HarnessError: If git cannot be run or fails.
    """
    try:
        # MAGI FIX (S6 loop 6): git ran with the harness's own environment, so
        # an inherited GIT_DIR inspected another repository (F1a-c2).
        done = subprocess.run(
            git_command(workspace, *query), env=git_env(),
            capture_output=True, timeout=GIT_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HarnessError("could not run git in %s: %s" % (workspace, exc)) from exc
    if done.returncode != 0:
        raise HarnessError("git failed in %s: %s" % (
            workspace, done.stderr.decode("utf-8", errors="replace").strip()))
    return frozenset(path for path in
                     done.stdout.decode("utf-8", errors="replace").split("\0")
                     if path)


def verify_visible(workspace, paths) -> None:
    """Check that git, run from *workspace*, lists every path of *paths*.

    A file :func:`visible_paths` does not list is invisible to a review. That
    is a fact about the harness's workspace and not a product verdict, so it
    raises the harness error (exit 3) instead of letting a scenario report
    ``FAIL`` over an input the product never saw.

    Complexity: ``O(output bytes)``.

    Args:
        workspace: The review workspace (a git repository of its own).
        paths: Workspace-relative paths that must be visible, ``/``-separated.

    Raises:
        HarnessError: If git fails, or lists fewer than all of *paths*.
    """
    listed = visible_paths(workspace)
    hidden = [path for path in paths if path not in listed]
    if hidden:
        raise HarnessError(
            "git cannot see the review input %s in %s; an ignore rule hides "
            "it from the product too" % (", ".join(hidden), workspace))


def verify_hidden(workspace, paths) -> None:
    """Check that git, run from *workspace*, reports every path of *paths* as ignored.

    A run that exercises an ignored rules file proves nothing unless git
    really ignores the file. The check is positive: a path git does not report
    as ignored (visible, tracked, or never written) is a fact about the
    harness's workspace and raises the harness error (exit 3), as
    :func:`verify_visible` does.

    Complexity: ``O(output bytes)``.

    Args:
        workspace: The review workspace (a git repository of its own).
        paths: Workspace-relative paths that must be hidden, ``/``-separated.

    Raises:
        HarnessError: If git fails, or does not report any of *paths* as ignored.
    """
    ignored = ignored_paths(workspace)
    shown = [path for path in paths if path not in ignored]
    if shown:
        raise HarnessError(
            "git does not report %s as ignored in %s, which the run needs hidden by .gitignore"
            % (", ".join(shown), workspace))


#: Upper-case ASCII letters to their lower-case forms, and nothing else.
_ASCII_LOWER = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)

#: What the product trims off the end of a path component before comparing.
TRIMMED_TRAILING = ". "


def same_product_name(component: str, name: str) -> bool:
    """Whether *component* names *name* under the product's spelling rule.

    The product (``is_never_reviewed`` in ``src/review/source.rs``) trims
    trailing ``.`` and `` `` and compares ASCII-case-insensitively, as Windows
    resolves ``.MAGI`` and ``.magi.`` to ``.magi``. Only ASCII letters fold:
    ``str.lower`` would also fold letters such as the Kelvin sign.

    Args:
        component: One path component, as listed.
        name: The lower-case name it is compared with.

    Returns:
        bool: ``True`` when the two name the same entry for the product.

    Example:
        >>> same_product_name(".MAGI.", ".magi"), same_product_name(".magic", ".magi")
        (True, False)
    """
    return component.rstrip(TRIMMED_TRAILING).translate(_ASCII_LOWER) == name


def protected_candidates(workspace) -> tuple[str, ...]:
    """The ``.magi/`` paths git lists in *workspace*, as the product would see them.

    Args:
        workspace: The review workspace (a git repository of its own).

    Returns:
        tuple[str, ...]: The listed paths with any component that is
        ``.magi`` as the product spells it (:func:`same_product_name`), with
        ``/`` and ``\\`` both read as separators, as the product splits them;
        sorted.

    Raises:
        HarnessError: If git fails.
    """
    # MAGI FIX (S6 loop 9): S51 passed vacuously when an ignore rule hid
    # .magi/ from git and so from the product (F1a-c1, F1a-m2).
    # MAGI FIX (S6 loop 16): only an exact lowercase ".magi/" counted, while the
    # product folds ASCII case and trims trailing dots and spaces (F1a1-caspar).
    # MAGI FIX (S6 loop 18): only the first component was tested, while the
    # product's is_never_reviewed tests every one (F1a1-caspar).
    return tuple(sorted(
        path for path in visible_paths(workspace)
        if any(same_product_name(component, LOG_DIR_PARTS[0])
               for component in path.replace("\\", "/").split("/"))))


#: The repository the harness lives in, three levels above this file, resolved
#: the way ``smoke/__main__.py`` resolves it, so the scratch area it derives
#: lies lexically under this path. No component from here down to the review
#: workspace may be a link.
REPOSITORY_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


#: The reparse tag of a Windows junction (``IO_REPARSE_TAG_MOUNT_POINT``,
#: ``0xA0000003``). The ``stat`` module exports it on Windows since Python 3.8,
#: so it is set on the 3.11 floor (checked against a real junction by
#: ``test_a_junction_is_a_link_without_os_path_isjunction``); off Windows it is
#: ``None`` and ``os.lstat`` reports no ``st_reparse_tag``, so nothing is a
#: junction there. The constant comes from the C module ``_stat``, which
#: defines the ``IO_REPARSE_TAG_*`` names only on Windows; ``Lib/stat.py``
#: defines just the ``FILE_ATTRIBUTE_*`` ones on every platform (checked on
#: Linux with 3.13 and on Windows with 3.11 and 3.15, MAGI S6 loop 19).
JUNCTION_REPARSE_TAG = getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", None)


def _is_link(path) -> bool:
    """Whether *path* is a symlink or, on Windows, a junction.

    ``os.path.isjunction`` exists from Python 3.12. On the harness's 3.11
    floor the junction is read from the reparse tag ``os.lstat`` reports on
    Windows (``st_reparse_tag``, there since Python 3.8), so a junction is a
    link on every supported version.

    Args:
        path: The path to test, which need not exist.

    Returns:
        bool: ``True`` for a symlink or a junction.

    Raises:
        OSError: When the path exists and cannot be inspected (``os.lstat``);
            a missing path, or one under a file, is not a link.
    """
    if os.path.islink(path):
        return True
    is_junction = getattr(os.path, "isjunction", None)
    if is_junction is not None:
        return bool(is_junction(path))
    # MAGI FIX (S6 loop 13): on 3.11 a junction read as an ordinary directory,
    # so copytree and rmtree went through it (F1a-m3, F1a-b2, F1a-c2).
    if JUNCTION_REPARSE_TAG is None:
        return False
    try:
        tag = getattr(os.lstat(path), "st_reparse_tag", 0)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return tag == JUNCTION_REPARSE_TAG


def _linked_component(base, relative):
    """The first link on the way from *base* down to ``base / relative``.

    *base* itself is not tested; callers pick it with
    :func:`_chain_from_repository`, so every component below the repository
    root is.

    Args:
        base: The directory the walk starts under.
        relative: The path below *base*, one or more components.

    Returns:
        pathlib.Path | None: The first component that is a symlink or a
        junction (see :func:`_is_link`), or ``None`` when there is none.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _linked_component(pathlib.Path(tmp), "a/b") is None
        True
    """
    path = pathlib.Path(base)
    for part in pathlib.PurePath(relative).parts:
        path = path / part
        if _is_link(path):
            return path
    return None


def _chain_from_repository(path) -> tuple[pathlib.Path, pathlib.PurePath]:
    """Where a link walk down to *path* starts, and the components it tests.

    A path under :data:`REPOSITORY_ROOT` (the scratch area always is) is
    walked from the repository root, so every component from there down,
    the scratch area included, is tested. The harness's scratch area is
    always under it, even in a checkout reached through a link: both this
    root and ``smoke/__main__.py``'s environment root are derived from the
    RESOLVED location of the package. Any other path (a test double's
    temporary scratch area) is walked from its own parent, so its last
    component is still tested; callers append what lies below it. The path
    is made absolute without resolving links: resolving would walk through
    the very link being looked for.

    Args:
        path: The path the walk ends at.

    Returns:
        tuple[pathlib.Path, pathlib.PurePath]: The untested base, and the path
        below it whose every component :func:`_linked_component` tests.

    Example:
        >>> base, below = _chain_from_repository(REPOSITORY_ROOT / "smoke" / "scratch")
        >>> base == REPOSITORY_ROOT, below.as_posix()
        (True, 'smoke/scratch')
    """
    absolute = pathlib.Path(os.path.abspath(path))
    try:
        return REPOSITORY_ROOT, absolute.relative_to(REPOSITORY_ROOT)
    except ValueError:
        return absolute.parent, pathlib.PurePath(absolute.name)


def _resolved(path, what: str) -> pathlib.Path:
    """*path* with every link and ``..`` resolved, or a harness error naming *what*.

    MAGI FIX (S6 loop 28): ``Path.resolve`` raises :class:`RuntimeError` on a
    symlink loop (an :class:`OSError` from Python 3.13) and an
    :class:`OSError` on a component it cannot inspect, and the executor
    called it outside every guard, so the run ended in a traceback instead of
    a named harness failure (F1a1-caspar).

    Args:
        path: The path to resolve; it need not exist.
        what: What the path is, for the message.

    Returns:
        pathlib.Path: The resolved path.

    Raises:
        HarnessError: When the path cannot be resolved.
    """
    try:
        return pathlib.Path(path).resolve()
    except (OSError, RuntimeError) as exc:
        raise HarnessError("could not resolve %s %s: %s" % (what, path, exc)) from exc


def _linked_ancestor(path):
    """The first link from the repository root down to *path*, *path* itself excluded.

    Args:
        path: A path whose parents must hold no link (:func:`_chain_from_repository`).

    Returns:
        pathlib.Path | None: The first linked component above *path*, or ``None``.

    Raises:
        OSError: When a component cannot be inspected.
    """
    base, below = _chain_from_repository(path)
    if len(below.parts) < 2:
        return None
    return _linked_component(base, below.parent)


def _walk_failed(error: OSError) -> None:
    """The ``onerror`` of :func:`_reject_links`'s walk: refuse what it cannot list.

    Args:
        error: The error ``os.walk`` met listing a directory.

    Raises:
        HarnessError: Always, naming the error.
    """
    raise HarnessError("refusing to copy the environment's .magi: could not "
                       "list a directory to check it for links: %s" % error)


def _reject_links(top) -> None:
    """Refuse a tree that holds a symlink, a junction or a hard-linked file, *top* included.

    The review workspace is copied from the environment's ``.magi``, and an
    entry pointing outside would put what it points at into the workspace
    the product reads. The environment never needs one, so any link is
    refused rather than copied as a link or followed. This is the check made
    before the old workspace is deleted; the copy itself
    (:func:`_copy_tree_without_links`) refuses the same entries again, so a
    link swapped in after this walk is refused there.

    Complexity: ``O(entries)``, at most :data:`MAX_COPIED_MAGI_ENTRIES`.

    Args:
        top: The directory to check.

    Raises:
        HarnessError: Naming the first link or hard-linked file found, a directory the walk
            could not list (a link inside it could not be ruled out), or a tree past
            :data:`MAX_COPIED_MAGI_ENTRIES` (the copy would refuse it too).
        OSError: When a link test itself fails; the executor turns it into a
            :class:`HarnessError`.
    """
    if _is_link(top):
        raise HarnessError("refusing to copy %s: it is a link" % top)
    # MAGI FIX (S6 loop 13): os.walk skipped a directory it could not list, so a
    # link inside it went unchecked; the walk now fails instead (F1a-c1).
    budget = MAX_COPIED_MAGI_ENTRIES
    for directory, dirs, files in os.walk(top, onerror=_walk_failed):
        # MAGI FIX (S6 A loop3): the walk had no entry cap while the copy it
        # precedes refused a tree past MAX_COPIED_MAGI_ENTRIES; it is counted
        # the same way here, every entry listed.
        budget -= len(dirs) + len(files)
        if budget < 0:
            raise HarnessError("refusing to copy %s: it holds more than %d "
                               "entries" % (top, MAX_COPIED_MAGI_ENTRIES))
        for name in dirs + files:
            path = os.path.join(directory, name)
            if _is_link(path):
                raise HarnessError(
                    "refusing to copy %s: %s is a link, and the review "
                    "workspace never follows one" % (top, path))
        # MAGI FIX (S6 loop 29): a hard link is a regular file to every link
        # test, so one to a file outside the environment was copied as that
        # file's bytes (F1a1b-caspar). The log capture already refused them.
        for name in files:
            path = os.path.join(directory, name)
            if os.lstat(path).st_nlink != 1:
                raise HarnessError("refusing to copy %s: %s is %s"
                                   % (top, path, HARD_LINKED))


#: Whether this platform's ``chmod`` can change a link itself rather than what
#: it points at (``follow_symlinks=False``): Windows from Python 3.13, macOS,
#: the BSDs. Read once, at import: the platform does not change mid-run.
_CHMOD_SKIPS_LINKS = os.chmod in os.supports_follow_symlinks

#: Whether :func:`_set_mode` can set a mode on a descriptor opened with
#: ``O_NOFOLLOW`` instead (Linux, where ``chmod`` follows every link).
_CHMOD_BY_DESCRIPTOR = hasattr(os, "O_NOFOLLOW") and os.chmod in os.supports_fd


def _set_mode(path, mode: int) -> None:
    """Set the mode of *path* without following a link that stands there now.

    MAGI FIX (S6 loop 27): :func:`_retry_writable` tested for a link and then
    changed the mode by path, so a link swapped in between had the mode of
    whatever it points at changed (F1a1-caspar). Where ``chmod`` can leave a
    link unfollowed (Windows from Python 3.13, macOS and the BSDs) it is told
    to; where it cannot but ``O_NOFOLLOW`` exists (Linux), the mode is set on
    a descriptor opened without following, so a link fails the open instead.
    Anywhere else (Windows before 3.13) ``chmod`` changes the link's own
    attribute and never what it points at.

    Args:
        path: The entry.
        mode: The new mode.

    Raises:
        OSError: When the mode cannot be set, a link at *path* included on
            Linux (``ELOOP``), or an entry that cannot be opened for reading.
    """
    if _CHMOD_SKIPS_LINKS:
        os.chmod(path, mode, follow_symlinks=False)
    elif _CHMOD_BY_DESCRIPTOR:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW
                             | getattr(os, "O_NONBLOCK", 0))
        try:
            os.chmod(descriptor, mode)
        finally:
            os.close(descriptor)
    else:
        os.chmod(path, mode)


def _retry_writable(func, path, error: BaseException) -> None:
    """The deletion error handler of :func:`_remove_tree`: retry once, writable.

    On Windows a read-only file (or directory) cannot be deleted, and
    :func:`shutil.copytree` keeps the read-only bit it copies, so one such
    entry would stop every later rebuild. The bit is cleared and the deletion
    retried once. A link is never touched: changing its mode would change
    what it points at, so the original error stands; and the mode is set by
    :func:`_set_mode`, which does not follow a link that replaced the entry
    after that test.

    The recovery is Windows-only in effect. On POSIX a deletion fails with
    :class:`PermissionError` because the PARENT directory is not writable,
    which a mode change of the entry does not fix, so the retry fails again
    and that error propagates; the executor reports it as a harness failure
    (exit 3). A directory is made ``0o700`` and a file ``0o600``: ``0o600``
    on a directory would drop its search bit.
    The harness writes every file of the workspace itself, so this is not
    expected to happen.

    Args:
        func: The function that failed (``os.unlink``, ``os.rmdir``...).
        path: The path it failed on.
        error: The error it raised.

    Raises:
        BaseException: *error* itself, for a link or anything other than a
            :class:`PermissionError`; whatever the retry raises otherwise.
    """
    if not isinstance(error, PermissionError) or _is_link(path):
        raise error
    is_directory = stat.S_ISDIR(os.lstat(path).st_mode)
    _set_mode(path, stat.S_IRWXU if is_directory else stat.S_IREAD | stat.S_IWRITE)
    func(path)


def _remove_tree(path) -> None:
    """Delete the tree at *path*, clearing a read-only bit that blocks it.

    ``shutil.rmtree`` takes the handler as ``onexc`` from Python 3.12 and as
    the deprecated ``onerror`` (with an ``exc_info`` triple) before it; both
    reach :func:`_retry_writable`. Links inside the tree are unlinked, never
    followed, as ``shutil.rmtree`` does on its own.

    Args:
        path: The tree to delete; it must not itself be a link (the caller
            refuses that first).

    Raises:
        OSError: When an entry cannot be deleted even writable.
    """
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=_retry_writable)
    else:
        shutil.rmtree(path, onerror=lambda func, failed, info:
                      _retry_writable(func, failed, info[1]))


#: Why :func:`_regular_files_without_links` leaves a link out.
LINK_NOT_FOLLOWED = "a link, not followed"

#: Why :func:`_regular_files_without_links` leaves out a fifo, socket or device.
NOT_A_REGULAR_FILE = "not a regular file, not read"

#: Why a capture leaves out a file that, once opened, is not the one the walk
#: listed (:func:`_open_listed`).
CHANGED_AFTER_LISTING = "changed after it was listed, not read"

#: Why a capture leaves out a file with more than one link. A hard link is a
#: regular file to every test and its identity is the one the walk lists, so
#: nothing else tells a link to a file outside the workspace from the run's
#: own log; the product never writes one.
HARD_LINKED = "a file with more than one link, not read"

#: The most entries one capture lists under ``.magi/logs``, files,
#: directories and links alike. The byte caps bound what is read, not what is
#: listed: a faulty product could write a vast number of empty files, each one
#: materialised as an entry at no captured byte. The runs scenarios inspect
#: write a few files, so this leaves them whole.
MAX_REVIEW_LOG_ENTRIES = 4096

#: The flags :func:`_open_listed` opens a log file with. ``O_NOFOLLOW`` and
#: ``O_NONBLOCK`` exist on POSIX only: there a link is refused by the open
#: itself and a fifo cannot block it. Windows has neither, so there the
#: identity check after the open is what refuses a swapped entry.
_LOG_OPEN_FLAGS = (os.O_RDONLY | getattr(os, "O_BINARY", 0)
                   | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))


def _identity(status) -> tuple[int, int]:
    """The device and file number of a stat result: what names one file.

    Args:
        status: An ``os.stat_result``.

    Returns:
        tuple[int, int]: ``(st_dev, st_ino)``. On Windows they are the volume
        serial number and the file index, which ``os.lstat`` and ``os.fstat``
        report alike.
    """
    return status.st_dev, status.st_ino


def _open_listed(path, expected):
    """Open the log file *path*, only if it is still the file *expected* names.

    MAGI FIX (S6 loop 19): the file was opened again by path, following
    whatever stood there by then, so a link (or a hard link) swapped in after
    the walk listed it had the harness read bytes outside the workspace
    (F1a1-balthasar).

    Args:
        path: The file to open.
        expected: Its ``(st_dev, st_ino)`` when it was checked
            (:func:`_identity`).

    Returns:
        io.BufferedReader: The open file, binary; the caller closes it.

    MAGI FIX (S6 loop 28): ``O_NOFOLLOW`` guards only the last component, so
    a directory above the file swapped for a link had the open follow it
    (F1a1-melchior); where descriptor-relative opens exist the file is
    opened through :func:`_open_anchored`, which refuses a link anywhere
    from the repository root down. A file with more than one link is refused
    too (:data:`HARD_LINKED`).

    Raises:
        OSError: When it cannot be opened (a link, on POSIX), or when the
            object opened is not a regular file or not *expected*, with
            :data:`CHANGED_AFTER_LISTING` as its text, or has more than one
            link, with :data:`HARD_LINKED`.
    """
    descriptor = (_open_anchored(path, _LOG_OPEN_FLAGS) if _ANCHORED_OPENS
                  else os.open(path, _LOG_OPEN_FLAGS))
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _identity(opened) != expected:
            raise OSError(CHANGED_AFTER_LISTING)
        if opened.st_nlink != 1:
            raise OSError(HARD_LINKED)
        return os.fdopen(descriptor, "rb")
    except BaseException:
        os.close(descriptor)
        raise


#: The flags :func:`_listed_directory` opens a nested log directory with on
#: POSIX: the open itself refuses a link, and the listing reads the directory
#: that was opened, never a path that may have changed since.
_DIRECTORY_OPEN_FLAGS = (os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
                         | getattr(os, "O_NOFOLLOW", 0))

#: Whether :func:`_listed_directory` can list a directory it holds open:
#: ``os.scandir`` takes a descriptor and ``O_NOFOLLOW`` exists (POSIX only).
_LISTS_BY_DESCRIPTOR = os.scandir in os.supports_fd and hasattr(os, "O_NOFOLLOW")

#: Whether the capture opens every component relative to its parent's
#: descriptor (:func:`_open_anchored`): POSIX, where ``os.open`` takes
#: ``dir_fd``. Windows has no such open; there the capture tests the chain by
#: path before and after each listing, and a link swapped onto a component
#: above ``.magi/logs`` between those tests can have the walk list, or a read
#: open, what it points at. The read then fails the identity the file was
#: listed with, and :meth:`RunExecutor._capture_review_log` tests the whole
#: chain once more after the read and drops the capture, so no byte from
#: behind such a link reaches a result; it may reach the harness's memory.
_ANCHORED_OPENS = _LISTS_BY_DESCRIPTOR and os.open in os.supports_dir_fd


def _open_anchored(path, flags: int) -> int:
    """Open *path* one component at a time, each relative to its parent's descriptor.

    MAGI FIX (S6 loop 28): ``O_NOFOLLOW`` guards only the last component of a
    path, so a directory above it swapped for a link had the open follow that
    link (F1a1-melchior). Here every component below the walk's untested base
    (:func:`_chain_from_repository`) is opened with ``O_NOFOLLOW``, relative to
    the directory opened before it, so a link anywhere on the way fails the
    open (``ELOOP``) and no later swap of a component already opened can
    redirect the rest. POSIX only (:data:`_ANCHORED_OPENS`).

    Args:
        path: The entry to open.
        flags: The flags for the last component; ``O_NOFOLLOW`` belongs in
            them when that component must not be a link.

    Returns:
        int: The open descriptor; the caller closes it.

    Raises:
        OSError: When a component cannot be opened, a link included.
    """
    base, below = _chain_from_repository(path)
    parts = below.parts
    if not parts:
        return os.open(base, flags)
    descriptor = os.open(base, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        for part in parts[:-1]:
            child = os.open(part, _DIRECTORY_OPEN_FLAGS, dir_fd=descriptor)
            # MAGI FIX (F1a1b): the child is the one held before the parent
            # is closed, so a failed close leaves the finally to close the
            # child instead of leaking it (and closing the parent twice).
            parent, descriptor = descriptor, child
            os.close(parent)
        return os.open(parts[-1], flags, dir_fd=descriptor)
    finally:
        os.close(descriptor)


def _unchanged_directory(path, expected) -> None:
    """Refuse *path* unless it is still the directory *expected* names, not a link.

    The chain above it is tested too (:func:`_linked_ancestor`): Windows lists
    by path, so a linked component above *path* would redirect the listing.

    Args:
        path: The directory to test.
        expected: Its :func:`_identity` when the walk listed it.

    Raises:
        OSError: When it, or a component above it, is a link
            (:data:`LINK_NOT_FOLLOWED`), when it is not a directory or another
            directory now (:data:`CHANGED_AFTER_LISTING`), or when it cannot
            be inspected.
    """
    if _linked_ancestor(path) is not None:
        raise OSError(LINK_NOT_FOLLOWED)
    status = os.lstat(path)
    if (_is_link(path) or not stat.S_ISDIR(status.st_mode)
            or _identity(status) != expected):
        raise OSError(CHANGED_AFTER_LISTING)


def _first_entries(listing, limit: int) -> list:
    """At most ``limit + 1`` ``(name, entry)`` pairs of the listing *listing*, which is closed.

    Args:
        listing: An ``os.scandir`` iterator.
        limit: The most entries the caller keeps; one more tells it there are more.

    Returns:
        list[tuple[str, os.DirEntry]]: The entries taken, in listing order.
    """
    try:
        return [(entry.name, entry) for entry in itertools.islice(listing, limit + 1)]
    finally:
        close = getattr(listing, "close", None)
        if close is not None:
            close()


def _listed_directory(path, expected, limit: int | None = None) -> list:
    """List the log directory *path*, only if it is still the one listed.

    MAGI FIX (S6 loop 25): an approved directory was listed later by path, and
    ``os.scandir`` follows a link, so one swapped in after its link test had
    the walk list, and the read open, what it points at (F1a1-caspar).

    On POSIX the directory is opened through :func:`_open_anchored`, so a link
    anywhere from the repository root down refuses the open; its identity is
    read from the open descriptor and the listing taken from it, so no later
    swap can redirect it. Each entry's identity is read relative to that
    descriptor while it is open. Windows can list only by path, so the
    directory and the chain above it are tested before and after the listing
    (:func:`_unchanged_directory`); see :data:`_ANCHORED_OPENS` for what is
    left.

    MAGI FIX (S6 loop 28): the listing was taken whole, so a directory with a
    vast number of entries was materialised at no captured byte
    (F1a1-melchior). At most ``limit + 1`` entries are taken.

    Args:
        path: The directory to list.
        expected: Its :func:`_identity` when its parent was listed, or
            ``None`` for the walk's root on POSIX, which the anchored open
            itself vouches for.
        limit: The most entries the caller keeps; ``None`` reads
            :data:`MAX_REVIEW_LOG_ENTRIES`.

    Returns:
        list[tuple[str, os.DirEntry, tuple | None]]: Each entry's name, the
        entry (whose ``is_dir``/``is_file`` with ``follow_symlinks=False``
        describe it as listed), and on POSIX its :func:`_identity`, read
        without following a link (``None`` when that failed, and always on
        Windows, where the caller reads it). One entry past *limit* means the
        directory holds more.

    Raises:
        OSError: When the directory cannot be opened or listed, or is not the
            one *expected* names (:data:`CHANGED_AFTER_LISTING`).
    """
    limit = MAX_REVIEW_LOG_ENTRIES if limit is None else limit
    if not _ANCHORED_OPENS:
        if expected is None:
            expected = _identity(os.lstat(path))
        _unchanged_directory(path, expected)
        entries = _first_entries(os.scandir(path), limit)
        _unchanged_directory(path, expected)
        return [(name, entry, None) for name, entry in entries]
    descriptor = _open_anchored(path, _DIRECTORY_OPEN_FLAGS)
    try:
        opened = os.fstat(descriptor)
        if not stat.S_ISDIR(opened.st_mode) or (
                expected is not None and _identity(opened) != expected):
            raise OSError(CHANGED_AFTER_LISTING)
        listed = []
        for name, entry in _first_entries(os.scandir(descriptor), limit):
            try:
                identity = _identity(entry.stat(follow_symlinks=False))
            except OSError:
                identity = None
            listed.append((name, entry, identity))
        return listed
    finally:
        os.close(descriptor)


#: How many bytes :func:`_read_at_most` asks for at a time.
READ_CHUNK_BYTES = 64 * 1024


def _name_under(root, path) -> str:
    """How a log entry is named: its ``/``-separated path below *root*.

    Args:
        root: The directory the walk started at.
        path: A path at or below *root*.

    Returns:
        str: *path* relative to *root*, or *root*'s own name for *root*.

    Example:
        >>> _name_under(pathlib.Path("logs"), pathlib.Path("logs/sub/a.log"))
        'sub/a.log'
    """
    relative = pathlib.Path(path).relative_to(root).as_posix()
    return pathlib.Path(root).name if relative == "." else relative


#: The most entries :func:`_copy_tree_without_links` copies, files and
#: directories alike. The environment's ``.magi`` holds a handful (the
#: configuration, the encrypted store and its journal files), so a tree past
#: this is not the environment the harness built and is refused rather than
#: copied without bound.
MAX_COPIED_MAGI_ENTRIES = 4096

#: The flags :func:`_copy_listed_file` creates a workspace file with: a new
#: file only, never through a link (``O_NOFOLLOW`` on POSIX).
_COPY_CREATE_FLAGS = (os.O_WRONLY | os.O_CREAT | os.O_EXCL
                      | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0))

#: The mode a copied file is created with before its own is applied: readable
#: and writable by the harness only, so its bytes are never exposed wider in
#: between.
_COPY_CREATE_MODE = 0o600

#: The mode a copied directory is created with before its own is applied,
#: once its contents are in.
_COPY_DIRECTORY_MODE = 0o700


def _copy_listed_file(source, target, expected) -> None:
    """Copy the regular file *source* to the new file *target*, only if it is the one listed.

    *source* is opened by :func:`_open_listed`, so a link, a hard link
    (:data:`HARD_LINKED`) or a file swapped in after the listing
    (:data:`CHANGED_AFTER_LISTING`) is refused, and the bytes copied are those
    of the file that was opened. *target* must not exist. Its mode is the
    source's, as :func:`shutil.copy2` kept it.

    Complexity: ``O(file size)``, :data:`READ_CHUNK_BYTES` held at once.

    Args:
        source: The file to copy.
        target: Where to write it; created, never overwritten.
        expected: The source's :func:`_identity` as listed.

    Raises:
        OSError: When either file cannot be opened, read or written, or the
            source is not the file listed.
    """
    with _open_listed(source, expected) as reader:
        mode = stat.S_IMODE(os.fstat(reader.fileno()).st_mode)
        with os.fdopen(os.open(target, _COPY_CREATE_FLAGS, _COPY_CREATE_MODE),
                       "wb") as writer:
            shutil.copyfileobj(reader, writer, READ_CHUNK_BYTES)
    _set_mode(target, mode)


def _copy_tree_without_links(source, destination, ignore) -> None:
    """Copy the directory *source* to the new directory *destination*, refusing every link.

    MAGI FIX (S6 loop 29): the workspace was copied with
    :func:`shutil.copytree` after a separate walk had checked the tree for
    links. They were two looks at the tree, and copytree follows whatever
    stands at a path when it copies it, so a link swapped in between (or a
    hard link, which no link test sees) put bytes from outside the
    environment in front of the product (F1a1b-melchior, F1a1b-caspar).

    Here the tree is walked and copied in one pass, with the machinery the
    log capture reads with: each directory is listed only while it is still
    the one its parent listed, never through a link
    (:func:`_listed_directory`), and each file is copied from the descriptor
    :func:`_copy_listed_file` opened, which refuses a link, a hard link and a
    file that is not the one listed. A link, a fifo, socket or device, an
    unlistable directory or a tree past :data:`MAX_COPIED_MAGI_ENTRIES` stops
    the copy. Modes are kept; a directory's own is applied after its
    contents, so a read-only one can still be filled.

    A copy that stops leaves what it had copied under *destination*: the
    caller owns that directory. The executor builds it inside the review
    workspace, which it removes whole before every build, and turns the
    failure into a :class:`HarnessError` (exit 3), so a partial tree is
    never reviewed and never outlives the next run.

    Complexity: ``O(entries + bytes)``.

    Args:
        source: The directory to copy; refused when it is itself a link.
        destination: Where to create the copy; it must not exist, its parent
            must.
        ignore: Called with a directory and the names listed in it, like the
            ``ignore`` argument of :func:`shutil.copytree`; the names it
            returns are not copied (:func:`_skip_top_level_logs`).

    Raises:
        HarnessError: Naming the link, hard link, changed or irregular entry,
            or the directory that could not be listed or was past the cap.
        OSError: When a directory or file cannot be created or written, which
            the executor turns into a :class:`HarnessError`.

    Example:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     source = pathlib.Path(tmp) / "src"
        ...     source.mkdir()
        ...     _ = (source / "a.toml").write_bytes(b"x")
        ...     _copy_tree_without_links(source, pathlib.Path(tmp) / "dst",
        ...                              lambda directory, names: set())
        ...     (pathlib.Path(tmp) / "dst" / "a.toml").read_bytes()
        b'x'
    """
    source = pathlib.Path(source)
    pending = [(source, pathlib.Path(destination), None)]
    modes, budget = [], MAX_COPIED_MAGI_ENTRIES
    while pending:
        current, target, expected = pending.pop()
        try:
            entries = _listed_directory(current, expected, budget)
        except OSError as exc:
            raise HarnessError("refusing to copy %s: %s could not be listed "
                               "as the directory checked: %s"
                               % (source, current, exc)) from exc
        if len(entries) > budget:
            raise HarnessError("refusing to copy %s: it holds more than %d "
                               "entries" % (source, MAX_COPIED_MAGI_ENTRIES))
        budget -= len(entries)
        target.mkdir(mode=_COPY_DIRECTORY_MODE)
        modes.append((target, stat.S_IMODE(os.lstat(current).st_mode)))
        skipped = ignore(str(current), [name for name, _, _ in entries])
        for name, entry, identity in entries:
            if name in skipped:
                continue
            path = current / name
            if _is_link(path):
                raise HarnessError("refusing to copy %s: %s is %s"
                                   % (source, path, LINK_NOT_FOLLOWED))
            listed = identity or _identity(os.lstat(path))
            if entry.is_dir(follow_symlinks=False):
                pending.append((path, target / name, listed))
            elif entry.is_file(follow_symlinks=False):
                try:
                    _copy_listed_file(path, target / name, listed)
                except OSError as exc:
                    raise HarnessError("refusing to copy %s: %s: %s"
                                       % (source, path, exc)) from exc
            else:
                raise HarnessError("refusing to copy %s: %s is %s"
                                   % (source, path, NOT_A_REGULAR_FILE))
    for directory, mode in reversed(modes):
        _set_mode(directory, mode)


def _skip_top_level_logs(magi_dir):
    """A copy filter that leaves out the ``logs`` directory of *magi_dir*.

    The name is matched as the product spells it (:func:`same_product_name`),
    so ``Logs`` or ``logs.`` is left out too.

    The review workspace is built from the environment's ``.magi``, whose
    ``logs/`` holds what earlier runs wrote. Leaving it out makes the log a
    review run captures exactly what that run wrote.

    Args:
        magi_dir: The ``.magi`` directory being copied.

    Returns:
        callable: The ``ignore`` argument of :func:`_copy_tree_without_links`.
    """
    top = os.path.normcase(os.path.abspath(magi_dir))

    def ignore(directory, names):
        if os.path.normcase(os.path.abspath(directory)) != top:
            return set()
        # MAGI FIX (S6 loop 16): an existing "Logs" is the product's log
        # directory on a case-insensitive file system, yet was copied as stale
        # history (F1a1-caspar).
        return {name for name in names
                if same_product_name(name, LOG_DIR_PARTS[1])}

    return ignore


def commit_files(workspace, commit: Commit) -> None:
    """Write *commit*'s files under *workspace* and commit exactly them.

    The workspace is the harness's own nested repository, so hooks and signing
    are off for these fixture commits (:data:`HARNESS_GIT_CONFIG`).

    Args:
        workspace: The review workspace, already a repository.
        commit: What to write and commit.

    Raises:
        HarnessError: When a path leaves *workspace*, or a write or git fails.
    """
    root = _resolved(workspace, "the review workspace")
    paths = [relative for relative, _ in commit.files]
    try:
        for relative, body in commit.files:
            target = _resolved(root / relative, "a setup file")
            if root not in target.parents:
                raise HarnessError("a setup commit names a file outside its workspace: %s" % relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        identity = ("-c", "user.name=smoke", "-c", "user.email=smoke@example.invalid",
                    "-c", "commit.gpgsign=false")
        # MAGI FIX (MS3 §6 loop16, R7a1): ``:(literal)`` keeps a glob character a plain one.
        literal = [":(literal)" + path for path in paths]
        for args in (("add", "--", *literal), identity + ("commit", "-q", "-m", commit.message)):
            subprocess.run(git_command(root, *args), check=True, env=git_env(),
                           capture_output=True, timeout=GIT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        raise HarnessError("could not commit %r in %s: %s"
                           % (commit.message, root, _error_detail(exc))) from exc
