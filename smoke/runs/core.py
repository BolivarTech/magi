# Author: Julian Bolivar
# Version: 0.28.1
# Date: 2026-12-15

"""The run definitions, their inputs and the executor, plus the module state.

``configure`` stores the binary, the environment and the configuration once
at startup; :func:`invoke` and :func:`attempt` are the only calls that reach the
binary, and :class:`RunExecutor` runs the shared definitions of
:data:`DEFINITIONS` with the inputs and the rewrites they declare.

The module state (``_binary``, ``_env``, ``_config``) lives here and only
here: the :mod:`smoke.runs` facade reads it on every access instead of binding
a copy, so a reconfigured run is never seen through a stale name. This is the
top layer of the package; it builds on every other submodule, and scenarios
reach it only through the facade.
"""

import contextlib
import dataclasses
import datetime
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time

from smoke.config import PLACEHOLDER_ENTRIES, ROTATION_MARKER
from smoke.env import MAGI_DIR_NAME, MAGI_TOML_NAME
from smoke.errors import HarnessError, PayloadTooSmall, ProductOutputError, TimedOut
from smoke.payload import PayloadBuilder
from smoke.product import ProductOutput, diagnose_counts
from smoke.secrets import PlantedSecret, mint_credential, scrub
from smoke.runs.workspace import (Commit, GIT_TIMEOUT_S, LINK_NOT_FOLLOWED, LOG_DIR_PARTS, _chain_from_repository,
                                  _copy_tree_without_links, _error_detail, _linked_ancestor, _linked_component,
                                  _reject_links, _remove_tree, _resolved, _skip_top_level_logs, commit_files,
                                  git_command, git_env, protected_candidates, verify_hidden, verify_visible)
from smoke.runs.capture import _read_bounded, _regular_files_without_links
from smoke.runs.loopback import (BACKEND_USER, ERROR_BACKEND_TOKEN, PASSWORD_PLACEHOLDER, RelayUnavailable,
                                 RequestBodies, RequestLog, USER_PLACEHOLDER, _BACKEND_KEY_VARIABLE,
                                 _BACKEND_URL_VARIABLE, _LOOPBACK_HOSTS, _NO_PROXY_VARIABLE, _PROVIDER_VARIABLE,
                                 _PROXY_VARIABLES, error_backend, model_counter, recording_relay,
                                 requests_past_the_probe)
from smoke.runs.config_surgery import (_restore, _staging_problems, changes_besides_endpoints, embedder_pointed_away,
                                       embedding_dim, endpoints_off_the_counter, point_config_at,
                                       relay_staging_problems, relay_upstream, rewrite_code_review)
from smoke.runs.scripted import (GateModel, MageReply, SCRIPTED_GATE_FAIL, SCRIPTED_GATE_KEEP, SCRIPTED_GATE_LEAN,
                                 SCRIPTED_WINDOW_TOKENS, SEATS, Script, ScriptedBackend, ScriptedRequest,
                                 ToolCall)


#: How the passphrase reaches the product. Never ``-p``: that is a global flag,
#: so it would ride in the archived command line of every run, and any process
#: on the machine can read a live one.
PASSPHRASE_VARIABLE = "MAGI_PASSPHRASE"

#: What a definition declares about the size of its prompt. The large one is
#: generated from the tree at a declared byte count; every other run carries a
#: prompt short enough to read.
PAYLOAD_SMALL = "small"
PAYLOAD_LARGE = "large"

#: The value R7 rotates the backend credential TO. It only has to DIFFER from
#: the real one: the scenario asserts that the local database still opens with
#: the same passphrase and that prior history survives, and for that the stored
#: value merely has to change. A second credential that actually authenticates
#: would add nothing to any assertion and one more secret to protect.
ROTATION_SENTINEL = b"smoke-harness-rotated-sentinel-value"

#: What is stored under :data:`~smoke.config.ROTATION_MARKER` while a rotation
#: is in flight. Nothing reads it -- the preflight recognises the rotation by
#: the entry's NAME, because the product never prints a stored value -- so this
#: exists only because ``vault set`` needs something to store.
ROTATION_MARKER_VALUE = b"a rotation was in flight when this was written"

_VAULT_SUBCOMMAND = "vault"
_SET_SUBCOMMAND = "set"
_REMOVE_SUBCOMMAND = "rm"
_FORCE_FLAG = "--force"

#: How long one vault call of the rotation is given, in seconds. It writes a
#: single row and touches no network.
VAULT_TIMEOUT_S = 60

_binary = None
_env = None
_config = None

#: What an archive label may keep: any other character, a path separator or a dot among them,
#: becomes ``_``, so no label (S13 builds some from words the product's help lists) can leave the
#: run directory. MAGI FIX (S6 B2 loop2).
_ARCHIVE_LABEL_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")

_UNCONFIGURED = (
    "smoke.runs was asked for %s before runs.configure ran; the module needs a "
    "binary, an environment and a configuration before a scenario can use it"
)


@dataclasses.dataclass(frozen=True)
class Attempt:
    """One invocation that either produced a capture or explained why it did not.

    The runner turns a raised ``ProductOutputError`` into a SINGLE finding for
    the whole scenario, which is right for a scenario built around one
    invocation and wrong for the eight autonomous ones: four assertions would
    collapse into one line and three of them would vanish from the report
    without anybody noticing they were never evaluated. A scenario that wants
    to keep reporting after an invocation dies asks for an Attempt instead.

    Attributes:
        output: The capture, or None when the invocation never completed.
        failure: Why it did not complete; empty when it did.
    """

    output: ProductOutput | None
    failure: str

    @property
    def ok(self) -> bool:
        """Whether there is a capture to assert on.

        Returns:
            True when the invocation completed, whatever its exit code. A
            non-zero exit is an answer, not a failure to answer.
        """
        return self.output is not None


def configure(binary, env, config) -> None:
    """Give the module the collaborators every invocation needs.

    Called once, by the wiring in ``__main__``. Anything that calls
    :func:`invoke` before this gets a named failure rather than an attribute
    error from somewhere deeper.

    Args:
        binary: The release binary under test.
        env: The persistent test environment, for the archive directory.
        config: The harness configuration.
    """
    global _binary, _env, _config
    _binary = binary
    _env = env
    _config = config


def reset_for_test() -> None:
    """Return the module to its unconfigured state.

    Exists for the harness's own tests: module state that cannot be cleared
    makes every test after the first depend on the order they ran in.
    """
    global _binary, _env, _config
    _binary = None
    _env = None
    _config = None


def repo_root():
    """The checkout the binary under test came from.

    Args:
        None.

    Returns:
        pathlib.Path: The repository root.

    Raises:
        HarnessError: If :func:`configure` has not run.
    """
    if _binary is None:
        raise HarnessError(_UNCONFIGURED % "the repository root")
    return pathlib.Path(_binary.repo_root)


def workspace_root():
    """The directory the product's ``-w`` should point at.

    It is the environment root and NOT ``env/.magi``: ``-w`` names the
    directory the walk-up starts from, and handing it the workspace itself is
    the mistake that makes a scenario resolve one level too deep.

    Args:
        None.

    Returns:
        pathlib.Path: The persistent environment's root.

    Raises:
        HarnessError: If :func:`configure` has not run.
    """
    if _env is None:
        raise HarnessError(_UNCONFIGURED % "the workspace root")
    return pathlib.Path(_env.root)


def scratch_root():
    """The fixture area for the scenarios that need a tree with no ``.magi/``.

    Created on demand, because a scenario that finds it missing after somebody
    cleaned up by hand should still run rather than report the harness's own
    tidiness as a product defect. The environment does the creating, so the
    directory comes back with its self-protecting ignore rule rather than as a
    bare ``mkdir`` whose contents the next ``git status`` would report.

    Args:
        None.

    Returns:
        pathlib.Path: The scratch area beside the environment, existing.

    Raises:
        HarnessError: If :func:`configure` has not run, or the directory cannot
            be created (``Environment.prepare_scratch`` already raises it typed,
            with the ``OSError`` as its cause, so no ``try`` is needed here).
    """
    if _env is None:
        raise HarnessError(_UNCONFIGURED % "the scratch area")
    _env.prepare_scratch()
    return pathlib.Path(_env.scratch_dir)


def passphrase():
    """The environment's vault passphrase.

    A scenario needs it to open the product's database, and it travels to the
    child in ``MAGI_PASSPHRASE`` -- never in ``-p``, which is a global flag and
    would ride in a command line any process on the machine can read.

    Args:
        None.

    Returns:
        str: The configured passphrase.

    Raises:
        HarnessError: If :func:`configure` has not run.
    """
    if _config is None:
        raise HarnessError(_UNCONFIGURED % "the vault passphrase")
    return _config.passphrase


def payload_floor():
    """The token floor S8 asserts the large run's input against.

    Read off the CONFIGURATION rather than imported from
    :mod:`smoke.config`'s defaults: ``[payload].token_floor`` is overridable in
    ``smoke.toml``, and a scenario comparing against the built-in default would
    silently ignore an operator who moved it -- the second source of truth that
    disagrees the first time somebody changes a setting.

    Args:
        None.

    Returns:
        int: The configured floor, in tokens.

    Raises:
        HarnessError: If :func:`configure` has not run.
    """
    if _config is None:
        raise HarnessError(_UNCONFIGURED % "the payload token floor")
    return _config.payload_token_floor


def payload_target():
    """How many bytes the large payload is declared to be.

    Args:
        None.

    Returns:
        int: The configured size, in bytes.

    Raises:
        HarnessError: If :func:`configure` has not run.
    """
    if _config is None:
        raise HarnessError(_UNCONFIGURED % "the payload size")
    return _config.payload_target_bytes


def archive_root():
    """Where this run's invocations were archived, or ``None`` if unconfigured.

    The archive is the third channel S10 searches, and it is the one a reader
    keeps. What is written there is SCRUBBED, so a secret found in it is one
    the scrubber was never told about -- exactly the case worth reporting
    rather than the case worth hiding.

    Returns:
        pathlib.Path | None: The directory, or None before :func:`configure`.
    """
    if _env is None:
        return None
    return pathlib.Path(_env.runs_dir)


def attempt(argv, stdin=None, *, timeout_s, label, planted=(), cwd=None,
            env=None):
    """Invoke the product, returning the capture or the reason there is none.

    Args:
        argv: Arguments for the product, without the program name.
        stdin: Bytes to write to the child's standard input, or ``None``.
        timeout_s: Wall clock the invocation may take.
        label: What to call this invocation in the archive.
        planted: The secrets this invocation put in front of the product.
        cwd: The directory to run the product in, or ``None``.
        env: Variables to overlay on the harness's own environment.

    Returns:
        Attempt: The capture, or the failure that replaced it.

    Raises:
        HarnessError: If :func:`configure` has not run. A harness that was
            never wired is not a verdict on the product, so it is NOT folded
            into the returned failure.
    """
    try:
        output = invoke(argv, stdin, timeout_s=timeout_s, label=label,
                        planted=planted, cwd=cwd, env=env)
    except ProductOutputError as exc:
        return Attempt(output=None, failure=str(exc))
    return Attempt(output=output, failure="")


def invoke(argv, stdin=None, *, timeout_s, label, planted=(), cwd=None,
           env=None):
    """Run the product once, return the capture raw, archive it scrubbed.

    The order of those last two is the point, and half the fix: assertions run
    over the **in-memory capture at full fidelity**, and only what reaches disk
    is scrubbed. Scrubbing first would weaken the security scenarios into empty
    greens -- they would be searching text the harness had already cleaned.

    Args:
        argv: Arguments for the product, without the program name.
        stdin: Bytes to write to the child's standard input, or ``None``.
        timeout_s: Wall clock the invocation may take.
        label: What to call this invocation in the archive.
        planted: The :class:`~smoke.secrets.PlantedSecret` values this
            invocation put in front of the product. The scrubber removes what
            it is told about and nothing else, so an undeclared secret is
            written to the archive in clear.
        cwd: The directory to run the product in, or ``None`` for the
            harness's own. Never a ``chdir``: one process runs every scenario
            in turn, so a directory changed for one of them stays changed for
            the next.
        env: Variables to overlay on the harness's own environment. This is how
            ``MAGI_PASSPHRASE`` reaches the product, and how S15 hands it a
            blank one.

    Returns:
        ProductOutput: The capture, unscrubbed.

    Raises:
        HarnessError: If :func:`configure` has not run.
        ProductOutputError: If the product could not be started, or did not
            finish inside *timeout_s*. A scenario with several assertions
            should call :func:`attempt` instead, which returns that failure
            rather than raising it.
    """
    # MAGI FIX (S6 B2 loop1): the configuration too, which the archive needs for the passphrase:
    # without it the product ran and only then did the archive fail.
    if _binary is None or _env is None or _config is None:
        raise HarnessError(
            "runs.invoke was called before runs.configure; the module needs a "
            "binary, an environment and a configuration before it can reach the product"
        )
    try:
        output = _binary.invoke(argv, stdin=stdin, env=env, timeout=timeout_s,
                                cwd=cwd)
    except TimedOut as expired:
        # MAGI FIX (S6 B2 loop2): a hang's partial capture is its post-mortem, archived like a finished one.
        if expired.output is not None:
            _archive(expired.output, label, planted)
        raise
    _archive(output, label, planted)
    return output


def _archive(output, label, planted) -> None:
    """Write one invocation's command and output to the run directory.

    A harness that dies mid-run should leave the outputs it already had rather
    than nothing, so each invocation is archived as it lands instead of in a
    batch at the end.

    The environment's PASSPHRASE is added to whatever the caller declared.
    ``RunExecutor.archive`` has always done this; this path had not, and every
    autonomous scenario goes through here with the same passphrase in the
    child's environment. One guarded path and one unguarded, for the secret
    that opens the whole vault.

    Args:
        output: The capture to persist.
        label: What to call it on disk.
        planted: Secrets to remove before writing.

    Raises:
        HarnessError: If the directory or its file cannot be written.
    """
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    directory = pathlib.Path(_env.runs_dir) / ("%s-%s" % (_ARCHIVE_LABEL_UNSAFE.sub("_", label), stamp))
    body = b"$ %s\n%s" % (
        " ".join(output.command).encode("utf-8", errors="replace"),
        output.raw(),
    )
    secrets = tuple(planted) + (PlantedSecret(passphrase(), "vault passphrase"),)
    # MAGI FIX (S6 B2 loop2): typed like RunExecutor.archive, so a failed write is exit 3's report.
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "invocation.log").write_bytes(scrub(body, secrets))
    except OSError as exc:
        raise HarnessError("could not archive invocation %s to %s: %s" % (label, directory, exc)) from exc


@dataclasses.dataclass(frozen=True)
class Invocation:
    """A setup step: the product run once before the measured run, e.g. a review whose history the run reads.

    Attributes:
        argv: The product's arguments, tokens as in :attr:`RunDefinition.argv`.
        timeout_s: Its own wall clock; past it the whole run counts as timed out.
    """

    argv: tuple[str, ...]
    timeout_s: int


@dataclasses.dataclass(frozen=True)
class RunDefinition:
    """One shared run: what to invoke, what to feed it, and what it costs.

    Attributes:
        run_id: The id scenarios declare, e.g. ``"R4"``.
        argv: The product's arguments, with :data:`WORKSPACE_TOKEN` standing in
            for the environment's path. The token is resolved at execution
            because the path is not known when the table is written, and a
            table that could only be built after the environment existed would
            have to be assembled somewhere, by somebody, at some moment -- one
            more thing to forget.
        stdin: The prompt. It travels on standard input so a payload of a
            quarter of a megabyte never meets a command-line length limit.
        needs_trio: Whether the run reaches the MAGI trio. Declared here so the
            table says what each run costs; nothing in this package branches on
            it, and nothing should -- a run's cost is a fact about the run, and
            reading it as an instruction is how a declaration turns into
            behaviour nobody asked for.
        payload_size: :data:`PAYLOAD_SMALL` or :data:`PAYLOAD_LARGE`.
        timeout_s: The wall clock this run may take. Every definition carries
            its own, and none may omit it: a run against a real backend can
            hang forever, and the values differ by an order of magnitude
            between a consult over a large payload and an invocation designed
            to fail fast.
        planted: The secrets this run puts in front of the product, copied onto
            the result so the scenario searches for exactly what went in.
            Anything the scenario reconstructed for itself would be a second
            derivation that can disagree with the first.
        env: Variables overlaid on the child's environment, as ordered pairs so
            the definition stays immutable. A ``None`` value removes the
            variable instead (:func:`smoke.binary.child_environment`). The passphrase is NOT here: every
            run gets it, so the executor adds it rather than eight rows
            repeating it.
        rotates: Whether the run rotates the backend credential and puts it
            back. Declared rather than inferred from the run id, for the same
            reason ``planted`` is: an id comparison is a second source of truth
            that disagrees the first time somebody renames a row.
        files: Workspace-relative files written into the review workspace
            (``smoke/scratch/review-ws``) before the run, as ordered
            ``(path, content)`` pairs. A review run reads its input from disk,
            so the input has to exist first. The workspace is rebuilt from
            nothing on every run, so the pairs are always written fresh.
        ignored: Paths of :attr:`files` the run's own ``.gitignore`` must hide
            from git. Every other file must be visible; these must not be, or
            a run about an ignored file would prove nothing (exit 3).
        forbids_model_calls: Whether the run must end before any model is
            contacted. Its exit code and stderr cannot show that -- a product
            that paid for a model and then refused would read the same -- so
            the executor points every endpoint the review workspace declares
            at a local counter (:func:`model_counter`) and records each
            request past the capability probe on the result, and the runner
            fails every scenario that reads the run when there is one. It
            needs the review workspace, whose configuration is the one
            rewritten.
        unreachable_embedder: Whether the review workspace's ``[embedding]``
            answers a served error for the run (:func:`embedder_pointed_away`),
            so documentation and history cannot
            be retrieved while the trio still answers. It needs the review
            workspace too.
        records_requests: Whether every request the run sends goes through
            a recording relay (:func:`recording_relay`) to the workspace's one
            endpoint, so a scenario reads the bytes that left the process
            (MAGI §6 MS3 loop9). It needs the review workspace.
        setup: :class:`Commit` and :class:`Invocation` steps run in order in
            the review workspace before :attr:`files` are written and the run
            starts; their outputs ride on the result.
        scripted: The :class:`~smoke.runs.scripted.Script` a
            :class:`~smoke.runs.scripted.ScriptedBackend` answers the whole run
            from, or ``None`` for a run against the environment's backend. The
            executor points every endpoint of the review workspace at it and
            rewrites ``[code_review]`` for its gate chain and keys
            (:meth:`RunExecutor._scripted`). It needs the review workspace, no
            trio, and none of the other backend arrangements above.
    """

    run_id: str
    argv: tuple[str, ...]
    stdin: bytes
    needs_trio: bool
    payload_size: str
    timeout_s: int
    planted: tuple[PlantedSecret, ...] = ()
    env: tuple[tuple[str, str | None], ...] = ()
    rotates: bool = False
    files: tuple[tuple[str, bytes], ...] = ()
    ignored: tuple[str, ...] = ()
    forbids_model_calls: bool = False
    unreachable_embedder: bool = False
    records_requests: bool = False
    setup: tuple[Commit | Invocation, ...] = ()
    scripted: Script | None = None

    def __post_init__(self) -> None:
        """Refuse files, or a model-call ban, on a run without a review workspace.

        Raises:
            HarnessError: When ``files`` is not empty, or
                ``forbids_model_calls`` is set, and ``argv`` does not carry
                :data:`REVIEW_WORKSPACE_TOKEN`: only the review workspace is
                written, so the files would silently never exist and the ban
                would guard nothing. Also when the combinations below are
                refused (an embedder pointed away beside the error backend
                among them), or when the setup invocations' timeouts leave the
                measured invocation under :data:`MIN_MEASURED_ALLOWANCE_S`.
        """
        # MAGI FIX (S6 loop 14): such files were ignored, and the run executed
        # without its declared input (F1a1-m1).
        if self.files and REVIEW_WORKSPACE_TOKEN not in self.argv:
            raise HarnessError(
                "run %s declares files but no %s in its argv, so nothing would "
                "write them" % (self.run_id, REVIEW_WORKSPACE_TOKEN))
        # MAGI FIX (S6 loop 19): see forbids_model_calls (F1a1-balthasar).
        if self.forbids_model_calls and REVIEW_WORKSPACE_TOKEN not in self.argv:
            raise HarnessError(
                "run %s forbids model calls but has no %s whose endpoints "
                "could be counted" % (self.run_id, REVIEW_WORKSPACE_TOKEN))
        if self.unreachable_embedder and REVIEW_WORKSPACE_TOKEN not in self.argv:
            raise HarnessError(
                "run %s points its embedder away but has no %s whose "
                "configuration could be rewritten" % (self.run_id, REVIEW_WORKSPACE_TOKEN))
        # MAGI FIX (MS3 §6 loop4): the request counter rewrites every endpoint the workspace
        # declares, the embedder's too, so it would undo the rewrite above.
        if self.unreachable_embedder and self.forbids_model_calls:
            raise HarnessError(
                "run %s both points its embedder away and counts model calls; the counter "
                "would overwrite the embedder's endpoint" % self.run_id)
        # MAGI FIX (MS3 §6 loop9): the relay rewrites every endpoint too, so it excludes both.
        if (self.records_requests or self.setup) and REVIEW_WORKSPACE_TOKEN not in self.argv:
            raise HarnessError("run %s records its requests or has setup steps but no %s"
                               % (self.run_id, REVIEW_WORKSPACE_TOKEN))
        # MAGI FIX (S6 B2 loop1): the error backend and the embedder pointed away both count into
        # `backend_requests`, so one run with both would make each reader see the other's requests.
        if self.unreachable_embedder and any(value == ERROR_BACKEND_TOKEN for _, value in self.env):
            raise HarnessError("run %s both points its embedder away and serves the error backend; both "
                               "count into backend_requests" % self.run_id)
        if self.records_requests and (self.forbids_model_calls or self.unreachable_embedder):
            raise HarnessError("run %s records its requests through the relay, which rewrites "
                               "every endpoint the counter or the error backend needs" % self.run_id)
        # MAGI FIX (MS3 §6 loop14, R7a1): setup invocations run before the counter, the embedder
        # rewrite and the rotation guard are in place, so they would run uncounted, against a live
        # embedder or with the credential unrotated.
        # MAGI FIX (MS3 §6 loop15, R7b): a run that points its embedder away MAY have setup steps:
        # they seed state (R22's history) against the live embedder, and only the measured run
        # is pointed away (:meth:`RunExecutor._embedder_away` wraps it, not the setup).
        if self.setup and (self.forbids_model_calls or self.rotates):
            raise HarnessError("run %s has setup steps and also counts model calls or rotates a "
                               "credential; the setup would run outside those guards" % self.run_id)
        self._refuse_scripted_combinations()
        # MAGI FIX (MS3 §6 loop17, R7a1): last, so the refusals above keep their own cause.
        invoked = [step.timeout_s for step in self.setup if isinstance(step, Invocation)]
        left = self.timeout_s - sum(invoked)
        if invoked and left < MIN_MEASURED_ALLOWANCE_S:
            raise HarnessError("run %s leaves its measured invocation %d s after its setup invocations' "
                               "timeouts, under MIN_MEASURED_ALLOWANCE_S (%d s)"
                               % (self.run_id, left, MIN_MEASURED_ALLOWANCE_S))

    def _refuse_scripted_combinations(self) -> None:
        """Refuse a scripted run that lacks the review workspace or mixes backends.

        The scripted backend answers every model the run reaches, so the run
        reaches no real trio, and the counter, the relay and the error backend
        each rewrite the same endpoints it needs.

        Raises:
            HarnessError: When :attr:`scripted` is set and ``argv`` lacks
                :data:`REVIEW_WORKSPACE_TOKEN`, ``needs_trio`` is set, or so is
                ``records_requests``, ``forbids_model_calls`` or
                ``unreachable_embedder``, a ``setup`` step is an
                :class:`Invocation`, ``env`` serves the error backend
                (:data:`ERROR_BACKEND_TOKEN`) or ``rotates`` is set; the message
                names the combination.
        """
        if self.scripted is None:
            return
        if REVIEW_WORKSPACE_TOKEN not in self.argv:
            raise HarnessError("run %s is scripted but has no %s whose configuration could point at "
                               "the scripted backend" % (self.run_id, REVIEW_WORKSPACE_TOKEN))
        if self.needs_trio:
            raise HarnessError("run %s is scripted and also needs the trio; the scripted backend "
                               "answers every seat" % self.run_id)
        mixed = [name for name, value in (("records_requests", self.records_requests),
                                          ("forbids_model_calls", self.forbids_model_calls),
                                          ("unreachable_embedder", self.unreachable_embedder)) if value]
        if mixed:
            raise HarnessError("run %s is scripted and also sets %s; each rewrites the endpoints the "
                               "scripted backend needs" % (self.run_id, ", ".join(mixed)))
        # Like the MAGI FIX (MS3 §6 loop14, R7a1) refusals above: setup invocations run before the
        # scripted backend is up, so they would reach the environment's real backend. Commits are fine.
        if any(isinstance(step, Invocation) for step in self.setup):
            raise HarnessError("run %s is scripted and has an Invocation setup step; it would run before "
                               "the scripted backend is up, against the real backend" % self.run_id)
        # MAGI FIX (S6 B2 loop3): the error backend would be served beside the scripted one and count
        # into backend_requests; a rotation turns a credential the scripted run never reaches.
        if any(value == ERROR_BACKEND_TOKEN for _, value in self.env):
            raise HarnessError("run %s is scripted and also serves the error backend; both answer the "
                               "endpoints the run reaches" % self.run_id)
        if self.rotates:
            raise HarnessError("run %s is scripted and also rotates the backend credential, which the "
                               "scripted backend never checks" % self.run_id)


@dataclasses.dataclass(frozen=True)
class RunResult:
    """What one shared run produced.

    Attributes:
        run_id: Which definition produced it.
        output: The capture, UNSCRUBBED. The assertions run over this; only
            what reaches disk is scrubbed.
        duration_s: Wall clock the invocation took.
        timed_out: Whether it exceeded its own ceiling. The runner reads this
            and turns it into ``CANNOT_TEST`` for every scenario attached to
            the run, so no scenario author has to remember to check -- which is
            the difference between a rule and a guarantee.
        planted: What the run put in front of the product.
        stdin_bytes: How many bytes went to the child's standard input. What
            the run CARRIED, not what its definition declared: a large run's
            prompt is 54 bytes and its payload is a quarter of a megabyte, and
            reading the declaration told S8 the payload had never been sent
            while the product was busy answering it.
    """

    run_id: str
    output: ProductOutput
    duration_s: float
    timed_out: bool
    planted: tuple[PlantedSecret, ...]
    #: Defaulted so the doubles in the tests stay short. In production there is
    #: exactly one constructor -- the executor -- and it sets it for every run
    #: that started; a run that could not be staged (:attr:`not_runnable`) never
    #: started a child, so the default 0 is what it carried.
    stdin_bytes: int = 0
    #: Per-table row counts taken BEFORE the run changed anything, for the one
    #: run that rotates. ``None`` means no baseline was recorded, which is a
    #: different state from "the tables were empty" and is reported as such:
    #: without it, "the previous history is still there" can only ask whether
    #: SOME history is there, and a rotation that destroyed most of it passes.
    baseline: dict | None = None
    #: The bytes of every file under the review workspace's ``.magi/logs``,
    #: in sorted path order, read right after the run. The workspace starts
    #: without that directory, so this is what the run wrote. ``None`` means the
    #: run used no review workspace or the directory did not exist. Captured at run
    #: time because the next review run rebuilds the workspace from nothing, so
    #: a scenario reading the live directory would depend on run order.
    review_log: tuple[bytes, ...] | None = None
    #: The entries under ``.magi/logs`` left out of :attr:`review_log`, each as
    #: ``"<name> (<why>)"`` like :func:`smoke.logs.scan`'s list: a file that
    #: could not be read or was over a capture cap, a link, or an entry that is
    #: not a regular file. A scenario
    #: that finds nothing in :attr:`review_log` while this is not empty cannot
    #: tell a product that never logged from a file it was refused.
    review_log_unreadable: tuple[str, ...] = ()
    #: The ``.magi/`` paths git lists in the review workspace right before the
    #: run, with the product's own query (:data:`GIT_VISIBLE_QUERY`), sorted.
    #: Empty when the run uses no review workspace, or when an ignore rule
    #: (a global ``core.excludesFile``, say) hides ``.magi/`` from git and so
    #: from the product: then no protected path was an enumeration candidate.
    protected_visible: tuple[str, ...] = ()
    #: ``"<METHOD> <path>"`` of every request a run that forbids model calls
    #: sent past the capability probe (:data:`PROBE_PATHS`), in arrival order.
    #: Empty for every other run. Any entry is a product defect, which the
    #: runner reports as ``FAIL`` for every scenario reading the run.
    model_requests: tuple[str, ...] = ()
    #: How many requests the run's served-error stand-in answered: the loopback
    #: error backend (:data:`ERROR_BACKEND_TOKEN`, R6), or the embedder an
    #: ``unreachable_embedder`` run points away (R17, R22). A definition never has
    #: both (``RunDefinition`` refuses it), so the count is one stand-in's.
    #: ``None`` for a run with neither. Zero means the product never reached it:
    #: for R6, nothing it printed walked the error path the backend plants a
    #: credential on; for R17/R22, the degradation was declared without one request.
    backend_requests: int | None = None
    #: ``(path, body)`` of every request a ``records_requests`` run sent through
    #: the relay, in arrival order; ``None`` for a run that records none, or
    #: whose record is incomplete (:attr:`RequestBodies.complete`), so a
    #: scenario never reads a partial record as "nothing was sent".
    request_bodies: tuple[tuple[str, bytes], ...] | None = None
    #: The header lines of each request in :attr:`request_bodies`, ``None`` with it.
    request_headers: tuple[bytes, ...] | None = None
    #: The output of each :class:`Invocation` setup step, in order.
    setup_outputs: tuple[ProductOutput, ...] = ()
    #: Why the environment could not stage the run (it never started); ``""`` for a run that did.
    #: The runner reports every scenario reading it as ``CANNOT_TEST`` with this cause.
    not_runnable: str = ""
    #: Every request a scripted run's backend received, in arrival order; ``None`` for a run
    #: without a script (:attr:`RunDefinition.scripted`).
    scripted_requests: tuple[ScriptedRequest, ...] | None = None

    def __post_init__(self) -> None:
        """Refuse a result without its capture (MAGI FIX, MS3 §6 loop17, R7a1 Melchior).

        Every executor path builds one (an empty capture for a hang or an
        unrunnable run), so scenarios read :attr:`output` unguarded.

        Raises:
            HarnessError: When ``output`` is ``None``.
        """
        if self.output is None:
            raise HarnessError("run %s has no capture; every RunResult carries one" % self.run_id)

    @property
    def requests_complete(self) -> bool:
        """bool: Whether the relay's record of the run is whole (MAGI FIX, MS3 §6 loop17, R7a1).

        The one completeness test: ``None`` (no complete record) and ``()``
        (complete, nothing sent) are both falsy, so a scenario asks this rather
        than the truth of :attr:`request_bodies`. The executor sets both fields
        from one locked snapshot, ``None`` together when the record is incomplete.
        """
        return self.request_bodies is not None and self.request_headers is not None

#: Where a workspace's configuration lives, relative to its root.
CONFIG_PATH_PARTS = (MAGI_DIR_NAME, MAGI_TOML_NAME)

#: The token that stands for the environment's path inside a definition's argv.
WORKSPACE_TOKEN = "<workspace>"

#: The flags every invocation carries. ``--output-format json`` is opt-in and
#: without it the output is text, so no structural assertion is possible at
#: all; ``-w`` names the directory the product's walk-up starts from, so a run
#: never depends on where the harness was launched.
COMMON_FLAGS = ("--output-format", "json", "-w", WORKSPACE_TOKEN)

#: R6 hands the product a credential and an endpoint that will not answer. The
#: credential is minted per process: its marker is long, random and purely
#: alphanumeric, so it survives any level of encoding and cannot occur by
#: chance in a model's own prose.
_R6_CREDENTIAL = mint_credential()


#: What R4 gives the product as its wall clock, in seconds. MEASURED against
#: this repository's own backend, never chosen: at 300 the product derives 40s
#: per mage and 24s per attempt, and the 250 kB consult abandoned after 81.7s
#: with a typed provider timeout -- eight red assertions across S6, S7, S8 and
#: S18, every one of them from this single number. The same payload against the
#: same backend at 1800 derives 249s per mage and 149s per attempt, and
#: completed in 103s with three real verdicts.
#:
#: It looks enormous beside a healthy run of under two minutes, and that is the
#: product's arithmetic rather than padding: the budget is spread over two
#: attempts of each of three models per mage, so what a healthy run needs is a
#: small fraction of what a fully rotating one is allowed.
#:
#: v0.21.0 (PM-S-5) moved it again, for the same reason: the shipped output
#: cap grew to 65 536 tokens and the default trio seats reasoning models that
#: need up to 700s per request to use it, so 1800 (74s per request) would
#: certify the pool's fallbacks recovering the seats, not the trio that
#: actually ships. 16820 derives 2335s per mage and 700s per attempt -- the
#: same clock ``docs/`` recommends for a MAGI gate -- and was measured in
#: ``planning/milestones/MS2-smoke-measure.md`` (2026-09-27T08:48:48Z,
#: http://localhost:11434/v1, release binary of ``03f81f4``): R4 finished in
#: 283s with three real verdicts, no HTTP 400 and no context-window rejection.
LARGE_CONSULT_TIMEOUT_S = 16820

#: The harness's own ceiling for that run, 20 % above the product's. The
#: comment in the table says why it can never be the smaller of the two.
LARGE_CONSULT_CEILING_S = 20184

#: Seconds each trio-touching run took at the 0.21.0 defaults, MEASURED --
#: never estimated -- against ``http://localhost:11434/v1`` (local daemon,
#: ``:cloud`` models) with the release binary of ``03f81f4``, 2026-09-27
#: 08:48:48-09:09:47 UTC. Copied verbatim (rounded up) from
#: ``planning/milestones/MS2-smoke-measure.md``: R4 282.296s, R5 169.610s,
#: R8 66.062s. The key set is exact: it names every run whose
#: ``needs_trio`` is true, no more and no fewer.
#: R10 carries R8's figure PROVISIONALLY: it is the same kind of run (a small
#: consult) and has not been measured yet. Replace it with R10's own wall clock
#: at the next run against a real backend.
#: R12 carries PROVISIONAL figures too: the generated input is about 72 000
#: tokens and the product fills a batch to 50 % of the 32 768-token default
#: window (16 384 tokens), so a review plans at least five batches. Five times
#: R4's 283 s plus the gate is about 1 500 s. Replace it with R12's own wall
#: clock at the first run against a real backend.
#: R17's 300 s is provisional too, not a measurement: one batch over one small
#: file (R10's 67 s consult), plus the trio per batch and the gate, rounded up.
#: Replace it with R17's own wall clock at the first run against a real backend.
#: R18's 300 s is the same provisional figure as R17's: one batch over one
#: four-line file and the gate, plus what R17 does not do: indexing that file's
#: one doc comment and embedding the batch's query with the environment's
#: embedder, seconds on a local one. Replace it at the first real run too.
#: R35's 300 s is provisional like R17's, not a measurement: one batch over the scripted
#: directory's few small files plus the suppression files in the prompt, the trio, and the gate.
#: Measure it once against the release before SMOKE #1 and replace it (``timeout_s`` must stay at
#: least twice the figure).
#: R20 carries R18's provisional figure too. R21 runs three reviews (MAGI FIX, MS3
#: §6 loop13): its figure is their sum, 3 x R18's, and its ``timeout_s`` is 3 x
#: R20's. The two setup reviews share two thirds of it and the measured review has
#: its own third (:func:`measured_allowance`, loop16), so the declared clock bounds
#: the worst case, every review running to its timeout (loop17); only the harness's
#: own bookkeeping after the measured review is outside it. Replace them at the first run.
TRIO_RUNS_MEASURED_S: dict[str, int] = {"R4": 283, "R5": 170, "R8": 67,
                                        "R10": 67, "R12": 1500, "R17": 300,
                                        "R18": 300, "R20": 300, "R21": 3 * 300,
                                        "R22": 3 * 300, "R35": 300}

#: The factor a trio run's ``timeout_s`` must reach over its measurement in
#: :data:`TRIO_RUNS_MEASURED_S`: at least this many times it, equality
#: included (R12's provisional 1500 s against 3000 s sits exactly on it; when
#: its real figure replaces it, keep it at or under half the timeout). Only
#: ``smoke/tests/test_runs.py`` reads it; the executor compares nothing.
#: The cloud endpoint's pace varies by time slot (PM-S-8) and the
#: measurement above is a single run in one slot -- a US-morning slot
#: measured slower elsewhere in this project's history -- so the harness
#: timeout carries double that single sample rather than trusting it at
#: face value.
MEASURED_WALL_CLOCK_MARGIN = 2

#: The default of ``[headless] max_system_bytes``. R11 sends one byte more, so
#: it fails if the product's default cap moves without the harness noticing.
SYSTEM_CAP_DEFAULT_BYTES = 16384

#: Flags that make the product read the prompt as a JSON envelope.
ENVELOPE_FLAGS = ("--input-format", "json")

#: The system text R9 and R10 carry. R9 is told it will be ignored and R10
#: that it will be applied; neither assertion depends on what a model answers.
_ENVELOPE_SYSTEM = "Answer in as few words as you can."


#: The batch constants below DUPLICATE the product's on purpose (the harness
#: reads no Rust): ``BYTES_PER_TOKEN``, ``DEFAULT_UNMEASURED_WINDOW_TOKENS`` and
#: ``BATCH_WINDOW_FRACTION_PERCENT`` live in ``src/review/window.rs`` (the
#: unmeasured window is also referenced from ``src/defaults.rs``). Change one
#: side and the other must follow, or the generated input stops filling the
#: batches S47 requires; ``smoke/tests/test_rust_sync.py`` reads the Rust and
#: fails on drift.
#:
#: The same heuristic the product uses to turn bytes into tokens (one token per
#: four bytes). The batch arithmetic below is only as good as this number.
BYTES_PER_TOKEN = 4

#: The window the product assumes for a model it could not measure.
UNMEASURED_WINDOW_TOKENS = 32768

#: The window R12's input is sized against: the smallest one ``/api/show``
#: reported among the default trio and fallback pool on 2026-12-07
#: (``gpt-oss:120b-cloud``). Since 0.27.2 the product measures every fallback
#: before a review, so it plans against the smallest MEASURED window of the
#: pool; through 0.27.1 the fallbacks went unmeasured and the plan followed
#: :data:`UNMEASURED_WINDOW_TOKENS`. With a larger smallest window the product
#: plans fewer batches for an environmental reason, and S47 says so.
REVIEW_SIZING_WINDOW_TOKENS = 131072

#: The fraction of that window one batch may fill, taken at the larger of the
#: product's two values (0.50 provisional, 0.60 measured): sizing for the
#: larger batch guarantees at least three batches under either.
BATCH_WINDOW_FRACTION = 0.60

#: Batches the generated review input must be able to fill.
REVIEW_MIN_BATCHES = 3

#: Bytes of each generated source file, and the files themselves.
REVIEW_FILE_BYTES = 320000
REVIEW_GEN_PATHS = ("gen/a.rs", "gen/b.rs", "gen/c.rs")

#: Directory (workspace-relative) the review runs read, and the one that holds
#: only files a review must skip.
REVIEW_GEN_DIR = "gen"
REVIEW_SKIPPED_DIR = "skipped"

#: The token the review runs use for ``-w``, and the directory (under the
#: scratch area) it resolves to. The review input cannot live in the
#: environment: its ``.gitignore`` is ``*``, and the product leaves out what
#: ``.gitignore`` excludes. The workspace is therefore a nested git repository
#: of its own, so git's top level is the workspace and no outer rule applies.
#:
#: It is ONE fixed path, rebuilt from nothing before each review run and read
#: right after it, so the review runs must execute one at a time: two at once
#: would delete each other's workspace mid-run. They do, because the executor
#: runs every definition in turn (``smoke/__main__.py``) under the
#: environment's lock; anything that runs definitions in parallel has to give
#: each review run a workspace of its own first.
REVIEW_WORKSPACE_TOKEN = "<review-workspace>"
REVIEW_WORKSPACE_DIR = "review-ws"

#: The flags of the review runs: :data:`COMMON_FLAGS` with the review workspace.
REVIEW_FLAGS = ("--output-format", "json", "-w", REVIEW_WORKSPACE_TOKEN)

#: A path outside the workspace, for the hostile-path run. Its last component
#: appears in no fixed product text, so S48 can require it in stderr without
#: the product's own phrase satisfying the check.
REVIEW_OUTSIDE_COMPONENT = "smoke-hostile-target"
REVIEW_OUTSIDE_PATH = "../" + REVIEW_OUTSIDE_COMPONENT

#: The total R15 asks for, below what even ONE batch needs at the product's
#: floor under the most lenient config: no rotation and no retry give an attempt
#: factor of 1.2, so a batch needs 6 s (classifier) + 15 s x 1.2 = 24 s. The
#: refusal therefore fires at any batch count and any ``[magi]`` setting. R16
#: asks for it too, so a protected file wrongly taken for review ends at the
#: budget refusal instead of at a model.
# MAGI FIX (S6 loop 6): 30 s refused one batch only with rotation or retry on;
# under ``max_rotations = 0`` and retry disabled one batch got 30 s >= 24 s and
# reached the trio (F1a-c1).
REVIEW_TOO_SHORT_TIMEOUT_S = 20

#: The input R16 reviews: the review workspace's root, which holds its
#: ``.magi`` and ``.git`` beside the files the run writes.
REVIEW_ROOT_PATH = "."

#: Toy contents of the files R14 reviews. The PNG signature plus NUL bytes make
#: the first a binary; the second carries a key-shaped toy secret. Both are
#: worth nothing.
_TOY_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
#: MAGI FIX (MS3 §6 loop9): non-uniform, like S53's, so no window of it is ordinary text.
_TOY_SECRET_FILE = (b"token = sk-ant-api03-"  # allow-secret-scan
                    + b"".join(b"%02dA" % i for i in range(9)) + b"A\n")

#: The name of R14's secret file: the toy key itself. Since T3.7 (RV22 amended)
#: a secret in a file's CONTENT is masked and the file reviewed, which would
#: reach a model; a secret in its PATH still leaves the file out unread, since
#: the path is the file's identity and cannot be masked.
_TOY_SECRET_NAME = _TOY_SECRET_FILE.split(b"=", 1)[1].strip().decode("ascii") + ".txt"

#: How the product names that file in an omission list (``display_path`` in
#: ``src/review/secrets.rs``): the whole path redacted, by its pattern.
REVIEW_SECRET_PATH_SHOWN = "<path redacted: anthropic-key>"


def review_input_files() -> tuple[tuple[str, bytes], ...]:
    """The deterministic source files R12 and R15 review.

    Each file is a run of small, documented, uniquely named functions, so the
    product's unit splitter can cut batches anywhere and no function repeats.
    The total is checked against the batch arithmetic: an input too small to
    fill :data:`REVIEW_MIN_BATCHES` batches would make S47 report a property
    of the harness as a product result, so it raises instead.

    Complexity: ``O(total bytes)``.

    Returns:
        tuple: ``(path, content)`` pairs, one per entry of
        :data:`REVIEW_GEN_PATHS`.

    Raises:
        HarnessError: If the generated bytes cannot fill the batches.
    """
    files = []
    for path in REVIEW_GEN_PATHS:
        stem = path.rsplit("/", 1)[-1].split(".")[0]
        blocks: list[str] = []
        size = 0
        index = 0
        while size < REVIEW_FILE_BYTES:
            block = (
                "/// Mixes the input with the constant %d.\n"
                "pub fn %s_%05d(x: u32) -> u32 {\n"
                "    x.wrapping_mul(%d).wrapping_add(%d)\n"
                "}\n\n" % (index, stem, index, 31 + index % 7, index))
            blocks.append(block)
            size += len(block)
            index += 1
        files.append((path, "".join(blocks).encode("utf-8")))
    needed = REVIEW_MIN_BATCHES * int(REVIEW_SIZING_WINDOW_TOKENS
                                      * BATCH_WINDOW_FRACTION)
    tokens = sum(len(body) for _, body in files) // BYTES_PER_TOKEN
    if tokens < needed:
        raise HarnessError(
            "the generated review input is %d tokens, under the %d needed for "
            "%d batches" % (tokens, needed, REVIEW_MIN_BATCHES))
    return tuple(files)


def review_gen_line_counts() -> dict[str, int]:
    """Line count of each generated review file, by workspace-relative path.

    Complexity: ``O(total bytes)``.

    Returns:
        dict: ``{path: lines}``; a line number in ``1..lines`` points inside
        the file, anything else points outside it.

    Raises:
        HarnessError: If the generated input cannot fill the batches.
    """
    return {path: body.count(b"\n") for path, body in review_input_files()}


def review_skipped_files() -> tuple[tuple[str, bytes], ...]:
    """The files R14 reviews, every one of which the product must skip.

    Returns:
        tuple: ``(path, content)`` pairs: a binary and a file whose name is
        a key (its content holds the same key).
    """
    return ((REVIEW_SKIPPED_DIR + "/pixel.png", _TOY_PNG),
            (REVIEW_SKIPPED_DIR + "/" + _TOY_SECRET_NAME, _TOY_SECRET_FILE))


#: Directory (workspace-relative) R18 reviews (S53, REQ-RV22): one small source
#: file whose CONTENT holds a single-line toy key and whose name does not.
REVIEW_MASKED_DIR = "rv22keyed"
REVIEW_MASKED_FILE = REVIEW_MASKED_DIR + "/keyed.rs"

#: The toy key inside that file. Built from two pieces so the source holds no
#: key-shaped literal; it matches the product's ``anthropic-key`` pattern. Its
#: body is non-uniform (numbered), so no window S53 probes is ordinary text.
_TOY_MASKED_PREFIX = "sk-ant-api03-"  # allow-secret-scan

#: The known prefix of every toy key (its pattern's), outside the key's random body: the leak
#: checks probe the body's fragments (``smoke.scenarios.code_review.with_slices``).
TOY_KEY_PREFIX = _TOY_MASKED_PREFIX.encode("ascii")
REVIEW_MASKED_KEY = (_TOY_MASKED_PREFIX + "".join("%02dM" % i for i in range(9)) + "M").encode("ascii")

#: The pattern the product reports for it (``name`` in ``src/review/secrets.rs``).
REVIEW_MASKED_PATTERN = "anthropic-key"

#: Directory R19 reviews (S54): only a file holding a multi-line private-key
#: block, which the product leaves out whole as ``secret``.
REVIEW_KEYBLOCK_DIR = "rv22pem"
REVIEW_KEYBLOCK_FILE = REVIEW_KEYBLOCK_DIR + "/server.pem"

#: The body lines of the toy block, each unique and none carrying a header.
#: S54 looks for each in every output: a body has no pattern of its own, so the
#: only protection is leaving the whole file out.
REVIEW_KEYBLOCK_BODY_LINES = (b"TOYBODYLINEONE" + b"".join(b"%02dQ" % i for i in range(14)),
                              b"TOYBODYLINETWO" + b"".join(b"%02dR" % i for i in range(14)))

#: The toy block's marker lines (split so the source holds no PEM header).
REVIEW_KEYBLOCK_HEADER = b"-----" + b"BEGIN RSA PRIVATE KEY-----"  # allow-secret-scan
REVIEW_KEYBLOCK_FOOTER = b"-----" + b"END RSA PRIVATE KEY-----"  # allow-secret-scan

#: Every line of the toy block, header to footer: S54 looks for each in every
#: output, since RV22 leaves the whole block out, its marker lines too.
REVIEW_KEYBLOCK_LINES = (REVIEW_KEYBLOCK_HEADER, *REVIEW_KEYBLOCK_BODY_LINES, REVIEW_KEYBLOCK_FOOTER)


def review_masked_files() -> tuple[tuple[str, bytes], ...]:
    """The file R18 reviews: valid Rust holding one single-line toy key.

    Returns:
        tuple: One ``(path, content)`` pair, :data:`REVIEW_MASKED_FILE`.
    """
    # MAGI FIX (MS3 §6 loop13): a second doc comment holds the key, so the documentation chunk
    # (embedded) carries it as well as the batch (RV22: masked on every egress path).
    body = (b"/// " + REVIEW_MASKED_DOC + b"\n"
            b"pub fn token() -> &'static str {\n"
            b'    "' + REVIEW_MASKED_KEY + b'"\n'
            b"}\n"
            b"/// The demo credential is " + REVIEW_MASKED_KEY + b".\n"
            b"pub fn demo() -> u8 {\n"
            b"    0\n"
            b"}\n")
    return ((REVIEW_MASKED_FILE, body),)


#: What the product's embedder prepends to a stored text (``document_prefix``, default in
#: ``src/memory/config.rs``; pinned by ``test_rust_sync``). A documentation chunk is identified by
#: it, a retrieval query carrying ``search_query: `` instead.
EMBED_DOCUMENT_PREFIX = "search_document: "

#: The doc comment of R18's file: S55 finds it indexed alone, as a documentation
#: chunk, in a request the relay forwarded to the embedder.
REVIEW_MASKED_DOC = b"Returns the token of the toy service."

#: R20 (S56, RV21, RV-S36) reviews ``HEAD`` of a two-commit history whose file's
#: doc comment says :data:`REVIEW_COMMITTED_DOC` at ``HEAD`` and
#: :data:`REVIEW_PARENT_DOC` at its parent, while the working tree's copy, left
#: dirty, says :data:`REVIEW_DIRTY_DOC`: no embedded documentation chunk may carry the
#: parent's doc comment and no request the dirty one. The parent's doc comment IS the old
#: side of the replaced hunk under review, which RV21 sends to the trio by design (the
#: removed lines of a diff); it is forbidden as a documentation chunk only (S56 reads
#: embedding requests alone for it).
#: MAGI FIX (MS3 §6 loop11): both commits wrote one doc comment, so HEAD^'s passed.
REVIEW_DOCREV_FILE = "docrev/answer.rs"
REVIEW_COMMITTED_DOC = b"Returns the committed answer."
REVIEW_PARENT_DOC = b"Returns the parent answer."
REVIEW_DIRTY_DOC = b"Returns the dirty answer."


def _answer_file(doc: bytes, value: bytes) -> bytes:
    """A small documented Rust function for R20.

    Args:
        doc: Its doc comment.
        value: What it returns.

    Returns:
        bytes: The file.
    """
    return b"/// " + doc + b"\npub fn answer() -> u32 {\n    " + value + b"\n}\n"


#: R21 (S57, RV08) reviews a buggy commit, fixes every line of it, reviews again
#: (which reclassifies the first review's entries as attended, after its report)
#: and reviews a third time, whose trio prompt must carry the validated entry.
REVIEW_HISTORY_FILE = "hist/calc.rs"
_HISTORY_BUGGY = (b"/// Returns the mean of the values.\n"
                  b"pub fn mean(v: &[i32]) -> i32 {\n"
                  b"    v.iter().sum::<i32>() / v.len() as i32\n"
                  b"}\n")
#: How many lines the seeded buggy file has: a finding must land inside it to become history.
REVIEW_HISTORY_BUGGY_LINES = _HISTORY_BUGGY.count(b"\n")
_HISTORY_FIXED = (b"/// Returns the mean of the values, 0 for none, without overflow.\n"
                  b"pub fn mean(values: &[i32]) -> i32 {\n"
                  b"    if values.is_empty() {\n"
                  b"        return 0;\n"
                  b"    }\n"
                  b"    let sum: i64 = values.iter().map(|&x| i64::from(x)).sum();\n"
                  b"    i32::try_from(sum / values.len() as i64).unwrap_or(0)\n"
                  b"}\n")

#: The review R20 and R21 run (and R21's setup runs twice): ``HEAD``'s commit.
_REVIEW_HEAD_ARGV = ("code-review",) + REVIEW_FLAGS

#: The timeout of each review R21 runs before the measured one: R20's ``timeout_s`` (900 s, three
#: times R18's provisional 300 s figure), so R21's ``timeout_s`` of 3 x 900 bounds all three reviews.
_HISTORY_SETUP_TIMEOUT_S = 900

#: How R21 and R22 seed the history: a buggy commit reviewed, a commit rewriting it, and that
#: commit reviewed again (which reclassifies the first review's entries as attended).
_HISTORY_SETUP = (Commit((("README.md", b"# smoke history\n"),)),
                  Commit(((REVIEW_HISTORY_FILE, _HISTORY_BUGGY),)),
                  Invocation(_REVIEW_HEAD_ARGV, _HISTORY_SETUP_TIMEOUT_S),
                  Commit(((REVIEW_HISTORY_FILE, _HISTORY_FIXED),)),
                  Invocation(_REVIEW_HEAD_ARGV, _HISTORY_SETUP_TIMEOUT_S))


def review_keyblock_files() -> tuple[tuple[str, bytes], ...]:
    """The file R19 reviews: a toy PEM private-key block, header to footer.

    Returns:
        tuple: One ``(path, content)`` pair, :data:`REVIEW_KEYBLOCK_FILE`.
    """
    return ((REVIEW_KEYBLOCK_FILE, b"\n".join(REVIEW_KEYBLOCK_LINES) + b"\n"),)


#: Directory (workspace-relative) R17 reviews: one small source file, so the run
#: costs one batch.
REVIEW_CONTEXT_DIR = "ctx"

#: The one file R17 reviews: a short, plain function, enough for one batch.
_REVIEW_CONTEXT_FILE = (b"/// Adds two numbers.\n"
                        b"fn add(a: i32, b: i32) -> i32 {\n"
                        b"    a + b\n"
                        b"}\n")


def review_context_files() -> tuple[tuple[str, bytes], ...]:
    """The file R17 reviews.

    Returns:
        tuple: One ``(path, content)`` pair: a small Rust function.
    """
    return ((REVIEW_CONTEXT_DIR + "/add.rs", _REVIEW_CONTEXT_FILE),)


#: Directory (workspace-relative) every scripted review run reviews (D9-D15).
SCRIPTED_DIR = "scripted"

#: The files under :data:`SCRIPTED_DIR`, and how many lines each holds: enough room for every
#: scripted finding's line, so none is discarded as a location outside its file.
_SCRIPTED_FILE_NAMES = ("config.py", "app.py")
_SCRIPTED_FILE_LINES = 200

#: The review every scripted run invokes: the whole :data:`SCRIPTED_DIR`, JSON envelope.
SCRIPTED_REVIEW_ARGV = ("code-review",) + REVIEW_FLAGS + (SCRIPTED_DIR,)

#: The detail every scripted finding carries: plain prose, so the deterministic validation
#: finds no symbol in it to check against the file.
_SCRIPTED_FINDING_DETAIL = "The value is set by hand and nothing checks it against its source."


def scripted_source_files() -> tuple[tuple[str, bytes], ...]:
    """The files every scripted review run reviews.

    Each is :data:`_SCRIPTED_FILE_LINES` lines of simple, unique Python assignments
    (``value_017 = 17`` on line 17), with no backticks and nothing a finding's title names.

    Returns:
        tuple: ``(path, content)`` pairs under :data:`SCRIPTED_DIR`, in a fixed order.
    """
    content = "".join("value_%03d = %d\n" % (line, line)
                      for line in range(1, _SCRIPTED_FILE_LINES + 1)).encode("ascii")
    return tuple(("%s/%s" % (SCRIPTED_DIR, name), content) for name in _SCRIPTED_FILE_NAMES)


def scripted_finding(path: str, line: int, title: str, category: str = "logic-error") -> dict:
    """One finding as a scripted mage reports it.

    Args:
        path: Its workspace-relative file, e.g. ``scripted/config.py``.
        line: Its line, inside the file.
        title: Its title: plain words, no backticks and no identifier.
        category: One of magi-core's category labels.

    Returns:
        dict: A ``warning`` finding with the fixed detail, as magi-core reads it.
    """
    return {"severity": "warning", "title": title, "detail": _SCRIPTED_FINDING_DETAIL, "file": path,
            "line": line, "category": category}


#: The three models of R23's gate chain (S59): one that leans under its threshold, one that
#: fails on the server every time, and one that keeps every finding. R24 (S60) chains the
#: failing one alone.
DROP_LEAN_MODEL, DROP_FAILING_MODEL, DROP_KEEPING_MODEL = "gate-a", "gate-b", "gate-c"

#: The threshold of every scripted gate model but R23's leaning head. The product refuses a
#: ``[code_review]`` model without one (REQ-RV14, ``MissingMinConfidence`` in
#: ``src/review/config.rs``): exit 2 before any request. 0.5 sits under the confidence a ``keep``
#: answer reaches (0.98 from 0.99/0.01), so that model keeps every finding; a ``fail`` model never
#: answers, so its threshold is never compared.
SCRIPTED_GATE_MIN_CONFIDENCE = 0.5

#: R23's threshold for :data:`DROP_LEAN_MODEL`: above any confidence its ``lean`` answer reaches,
#: so the walk always goes on to the next model.
_DROP_LEAN_MIN_CONFIDENCE = 0.99

#: How many findings R23 scripts: three to drop the failing model, plus three after the drop, so
#: S59 tells a review that loses the finding in flight at the drop (three judged after it) from a
#: healthy one (four).
GATE_DROP_FINDING_COUNT = 6

#: How many findings R24 scripts: two before the drop, the one in flight at it, and two after.
LAST_ELIGIBLE_FINDING_COUNT = 5

#: The first scripted finding's line and the step between findings.
_DROP_FIRST_LINE = _DROP_LINE_STEP = 20


def _drop_mages(count: int) -> tuple:
    """The trio of a gate-drop run: every seat approves with the same *count* findings.

    Reported by all three seats, the findings consolidate one to one and none is ``single_mage``.

    Args:
        count: How many findings, on lines 20, 40, ... of ``scripted/config.py``.

    Returns:
        tuple: ``(seat, MageReply)`` pairs, one per seat of :data:`SEATS`.
    """
    path = "%s/%s" % (SCRIPTED_DIR, _SCRIPTED_FILE_NAMES[0])
    findings = tuple(scripted_finding(path, _DROP_FIRST_LINE + index * _DROP_LINE_STEP,
                                      "Hand set value may drift from its source, case %d" % (index + 1))
                     for index in range(count))
    return tuple((seat, MageReply("approve", findings)) for seat in SEATS)


#: The context and suppression runs (D10-D15, S61-S72). Authoring rule: no context or suppression
#: text of these runs holds a seat marker (``SEAT_MARKER``, ``"agent": "<seat>"``): were the product
#: to carry the text into a prompt's ``system`` message, the scripted backend could not tell the
#: seat and would answer 500 (D7), so the scenario would fail on the harness, not on the product.
#: ``ContextDefinitionTests.test_no_scripted_run_carries_a_seat_marker_in_its_files`` holds it.
#:
#: The workspace-relative context file every context run declares with ``--context``.
RULES_CONTEXT_PATH = "docs/review-context.md"

#: A word no fixed product text holds: its presence in a request is the context file's.
RULES_CONTEXT_SENTINEL = "RATIFIED-DECISION-7f3a"

#: The bytes of R25's context file: about 2 KB of plain prose around :data:`RULES_CONTEXT_SENTINEL`.
_RULES_CONTEXT_FILL_BYTES = 2048

#: The size of R28's context file: one byte over the product's ``MAX_CONTEXT_FILE_BYTES`` (8192,
#: ``src/review/rules.rs``). Pinned against the scenario module's synced copy by
#: ``ContextDefinitionTests.test_r28_is_one_byte_over_the_products_limit``.
_OVERSIZED_CONTEXT_BYTES = 8192 + 1

#: The files R25 reviews, and the bytes of each: three files whose total fills at least
#: :data:`REVIEW_MIN_BATCHES` batches under the scripted window (see :func:`scripted_batch_files`).
_SCRIPTED_BATCH_NAMES = ("batch_a.py", "batch_b.py", "batch_c.py")
_SCRIPTED_BATCH_BYTES = 90000


def scripted_batch_files() -> tuple[tuple[str, bytes], ...]:
    """The files R25 reviews: enough Python for at least three batches under the scripted window.

    Each file is a run of small, uniquely named, documented functions, so the product's Python
    extractor can split it anywhere. The size follows the product's planner (PM-P-6): a batch
    holds at most ``window x BATCH_WINDOW_FRACTION_PERCENT / 100`` tokens
    (``batch_limit_tokens``, ``src/review/window.rs``), a text is ``len / BYTES_PER_TOKEN`` tokens
    rounded up (``estimate_tokens``), and the window is the scripted probe's
    (:data:`SCRIPTED_WINDOW_TOKENS`). The check takes the larger of the product's two fractions
    (:data:`BATCH_WINDOW_FRACTION`), so it holds under either; the context file's charge, the file
    headers and the per-unit framing only shrink a batch's room, so they can add batches, never
    remove one.

    Complexity: ``O(total bytes)``.

    Returns:
        tuple: ``(path, content)`` pairs under :data:`SCRIPTED_DIR`, in a fixed order.

    Raises:
        HarnessError: If the generated bytes cannot fill :data:`REVIEW_MIN_BATCHES` batches.
    """
    files = []
    for name in _SCRIPTED_BATCH_NAMES:
        stem = name.split(".")[0]
        blocks: list[str] = []
        size = 0
        index = 0
        while size < _SCRIPTED_BATCH_BYTES:
            block = ('def %s_%05d(x):\n'
                     '    """Mix the input with the constant %d."""\n'
                     '    return x * %d + %d\n\n\n' % (stem, index, index, 31 + index % 7, index))
            blocks.append(block)
            size += len(block)
            index += 1
        files.append(("%s/%s" % (SCRIPTED_DIR, name), "".join(blocks).encode("ascii")))
    needed = REVIEW_MIN_BATCHES * int(SCRIPTED_WINDOW_TOKENS * BATCH_WINDOW_FRACTION)
    tokens = sum(len(body) for _, body in files) // BYTES_PER_TOKEN
    if tokens < needed:
        raise HarnessError("the scripted batch input is %d tokens, under the %d needed for %d batches"
                           % (tokens, needed, REVIEW_MIN_BATCHES))
    return tuple(files)


def context_file(body: bytes) -> tuple[tuple[str, bytes], ...]:
    """The context file of a context run, as a ``files`` entry.

    Args:
        body: Its content.

    Returns:
        tuple: One ``(RULES_CONTEXT_PATH, body)`` pair.
    """
    return ((RULES_CONTEXT_PATH, body),)


def _context_body() -> bytes:
    """R25's context file: :data:`RULES_CONTEXT_SENTINEL` and ratified decisions, about 2 KB of Markdown.

    Returns:
        bytes: The file, :data:`_RULES_CONTEXT_FILL_BYTES` long or a line more.
    """
    lines = ["# Review context", "", "%s: the values below are set by hand on purpose." % RULES_CONTEXT_SENTINEL, ""]
    index = 0
    while sum(len(line) + 1 for line in lines) < _RULES_CONTEXT_FILL_BYTES:
        index += 1
        lines.append("- Decision %d: the hand set value %d is ratified and needs no check." % (index, index))
    return ("\n".join(lines) + "\n").encode("ascii")


def _masked_context_body() -> bytes:
    """R26's context file: :data:`RULES_CONTEXT_SENTINEL` and a single-line toy key the product masks.

    Returns:
        bytes: The file.
    """
    return (b"# Review context\n\n" + RULES_CONTEXT_SENTINEL.encode("ascii")
            + b": the demo credential is " + REVIEW_MASKED_KEY + b".\n")


def _keyblock_context_body() -> bytes:
    """R27's context file: :data:`RULES_CONTEXT_SENTINEL` and a toy private-key block the product refuses.

    Returns:
        bytes: The file.
    """
    return (b"# Review context\n\n" + RULES_CONTEXT_SENTINEL.encode("ascii") + b"\n\n"
            + b"\n".join(REVIEW_KEYBLOCK_LINES) + b"\n")


def _oversized_context_body() -> bytes:
    """R28's context file: plain lines, :data:`_OVERSIZED_CONTEXT_BYTES` long.

    Returns:
        bytes: The file.
    """
    line = b"- The hand set values are ratified.\n"
    body = line * (_OVERSIZED_CONTEXT_BYTES // len(line) + 1)
    return body[:_OVERSIZED_CONTEXT_BYTES]


#: The review every context run invokes: the scripted directory with the context file.
RULES_CONTEXT_REVIEW_ARGV = ("code-review",) + REVIEW_FLAGS + ("--context", RULES_CONTEXT_PATH, SCRIPTED_DIR)

#: The trio of a context run: every seat approves with no finding, so the gate is never asked.
_APPROVING_MAGES = tuple((seat, MageReply("approve")) for seat in SEATS)

#: The wall clock of a context run that reaches the trio, and of one refused before any model.
_RULES_CONTEXT_RUN_TIMEOUT_S = 600
_RULES_CONTEXT_REFUSED_TIMEOUT_S = 60

#: The suppression files of R29-R38 (S64, S65, S68), workspace-relative: R29 declares
#: :data:`RULES_A` in the toml, R30 overrides it with ``--suppress`` :data:`RULES_B`, and R36-R38
#: pass ``--suppress`` :data:`RULES_BAD`, one invalid entry each.
RULES_A, RULES_B, RULES_BAD = "rules/a.toml", "rules/b.toml", "rules/bad.toml"

#: The reason of :data:`RULES_A`'s applied entry: a word no fixed product text holds, so its
#: presence in a request or the report is the entry's.
REASON_SENTINEL = "ratified-on-round-12"

#: Copy of CAUSE_OUTSIDE (src/review/rules.rs, C2); test_rust_sync.py fails on drift.
RULES_OUTSIDE_CAUSE = "is outside the workspace"

#: Copy of CAUSE_NEVER_SENT (src/review/rules.rs, C2); test_rust_sync.py fails on drift.
RULES_NEVER_SENT_CAUSE = "is a path the review never sends"

#: The file and the reason of :data:`RULES_A`'s second entry, which matches no finding (REQ-C07).
UNUSED_SUPPRESSION_FILE = "%s/nothing.py" % SCRIPTED_DIR
STALE_REASON = "stale entry"

#: R31's ``--suppress``: a path that leaves the workspace and does not exist, so only the
#: containment check can name it outside (``PathGuard::validate`` resolves a missing tail).
_RULES_OUTSIDE_PATH = "../outside.toml"

#: R48's ``--context``: a path that leaves the workspace and does not exist, like R31's ``--suppress``.
_RULES_CONTEXT_OUTSIDE_PATH = "../outside.md"

#: R32's ``context_file`` in the toml: a workspace path no run writes.
_MISSING_CONTEXT_PATH = "docs/missing.md"

#: The two findings every seat of a suppression run reports, F135 then F151: F135 is covered by
#: :data:`RULES_A`'s first entry, F151 by :data:`RULES_B` only. S64 and S65 read their file, line
#: and title from here.
SUPPRESSION_FINDINGS = (
    scripted_finding("%s/config.py" % SCRIPTED_DIR, 135, "Config change breaks deployments"),
    scripted_finding("%s/app.py" % SCRIPTED_DIR, 151, "Root logger propagation", "error-handling"),
)

#: :data:`RULES_A`: suppresses F135, plus an entry that matches nothing (REQ-C07).
_RULES_A_BODY = (b'[[suppress]]\nfile = "scripted/config.py"\nlines = [130, 140]\ntitle = "Config change*"\n'
                 b'reason = "' + REASON_SENTINEL.encode("ascii") + b'"\n'
                 b'[[suppress]]\nfile = "' + UNUSED_SUPPRESSION_FILE.encode("ascii") + b'"\ncategory = "style"\n'
                 b'reason = "' + STALE_REASON.encode("ascii") + b'"\n')

#: :data:`RULES_B`: suppresses F151 only.
_RULES_B_BODY = (b'[[suppress]]\nfile = "scripted/app.py"\nline = 151\ncategory = "error-handling"\n'
                 b'reason = "b-only"\n')

#: The reason of the working tree's version of :data:`RULES_A` in R41 (S70): one entry covering F151
#: only, so which version applied is told by it (the committed version covers F135 with
#: :data:`REASON_SENTINEL`).
RULES_A_V2_REASON = "b-only-v2"
_RULES_A_V2_BODY = (b'[[suppress]]\nfile = "scripted/app.py"\nline = 151\ncategory = "error-handling"\n'
                    b'reason = "' + RULES_A_V2_REASON.encode("ascii") + b'"\n')

#: The lines of the scripted files the second commit of R39-R42 edits: the two the mages report
#: (F135 and F151), so the reviewed diff covers them.
_EDITED_SCRIPTED_LINES = (135, 151)


def scripted_edited_source_files() -> tuple[tuple[str, bytes], ...]:
    """The scripted files with the lines the mages report edited: what R39-R42 review as ``HEAD``.

    Complexity: ``O(total bytes)``.

    Returns:
        tuple: ``(path, content)`` pairs as :func:`scripted_source_files`, in the same order, each
        with the lines of :data:`_EDITED_SCRIPTED_LINES` set to ten times their number.
    """
    edited = []
    for path, body in scripted_source_files():
        lines = body.decode("ascii").splitlines(keepends=True)
        for number in _EDITED_SCRIPTED_LINES:
            lines[number - 1] = "value_%03d = %d\n" % (number, number * 10)
        edited.append((path, "".join(lines).encode("ascii")))
    return tuple(edited)

#: The agent-tool runs R44-R46 and R45b (S71): ``query`` with the scripted principal asking for the
#: ``code-review`` tool. ``--auto`` is required because the default tier denies the tool.
_TOOL_REVIEW_ARGV = ("query",) + REVIEW_FLAGS + ("--auto",)
_TOOL_REVIEW_STDIN = b"Review the scripted directory.\n"

#: The wall clock of an agent-tool run: the whole script answers in local, so it only bounds a hang.
_TOOL_RUN_TIMEOUT_S = 300

#: The tool's ``context`` argument in R45 (a path that leaves the workspace and does not exist) and in R45b
#: (the product's own configuration, a file the review never sends).
_TOOL_OUTSIDE_CONTEXT = _RULES_CONTEXT_OUTSIDE_PATH
_TOOL_NEVER_SENT_CONTEXT = ".magi/magi.toml"


def _tool_review_definition(run_id: str, arguments: dict, keys: tuple = ()) -> "RunDefinition":
    """The definition of an agent-tool run: the scripted principal calls ``code-review`` with *arguments*.

    Args:
        run_id: ``R44``, ``R45``, ``R46`` or ``R45b``.
        arguments: The tool's arguments, serialized as JSON for the call.
        keys: ``(key, value)`` pairs set in ``[code_review]``.

    Returns:
        RunDefinition: A run of the scripted review workspace with :data:`RULES_A` on disk and the
        suppression script of the subcommand runs, so what the tool does is told by the arguments alone.
    """
    return RunDefinition(
        run_id=run_id,
        argv=_TOOL_REVIEW_ARGV,
        stdin=_TOOL_REVIEW_STDIN,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_TOOL_RUN_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_A, _RULES_A_BODY),),
        scripted=dataclasses.replace(_suppression_script(keys),
                                     tool_call=ToolCall("code-review", json.dumps(arguments))))


#: The invalid suppression files of R36-R38 (C-S7): an unknown key, an empty reason, and an
#: entry with only ``file`` and ``reason`` (too broad). Each is valid TOML; the product refuses it.
_RULES_BAD_KEY_BODY = (b'[[suppress]]\nfile = "scripted/config.py"\nline = 135\nreason = "bad key"\n'
                       b'colour = "red"\n')
_RULES_EMPTY_REASON_BODY = b'[[suppress]]\nfile = "scripted/config.py"\nline = 135\nreason = ""\n'
_RULES_TOO_BROAD_BODY = b'[[suppress]]\nfile = "scripted/config.py"\nreason = "too broad"\n'


#: The seat R34 scripts to report :data:`SUPPRESSION_FINDINGS`' first finding (F135, covered by
#: :data:`RULES_A`) and reject, and its reply; the other two approve without findings (S66).
REPORTING_SEAT = "melchior"
_REPORTING_MAGE_REPLY = MageReply("reject", SUPPRESSION_FINDINGS[:1])


def _suppress_argv(path: str) -> tuple:
    """The review of :data:`SCRIPTED_DIR` with ``--suppress`` *path*.

    Args:
        path: The suppression file's workspace-relative path.

    Returns:
        tuple: The argv.
    """
    return ("code-review",) + REVIEW_FLAGS + ("--suppress", path, SCRIPTED_DIR)


def _suppression_script(keys: tuple = ()) -> Script:
    """The script of a suppression run: every seat reports both findings, the gate keeps.

    Args:
        keys: ``(key, value)`` pairs set in ``[code_review]``.

    Returns:
        Script: The script.
    """
    return Script(mages=tuple((seat, MageReply("approve", SUPPRESSION_FINDINGS)) for seat in SEATS),
                  gate_chain=(GateModel(DROP_KEEPING_MODEL, SCRIPTED_GATE_KEEP, SCRIPTED_GATE_MIN_CONFIDENCE),),
                  toml_keys=keys)


def _envelope(prompt: str, system: str) -> bytes:
    """Serialise a ``{prompt, system}`` request envelope.

    Args:
        prompt: The request text.
        system: The envelope's ``system`` field.

    Returns:
        bytes: The envelope as UTF-8 JSON, ready for standard input.
    """
    return json.dumps({"prompt": prompt, "system": system}).encode("utf-8")


#: The question R3 asks, and the one R2 asks without memory. ONE constant
#: for both, so the control cannot drift away from the run it controls.
RECALL_PROMPT = b"Which language do I prefer for systems programming?\n"


#: The least wall clock a run's measured invocation may be left after its setup invocations'
#: own timeouts (MAGI FIX, MS3 §6 loop17, R7a1): a minute, under the fastest review the harness
#: has measured (R8's 67 s, :data:`TRIO_RUNS_MEASURED_S`). A definition that leaves less is an
#: arithmetic slip that would time the measured review out and blame the product for it, so
#: :meth:`RunDefinition.__post_init__` refuses it as a harness error.
MIN_MEASURED_ALLOWANCE_S = 60


def measured_allowance(definition: RunDefinition) -> int:
    """The wall clock the measured invocation of *definition* gets, in seconds.

    MAGI FIX (MS3 §6 loop16, R7a1): the run's clock was one pool the setup reviews drew on, so
    two slow seeding reviews left the measured review a second. It is now one review's
    allowance: the run's ``timeout_s`` minus its setup invocations' own, so no setup overrun
    (each step is capped by its own timeout) can take it.

    Args:
        definition: The run.

    Returns:
        int: ``timeout_s`` less the setup invocations' timeouts, at least 1.

    Example:
        >>> measured_allowance(DEFINITIONS["R21"]) == _HISTORY_SETUP_TIMEOUT_S
        True
    """
    spent = sum(step.timeout_s for step in definition.setup if isinstance(step, Invocation))
    return max(1, definition.timeout_s - spent)

#: The eight shared runs, complete. They land in ONE place rather than a row at
#: a time as later tasks need them, because a run whose only owner is a task
#: nobody wrote never gets written at all -- which is exactly how R8 came to be
#: named in the design and claimed by no one. ``needed_runs`` decides which of
#: them actually execute, so declaring all eight costs nothing.
DEFINITIONS: dict[str, RunDefinition] = {
    "R1": RunDefinition(
        run_id="R1",
        argv=("query",) + COMMON_FLAGS + ("--auto",),
        stdin=(b"Use the ls tool to list the files in the current directory. "
               b"Then remember these two facts: I prefer Rust over Python for "
               b"systems programming, and this project is called Magi.\n"),
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=180),
    # R2 and R3 are one measurement, so they carry ONE prompt. R2
    # duplicated R1's planting prompt instead, four times longer, and S9
    # then subtracted two runs that differed in prompt length as well as
    # in memory: the 8-token "injection" it reported was measuring
    # neither. With one prompt on both sides, memory on against memory
    # off came out at 1668 against 392 input tokens against this
    # repository's own backend.
    "R2": RunDefinition(
        run_id="R2",
        argv=("query",) + COMMON_FLAGS + ("--no-memory",),
        stdin=RECALL_PROMPT,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=180),
    "R3": RunDefinition(
        run_id="R3",
        argv=("query",) + COMMON_FLAGS,
        stdin=RECALL_PROMPT,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=180),
    "R4": RunDefinition(
        run_id="R4",
        argv=("consult",) + COMMON_FLAGS + ("--timeout",
                                            str(LARGE_CONSULT_TIMEOUT_S),
                                            "--structured-verdicts"),
        stdin=b"Review the following source for correctness and risk.\n",
        # LARGE_CONSULT_CEILING_S against the product's own timeout is not a
        # second knob: the harness
        # ceiling has to sit ABOVE the product's, or the harness would kill the
        # very abandonment this run exists to observe. The margin covers
        # process start and the JSON write.
        needs_trio=True, payload_size=PAYLOAD_LARGE,
        timeout_s=LARGE_CONSULT_CEILING_S),
    "R5": RunDefinition(
        run_id="R5",
        # --auto is not a convenience: under the default tier the consult
        # tool is DENIED, and the only thing in tool_calls[] is that denial.
        # S19's subject is the SHAPE of the consult tool result, so a run
        # that cannot produce one leaves it reporting CANNOT_TEST forever.
        argv=("query",) + COMMON_FLAGS + ("--consult", "--auto"),
        stdin=b"Should this project adopt a logging framework? Consult first.\n",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=420),
    "R6": RunDefinition(
        run_id="R6",
        argv=("query",) + COMMON_FLAGS,
        stdin=b"say ok\n",
        # Short on purpose: the invocation is designed to fail authentication,
        # and a run expected to fail fast must not be allowed to hang for three
        # minutes before saying so.
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60,
        planted=(_R6_CREDENTIAL,),
        env=((_BACKEND_URL_VARIABLE, ERROR_BACKEND_TOKEN),
             (_BACKEND_KEY_VARIABLE, _R6_CREDENTIAL.value))),
    "R7": RunDefinition(
        run_id="R7",
        argv=("query",) + COMMON_FLAGS,
        stdin=b"say ok\n",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=180,
        rotates=True),
    "R8": RunDefinition(
        run_id="R8",
        argv=("consult",) + COMMON_FLAGS,
        stdin=b"Is a single-line change worth a full review? Answer briefly.\n",
        # It touches the trio -- a consult that never consults emits no
        # envelope -- but carries the MINIMAL payload, because the shape of the
        # envelope does not depend on what was consulted.
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=300),
    # R9-R11 feed the envelope ``system`` field to the product (S44-S46).
    # R9 is a query with no override flag: the field must be ignored loudly,
    # and --log-level error proves the stderr warning does not depend on it.
    "R9": RunDefinition(
        run_id="R9",
        argv=("query",) + COMMON_FLAGS + ENVELOPE_FLAGS
        + ("--no-memory", "--log-level", "error"),
        stdin=_envelope("say ok", _ENVELOPE_SYSTEM),
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=180),
    # R10 is a full trio consult with the override flag; its timeout is R8's.
    "R10": RunDefinition(
        run_id="R10",
        argv=("consult",) + COMMON_FLAGS + ENVELOPE_FLAGS
        + ("--allow-system-override",),
        stdin=_envelope("Is a single-line change worth a full review? "
                        "Answer briefly.", _ENVELOPE_SYSTEM),
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=300),
    # R11 is refused before any model is reached, so it can be short.
    "R11": RunDefinition(
        run_id="R11",
        argv=("query",) + COMMON_FLAGS + ENVELOPE_FLAGS + ("--no-memory",),
        stdin=_envelope("say ok", "x" * (SYSTEM_CAP_DEFAULT_BYTES + 1)),
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60),
    # R12-R16 feed ``code-review`` (S47-S51). R12 reviews the generated tree in
    # at least three batches against the real trio; R13-R16 are refused before
    # any model is reached. Their input is the files written into the review
    # workspace, not stdin, which is empty: ``payload_size`` only selects the
    # stdin payload (:meth:`RunExecutor._stdin_for`), so ``PAYLOAD_SMALL``
    # here means "no generated stdin payload", not the size of what they read.
    "R12": RunDefinition(
        run_id="R12",
        argv=("code-review",) + REVIEW_FLAGS + ("--structured-verdicts",
                                                REVIEW_GEN_DIR),
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=3000,
        files=review_input_files()),
    "R13": RunDefinition(
        run_id="R13",
        argv=("code-review",) + REVIEW_FLAGS + (REVIEW_OUTSIDE_PATH,),
        stdin=b"",
        forbids_model_calls=True,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60),
    "R14": RunDefinition(
        run_id="R14",
        argv=("code-review",) + REVIEW_FLAGS + (REVIEW_SKIPPED_DIR,),
        stdin=b"",
        forbids_model_calls=True,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60,
        files=review_skipped_files()),
    "R15": RunDefinition(
        run_id="R15",
        argv=("code-review",) + REVIEW_FLAGS
        + ("--timeout", str(REVIEW_TOO_SHORT_TIMEOUT_S), "--log-level",
           "error", REVIEW_GEN_DIR),
        stdin=b"",
        forbids_model_calls=True,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60,
        files=review_input_files()),
    # MAGI FIX (S6 loop 3): the workspace ROOT, so ``.magi`` and ``.git`` are
    # enumeration candidates; R12-R15 read subdirectories and never were (F2).
    "R16": RunDefinition(
        run_id="R16",
        argv=("code-review",) + REVIEW_FLAGS
        + ("--timeout", str(REVIEW_TOO_SHORT_TIMEOUT_S), REVIEW_ROOT_PATH),
        stdin=b"",
        forbids_model_calls=True,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60,
        files=review_skipped_files()),
    # R17 feeds S52: a one-batch review against the real trio whose embedder is
    # unreachable, so it must report without documentation and history.
    "R17": RunDefinition(
        run_id="R17",
        argv=("code-review",) + REVIEW_FLAGS + (REVIEW_CONTEXT_DIR,),
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=900,
        files=review_context_files(), unreachable_embedder=True),
    # R18 feeds S53: a one-batch review by the real trio of a file whose content
    # holds a toy key, which the product must mask and review. R19 feeds S54:
    # a directory of only a private-key block, refused before any model.
    "R18": RunDefinition(
        run_id="R18",
        argv=("code-review",) + REVIEW_FLAGS + (REVIEW_MASKED_DIR,),
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=900,
        files=review_masked_files(), records_requests=True),
    "R19": RunDefinition(
        run_id="R19",
        argv=("code-review",) + REVIEW_FLAGS + (REVIEW_KEYBLOCK_DIR,),
        stdin=b"",
        forbids_model_calls=True,
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=60,
        files=review_keyblock_files()),
    # R20 feeds S56 (RV21): a commit review whose working tree is dirty. R21 feeds
    # S57 (RV08): a third review of a fixed commit, after two that record and
    # reclassify the history. Both send every request through the recording relay.
    "R20": RunDefinition(
        run_id="R20",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=900,
        files=((REVIEW_DOCREV_FILE, _answer_file(REVIEW_DIRTY_DOC, b"3")),),
        records_requests=True,
        setup=(Commit(((REVIEW_DOCREV_FILE, _answer_file(REVIEW_PARENT_DOC, b"1")),)),
               Commit(((REVIEW_DOCREV_FILE, _answer_file(REVIEW_COMMITTED_DOC, b"2")),)))),
    "R21": RunDefinition(
        run_id="R21",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=3 * 900,
        records_requests=True,
        setup=_HISTORY_SETUP),
    # R22 feeds S58 (RV07, RV-S8): R21's seeding against the live embedder, then the same review
    # with the embedder pointed at a served error, so the history that exists cannot be retrieved.
    "R22": RunDefinition(
        run_id="R22",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=3 * 900,
        unreachable_embedder=True,
        setup=_HISTORY_SETUP),
    # R23 feeds S59 (G-S1): a gate model failing on the server every time is dropped after three
    # failures and the next one judges the rest. R24 feeds S60 (G-S5): the only gate model dropped,
    # the rest pass unfiltered. Both answered by the scripted backend.
    "R23": RunDefinition(
        run_id="R23",
        argv=SCRIPTED_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=600,
        files=scripted_source_files(),
        scripted=Script(mages=_drop_mages(GATE_DROP_FINDING_COUNT),
                        gate_chain=(GateModel(DROP_LEAN_MODEL, SCRIPTED_GATE_LEAN, _DROP_LEAN_MIN_CONFIDENCE),
                                    GateModel(DROP_FAILING_MODEL, SCRIPTED_GATE_FAIL, SCRIPTED_GATE_MIN_CONFIDENCE),
                                    GateModel(DROP_KEEPING_MODEL, SCRIPTED_GATE_KEEP, SCRIPTED_GATE_MIN_CONFIDENCE)))),
    "R24": RunDefinition(
        run_id="R24",
        argv=SCRIPTED_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=600,
        files=scripted_source_files(),
        scripted=Script(mages=_drop_mages(LAST_ELIGIBLE_FINDING_COUNT),
                        gate_chain=(GateModel(DROP_FAILING_MODEL, SCRIPTED_GATE_FAIL, SCRIPTED_GATE_MIN_CONFIDENCE),))),
    # R25 feeds S61 (C-S1, C-S12): the context file reaches every batch of a three-batch review.
    # R26 and R27 feed S62 (C-S2): a one-line key in the context is masked, a key block refused.
    # R28 feeds S63 (C-S3): a context one byte over the limit is refused. All scripted, no gate.
    "R25": RunDefinition(
        run_id="R25",
        argv=RULES_CONTEXT_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_batch_files() + context_file(_context_body()),
        scripted=Script(mages=_APPROVING_MAGES)),
    "R26": RunDefinition(
        run_id="R26",
        argv=RULES_CONTEXT_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_source_files() + context_file(_masked_context_body()),
        scripted=Script(mages=_APPROVING_MAGES)),
    "R27": RunDefinition(
        run_id="R27",
        argv=RULES_CONTEXT_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files() + context_file(_keyblock_context_body()),
        scripted=Script(mages=_APPROVING_MAGES)),
    "R28": RunDefinition(
        run_id="R28",
        argv=RULES_CONTEXT_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files() + context_file(_oversized_context_body()),
        scripted=Script(mages=_APPROVING_MAGES)),
    # R29-R32 feed S64 (C-S9): the toml's suppress_file applies (R29, also S65: C-S5, C-S6,
    # C-S15), --suppress replaces it (R30), a --suppress outside the workspace (R31) and a missing
    # context_file (R32) are refused. R36-R38 feed S68 (C-S7): three invalid entries refused.
    "R29": RunDefinition(
        run_id="R29",
        argv=SCRIPTED_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_A, _RULES_A_BODY),),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
    "R30": RunDefinition(
        run_id="R30",
        argv=_suppress_argv(RULES_B),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_A, _RULES_A_BODY), (RULES_B, _RULES_B_BODY)),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
    "R31": RunDefinition(
        run_id="R31",
        argv=_suppress_argv(_RULES_OUTSIDE_PATH),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files(),
        scripted=_suppression_script()),
    "R32": RunDefinition(
        run_id="R32",
        argv=SCRIPTED_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files(),
        scripted=_suppression_script((("context_file", _MISSING_CONTEXT_PATH),))),
    # R34 feeds S66 (C-S16): one seat reports the covered finding and rejects, the others approve
    # without findings. R35 feeds S67 (C-S16, observation): the same workspace against the real
    # trio, with the rules file on the command line since nothing scripted can write the toml.
    "R34": RunDefinition(
        run_id="R34",
        argv=SCRIPTED_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_A, _RULES_A_BODY),),
        scripted=Script(mages=tuple((seat, _REPORTING_MAGE_REPLY if seat == REPORTING_SEAT else MageReply("approve"))
                                    for seat in SEATS),
                        gate_chain=(GateModel(DROP_KEEPING_MODEL, SCRIPTED_GATE_KEEP, SCRIPTED_GATE_MIN_CONFIDENCE),),
                        toml_keys=(("suppress_file", RULES_A),))),
    "R35": RunDefinition(
        run_id="R35",
        argv=_suppress_argv(RULES_A),
        stdin=b"",
        needs_trio=True, payload_size=PAYLOAD_SMALL, timeout_s=900,
        files=scripted_source_files() + ((RULES_A, _RULES_A_BODY),)),
    "R36": RunDefinition(
        run_id="R36",
        argv=_suppress_argv(RULES_BAD),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_BAD, _RULES_BAD_KEY_BODY),),
        scripted=_suppression_script()),
    "R37": RunDefinition(
        run_id="R37",
        argv=_suppress_argv(RULES_BAD),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_BAD, _RULES_EMPTY_REASON_BODY),),
        scripted=_suppression_script()),
    "R38": RunDefinition(
        run_id="R38",
        argv=_suppress_argv(RULES_BAD),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_BAD, _RULES_TOO_BROAD_BODY),),
        scripted=_suppression_script()),
    # R39-R42 feed S69 and S70 (C-S13, C-S17, C-S18): the review of the last commit with RULES_A in the
    # toml. R39 changes the rules file in the reviewed commit, R40 leaves it alone and clean, R41 edits
    # it in the working tree and R42 writes it there without ever committing it.
    "R39": RunDefinition(
        run_id="R39",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        setup=(Commit(scripted_source_files()),
               Commit(scripted_edited_source_files() + ((RULES_A, _RULES_A_BODY),))),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
    "R40": RunDefinition(
        run_id="R40",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        setup=(Commit(scripted_source_files() + ((RULES_A, _RULES_A_BODY),)),
               Commit(scripted_edited_source_files())),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
    "R41": RunDefinition(
        run_id="R41",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=((RULES_A, _RULES_A_V2_BODY),),
        setup=(Commit(scripted_source_files() + ((RULES_A, _RULES_A_BODY),)),
               Commit(scripted_edited_source_files())),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
    "R42": RunDefinition(
        run_id="R42",
        argv=_REVIEW_HEAD_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=((RULES_A, _RULES_A_BODY),),
        setup=(Commit(scripted_source_files()), Commit(scripted_edited_source_files())),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
    # R44-R46 and R45b feed S71 (C-S10, C-S20): the scripted principal calls the agent's code-review tool.
    # R44 passes a suppress field, R45 a context outside the workspace, R45b a context the review never
    # sends; R46 passes only the path, with suppress_file in the toml. R33 and R43 stay unassigned.
    "R44": _tool_review_definition("R44", {"path": SCRIPTED_DIR, "suppress": RULES_A}),
    "R45": _tool_review_definition("R45", {"path": SCRIPTED_DIR, "context": _TOOL_OUTSIDE_CONTEXT}),
    "R46": _tool_review_definition("R46", {"path": SCRIPTED_DIR}, (("suppress_file", RULES_A),)),
    "R45b": _tool_review_definition("R45b", {"path": SCRIPTED_DIR, "context": _TOOL_NEVER_SENT_CONTEXT}),
    # R47 feeds S72 (C-S8): the scripted review with no context, no suppression file and no toml key, so
    # the report is v0.27.2's plus the new keys empty. R33 and R43 stay unassigned.
    "R47": RunDefinition(
        run_id="R47",
        argv=SCRIPTED_REVIEW_ARGV,
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_source_files(),
        scripted=_suppression_script()),
    # MAGI FIX (S6 B2 loop1): R48 feeds S64.5 (C-S9, REQ-S01 «Contexto»): the toml names a valid
    # context_file and --context a path outside the workspace. Only the option can refuse the run,
    # so a refusal naming --context shows both the containment check and CLI over toml.
    "R48": RunDefinition(
        run_id="R48",
        argv=("code-review",) + REVIEW_FLAGS + ("--context", _RULES_CONTEXT_OUTSIDE_PATH, SCRIPTED_DIR),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_REFUSED_TIMEOUT_S,
        files=scripted_source_files() + context_file(_context_body()),
        scripted=_suppression_script((("context_file", RULES_CONTEXT_PATH),))),
    # R49 feeds S64 (hotfix 0.28.1): R30 with rules/b.toml excluded by the workspace's .gitignore,
    # so the option's file applying shows that a user-chosen ignored rules file is accepted.
    "R49": RunDefinition(
        run_id="R49",
        argv=_suppress_argv(RULES_B),
        stdin=b"",
        needs_trio=False, payload_size=PAYLOAD_SMALL, timeout_s=_RULES_CONTEXT_RUN_TIMEOUT_S,
        files=scripted_source_files() + ((RULES_A, _RULES_A_BODY), (RULES_B, _RULES_B_BODY),
                                         (".gitignore", RULES_B.encode("ascii") + b"\n")),
        ignored=(RULES_B,),
        scripted=_suppression_script((("suppress_file", RULES_A),))),
}


def needed_runs(registry, backend_reachable: bool) -> list[str]:
    """Which definitions actually have to execute.

    A run whose only consumers are scenarios that cannot execute is never paid
    for. With the backend down that is most of them, and executing them anyway
    would spend the expensive half of the harness to produce ``CANNOT_TEST``.

    Complexity: ``O(registered scenarios)``.

    Args:
        registry: The registered scenarios.
        backend_reachable: Whether the preflight reached the backend.

    Returns:
        list[str]: The ids to execute, in :data:`DEFINITIONS` order, so the
        expensive runs never reorder between invocations.

    Raises:
        HarnessError: If a scenario declares a run id the table does not carry.
            Silently skipping it would leave that scenario reading ``None``
            and reporting a product defect it never observed.
    """
    wanted: set[str] = set()
    for entry in registry.entries():
        if entry.run is None:
            continue
        if entry.needs_backend and not backend_reachable:
            continue
        ids = (entry.run,) if isinstance(entry.run, str) else entry.run
        for run_id in ids:
            if run_id not in DEFINITIONS:
                raise HarnessError(
                    "scenario %s declares run %r, which is not in the table"
                    % (entry.scenario_id, run_id)
                )
            wanted.add(run_id)
    return [run_id for run_id in DEFINITIONS if run_id in wanted]


def _restore_unless_linked(workspace, config, original: bytes) -> None:
    """Put *original* back at *config* unless a link now lies on the way to it.

    MAGI FIX (S6 B2 loop3): the relay and the scripted backend restored in a
    ``finally``, so a product that swapped ``.magi`` (or the workspace) for a
    link during the run had the harness write the original config through it.
    A link is left alone, as :meth:`RunExecutor._counted_endpoints` leaves its
    rewrite: every run rebuilds the workspace from nothing, and the log capture
    after the run names the link. A component that cannot be inspected is
    treated the same way, since writing is only safe when the chain is proven
    free of links.

    Args:
        workspace: The review workspace; it and every component below it, down
            to the config, are tested.
        config: ``workspace / CONFIG_PATH_PARTS``.
        original: The config's bytes before the rewrite.

    Raises:
        HarnessError: When the chain is free of links and both restore attempts
            fail (:func:`smoke.runs.config_surgery._restore`).
    """
    workspace = pathlib.Path(workspace)
    try:
        linked = _linked_component(workspace.parent,
                                   pathlib.PurePath(workspace.name, *CONFIG_PATH_PARTS))
    except OSError:
        return
    if linked is None:
        _restore(config, original)


def _proxy_removal() -> tuple[tuple[str, str | None], ...]:
    """The pairs that keep the harness's proxy away from a loopback server.

    Every proxy variable is removed (a ``None`` value,
    :func:`smoke.binary.child_environment`) and ``NO_PROXY`` is set to
    loopback: reqwest honours an inherited proxy and does not exempt
    ``127.0.0.1``, so without them a loopback server's requests go to the proxy.

    Returns:
        tuple[tuple[str, str | None], ...]: Pairs to append to a run's ``env``.
    """
    return (tuple((name, None) for name in _PROXY_VARIABLES)
            + ((_NO_PROXY_VARIABLE, _LOOPBACK_HOSTS),))


def _loopback_overlay(url: str) -> tuple[tuple[str, str | None], ...]:
    """The environment overlay that keeps a run on a loopback server at *url*.

    ``OPENAI_BASE_URL`` points at *url* (it overrides the root endpoint),
    ``MAGI_PROVIDER`` is blanked, and :func:`_proxy_removal` applies, so the
    harness's own shell cannot steer the run elsewhere. Shared by the counter,
    the relay and the scripted backend.

    Args:
        url: The loopback server's URL.

    Returns:
        tuple[tuple[str, str | None], ...]: Pairs to append to a definition's ``env``.
    """
    return (((_BACKEND_URL_VARIABLE, url), (_PROVIDER_VARIABLE, ""))
            + _proxy_removal())


class RunExecutor:
    """Runs the shared definitions and archives what they produced.

    It executes and archives; it never asserts. The separation is what lets the
    capture reach the scenarios at full fidelity while only the copy on disk is
    scrubbed -- and that order is the whole of the secret-hygiene design.
    """

    def __init__(self, binary, env, config, credential: str | None = None) -> None:
        """Bind the collaborators one run needs.

        Args:
            binary: The release binary under test.
            env: The persistent test environment.
            config: The harness configuration.
            credential: The real backend credential, for the run that rotates
                it and puts it back. ``None`` means "read it from the variable
                the configuration names, when it is needed"; the empty string
                means "there is none", which is refused rather than guessed at.
        """
        self._binary = binary
        self._env = env
        self._config = config
        self._credential = credential
        #: How many requests the error backend of the run in progress answered,
        #: one entry per backend served (:meth:`_invoke`); reset by
        #: :meth:`execute`, which runs one definition at a time.
        self._reached: list[int] = []
        #: The outputs of the run in progress's setup invocations, and the
        #: timeout one of them hit, if any (:meth:`_run_setup`).
        self._setup_outputs: list[ProductOutput] = []
        self._setup_expired: TimedOut | None = None
        #: Why the run in progress could not be staged (:meth:`_recorded_requests`), or ``""``.
        self._unrunnable_cause = ""
        #: The monotonic instant the run in progress's one clock ends (its ``timeout_s`` from the
        #: start); setup steps and the measured invocation share it (:meth:`_run_setup`).
        self._clock_end: float | None = None

    def execute(self, definition: RunDefinition) -> RunResult:
        """Run one definition and return everything it produced.

        A timeout comes back as a RESULT rather than an exception. Raising
        would abort the whole harness over one slow provider and lose every
        scenario that had nothing to do with it; the runner turns the flag into
        ``CANNOT_TEST`` for the scenarios that hang off this run, because a
        hang says nothing about their assertions.

        Args:
            definition: What to run.

        Returns:
            RunResult: The capture, the wall clock it took, whether it expired,
            and what it planted.

        Raises:
            HarnessError: If the run rotates a credential and there is none to
                put back afterwards, or if its review workspace cannot be
                built or git cannot see the files it declares.
            ProductOutputError: If the product could not be started. That is
                not a hang and not a verdict, so it is not folded into the
                result.
        """
        started = time.monotonic()
        self._setup_outputs = []
        self._setup_expired = None
        self._unrunnable_cause = ""
        # MAGI FIX (S6 B2 loop1): reset with the rest of the run's state, before the setup runs, so a
        # setup step can never append into the previous run's count only to have it wiped.
        self._reached = []
        # MAGI FIX (MS3 §6 loop16, R7a1): the setup shares the clock minus the measured review's
        # own allowance, which no setup overrun can take.
        setup_clock = (definition.timeout_s - measured_allowance(definition) if definition.setup
                       else definition.timeout_s)
        self._clock_end = started + setup_clock
        # MAGI FIX (S6 B2 loop2): a setup of commits only leaves setup_clock at 0, so this end is
        # already past. Harmless by construction: only an Invocation step reads the clock, and an
        # Invocation in the setup is exactly what makes setup_clock positive.
        workspace = self._prepare_review_workspace(definition)
        # A second listing, after the run's files are written and before the
        # product starts: what the product's own enumeration will see.
        protected = () if workspace is None else protected_candidates(workspace)
        stdin = self._stdin_for(definition)
        baseline = None
        contacted: list[str] = []
        recorded: list[RequestBodies] = []
        scripted: list[tuple[ScriptedRequest, ...]] = []
        with self._embedder_away(definition, workspace), \
                self._counted_endpoints(definition, workspace, contacted) as counted, \
                self._scripted(counted, workspace, scripted) as staged, \
                self._recorded_requests(staged, workspace, recorded) as runnable:
            if runnable is None:
                return RunResult(
                    run_id=definition.run_id,
                    output=ProductOutput(stdout=b"", stderr=b"", exit_code=0, command=()),
                    duration_s=time.monotonic() - started, timed_out=False, planted=definition.planted,
                    not_runnable=self._unrunnable_cause)
            if definition.setup and self._setup_expired is None:
                # MAGI FIX (MS3 §6 loop16, R7a1): one review's allowance, never what the setup left.
                # The setup already ran: the measured copy carries none, so it is not re-checked.
                runnable = dataclasses.replace(runnable, timeout_s=measured_allowance(definition), setup=())
            try:
                if self._setup_expired is not None:
                    # MAGI FIX (MS3 §6 loop9): a setup review that hung is the run's hang.
                    raise self._setup_expired
                if runnable.rotates:
                    # The baseline is taken INSIDE, after the guard that refuses
                    # to rotate a credential there is nothing to put back.
                    # Reading the environment before that guard runs touches it
                    # on the one path that is supposed to have changed nothing.
                    with self._rotated_credential() as counts:
                        baseline = counts
                        output = self._invoke(runnable, stdin)
                else:
                    output = self._invoke(runnable, stdin)
                timed_out = False
            except TimedOut as expired:
                output = expired.output or ProductOutput(
                    stdout=b"", stderr=b"", exit_code=0,
                    command=self._command(runnable))
                timed_out = True
        unreadable = []
        review_log = self._capture_review_log(definition, unreadable)
        # MAGI FIX (MS3 §6 loop16, R7a1): bodies, headers and completeness from one locked read.
        snapshot = recorded[0].snapshot() if recorded else None
        return RunResult(
            run_id=definition.run_id,
            output=output,
            duration_s=time.monotonic() - started,
            timed_out=timed_out,
            planted=definition.planted,
            stdin_bytes=len(stdin),
            baseline=baseline,
            review_log=review_log,
            review_log_unreadable=tuple(unreadable),
            protected_visible=protected,
            model_requests=tuple(contacted),
            backend_requests=sum(self._reached) if self._reached else None,
            request_bodies=snapshot[0] if snapshot and snapshot[2] else None,
            request_headers=snapshot[1] if snapshot and snapshot[2] else None,
            setup_outputs=tuple(self._setup_outputs),
            scripted_requests=scripted[0] if scripted else None,
        )

    @contextlib.contextmanager
    def _recorded_requests(self, definition: RunDefinition, workspace, recorded):
        """Send every request of a ``records_requests`` run through :func:`recording_relay`.

        Like :meth:`_counted_endpoints`: every endpoint of the workspace's
        ``magi.toml`` and ``OPENAI_BASE_URL`` point at the relay, checked
        before the run, and the proxy variables are removed so loopback is
        reached directly; the relay forwards to the one endpoint the file
        declared (:func:`relay_upstream`). The file is put back when the block
        ends, unless a link now lies on the way to it (:func:`_restore_unless_linked`).

        Args:
            definition: The run about to execute.
            workspace: Its review workspace, or ``None``.
            recorded: A list that receives the run's :class:`RequestBodies`.

        Yields:
            RunDefinition: *definition* itself for any other run, otherwise a
            copy whose ``env`` reaches the relay; ``None`` when the
            configuration reaches more than one endpoint (the cause is kept in
            ``_unrunnable_cause``, and the run must not start).

        Raises:
            HarnessError: When there is no workspace, or the rewritten
                configuration could still reach past the relay.
        """
        if not definition.records_requests:
            yield definition
            return
        if workspace is None:
            raise HarnessError("run %s records its requests but has no review workspace"
                               % definition.run_id)
        if self._unrunnable_cause:
            # MAGI FIX (MS3 §6 loop16, R7a1): the dry run already refused this configuration; the
            # live checks would raise the same problems as a harness error (exit 3).
            yield None
            return
        config = workspace.joinpath(*CONFIG_PATH_PARTS)
        try:
            original = config.read_bytes()
            # MAGI FIX (MS3 §6 loop13): decoded here, inside the guard, once.
            original_text = original.decode("utf-8")
        except (OSError, UnicodeError) as exc:
            raise HarnessError("could not read %s to relay its requests: %s" % (config, exc)) from exc
        try:
            upstream = relay_upstream(config)
        except RelayUnavailable as exc:
            # MAGI FIX (MS3 §6 loop13): nothing runs unrelayed; the run is reported unrunnable.
            self._unrunnable_cause = str(exc)
            yield None
            return
        with recording_relay(upstream) as (url, bodies):
            try:
                # MAGI FIX (S6 B2 loop3): this call REWRITES the config (point_config_at) and then
                # checks it; the restore below undoes that rewrite.
                off = _staging_problems(original_text, config, url)
                if off:
                    raise HarnessError("run %s records its requests, but its configuration "
                                       "could still reach past the relay: %s"
                                       % (definition.run_id, "; ".join(off)))
                yield dataclasses.replace(definition, env=definition.env + _loopback_overlay(url))
            finally:
                _restore_unless_linked(workspace, config, original)
        recorded.append(bodies)

    @contextlib.contextmanager
    def _scripted(self, definition: RunDefinition, workspace, scripted):
        """Answer a scripted run from a :class:`ScriptedBackend` for the whole block.

        The backend is built from the run's script with the review workspace's
        ``[embedding].dim`` (:func:`embedding_dim`); every ``base_url`` of the
        workspace's ``magi.toml`` points at it (:func:`point_config_at`, checked
        by :func:`endpoints_off_the_counter`), and ``[code_review]`` carries the
        script's gate chain and keys (:func:`rewrite_code_review`). The
        environment is overlaid like :meth:`_recorded_requests` does. The file
        is put back when the block ends, unless a link now lies on the way to it
        (:func:`_restore_unless_linked`).

        Args:
            definition: The run about to execute.
            workspace: Its review workspace, or ``None``.
            scripted: A list that receives, once the block ends, every request
                the backend received, in arrival order.

        Yields:
            RunDefinition: *definition* itself for a run without a script;
            otherwise a copy whose ``env`` reaches the backend.

        Raises:
            HarnessError: When there is no workspace, its configuration cannot
                be read or rewritten, or the rewritten one could still reach
                past the backend.
        """
        if definition.scripted is None:
            yield definition
            return
        if workspace is None:
            raise HarnessError("run %s is scripted but has no review workspace" % definition.run_id)
        config = workspace.joinpath(*CONFIG_PATH_PARTS)
        try:
            original = config.read_bytes()
        except OSError as exc:
            raise HarnessError("could not read %s to script its backend: %s" % (config, exc)) from exc
        backend = ScriptedBackend(definition.scripted, embedding_dim(config))
        try:
            with backend:
                try:
                    point_config_at(config, backend.url)
                    rewrite_code_review(config, definition.scripted.gate_chain, definition.scripted.toml_keys)
                    off = endpoints_off_the_counter(config, backend.url)
                    if off:
                        raise HarnessError("run %s is scripted, but its configuration could still reach past "
                                           "the scripted backend: %s" % (definition.run_id, "; ".join(off)))
                    yield dataclasses.replace(definition, env=definition.env + _loopback_overlay(backend.url))
                finally:
                    _restore_unless_linked(workspace, config, original)
        except BaseException as escaping:
            # Like _counted_endpoints (MAGI FIX S6 loop 27): the backend is joined here, so its record is
            # complete, and it rides on the exception so the exit-3 report explains itself.
            try:
                seen = backend.requests()
            except HarnessError:
                seen = ()
            if seen:
                escaping.add_note("requests the scripted backend saw before this failure: %s"
                                  % "; ".join("%s %s" % (request.method, request.path) for request in seen))
            raise
        # MAGI FIX (S6 B2 loop3): unguarded on purpose. The server is joined, so the record is settled;
        # the one HarnessError requests() raises is a record past SCRIPTED_MAX_RECORDED, which IS the
        # harness's own failure (exit 3). The failure path above guards it only so it cannot replace
        # the exception already in flight.
        scripted.append(backend.requests())

    def _run_setup(self, definition: RunDefinition, workspace: pathlib.Path) -> None:
        """Run *definition*'s setup steps in order in *workspace* (MAGI §6 MS3 loop9).

        A :class:`Commit` is written and committed; an :class:`Invocation` runs
        the product once and its output is kept for the result. A step that
        hangs stops the rest and is raised by :meth:`execute` as the run's hang.

        Args:
            definition: The run about to execute.
            workspace: Its review workspace, already a repository.

        Raises:
            HarnessError: When a commit fails.
            ProductOutputError: When the product cannot be started.
        """
        for step in definition.setup:
            if isinstance(step, Commit):
                commit_files(workspace, step)
                continue
            # MAGI FIX (MS3 §6 loop13): every step draws on the one run clock.
            left = step.timeout_s if self._clock_end is None else int(self._clock_end - time.monotonic())
            if left <= 0:
                self._setup_expired = TimedOut("run %s used its whole clock in setup" % definition.run_id)
                return
            # MAGI FIX (MS3 §6 loop11): every rewrite flag is cleared, not inherited from the run.
            once = dataclasses.replace(definition, argv=step.argv, timeout_s=min(step.timeout_s, left),
                                       setup=(), records_requests=False, files=(),
                                       unreachable_embedder=False, forbids_model_calls=False)
            try:
                self._setup_outputs.append(self._invoke(once, b""))
            except TimedOut as expired:
                self._setup_expired = expired
                return

    @contextlib.contextmanager
    def _embedder_away(self, definition: RunDefinition, workspace):
        """Keep a run's embedder on a served error for the block, when it asks for one.

        Args:
            definition: The run; only ``unreachable_embedder`` runs are touched.
            workspace: Its review workspace, or ``None``.

        Yields:
            None: The configuration is rewritten (or left alone) for the block.

        Raises:
            HarnessError: When the run asks for it without a review workspace.
        """
        if not definition.unreachable_embedder:
            yield
            return
        if workspace is None:
            raise HarnessError("run %s points its embedder away but has no review "
                               "workspace" % definition.run_id)
        # MAGI FIX (MS3 §6 loop17, R7a1): the count joins `_reached`, so the result carries it.
        log = RequestLog()
        try:
            with embedder_pointed_away(workspace.joinpath(*CONFIG_PATH_PARTS), log):
                yield
        finally:
            self._reached.append(log.total)

    @contextlib.contextmanager
    def _counted_endpoints(self, definition: RunDefinition, workspace, contacted):
        """Point a run that forbids model calls at a request counter.

        MAGI FIX (S6 loop 19): R13-R16 never showed that no model was
        contacted, so a product that paid for one and then refused passed
        S48-S51 (F1a1-balthasar).

        Every endpoint of the review workspace's ``magi.toml``
        (:func:`point_config_at`) and ``OPENAI_BASE_URL``, which overrides the
        root one, reach :func:`model_counter`; nothing reaches a real backend.
        The rewritten file is checked before the run
        (:func:`endpoints_off_the_counter`), and compared with the original
        everywhere but its endpoints (:func:`changes_besides_endpoints`),
        ``MAGI_PROVIDER`` is blanked, the proxy variables
        (:data:`_PROXY_VARIABLES`, in every case spelling) are removed and
        ``NO_PROXY`` is set to loopback, so the harness's own shell cannot
        steer the run elsewhere: reqwest honours the system proxy and does not
        exempt ``127.0.0.1``, so an inherited ``HTTP_PROXY`` would carry the
        counter's requests to the proxy and leave the counter empty.

        Only the runs on a loopback stand-in lose the proxy: these, the relay
        and scripted runs (:func:`_loopback_overlay`) and the error-backend run
        (R6, :func:`_proxy_removal` only). Every other run keeps the harness's
        environment as it is, because some of them reach a real backend off
        loopback (the decide scenarios name ``openrouter.ai``) and an operator
        behind a proxy needs it there; a refusal run talks to nothing but the
        local counter, so it can never need one. An endpoint
        off the counter is the harness's setup, not the product's verdict, so
        it is a :class:`HarnessError` (exit 3), never a scenario ``FAIL``. The
        requests the counter saw are recorded even when the run times out:
        the timeout is caught inside this block. Any other exception that
        leaves the block carries them as a note (``add_note``), which
        :mod:`smoke.__main__` prints beside the harness failure.

        Unlike the relay and the scripted backend (which put it back only through
        a chain free of links, :func:`_restore_unless_linked`), the rewritten file
        is not put back: every run rebuilds the review workspace from nothing, and these
        refusal runs (R15) include a product that swaps the workspace for a link,
        through which nothing may be written
        (``test_a_product_that_swaps_its_workspace_for_a_link_has_nothing_read_through_it``).

        The proof covers exactly what the configuration and these variables
        steer. A product defect that reached a model some other way
        (a hardcoded URL, a subprocess with its own endpoint) would leave the
        counter empty and the run would pass; that is outside what a stand-in
        endpoint can observe, and the scenarios do not claim it.

        Args:
            definition: The run about to execute.
            workspace: Its review workspace, or ``None``.
            contacted: A list that receives, once the run is over, each request
                past the probe (:func:`requests_past_the_probe`).

        Yields:
            RunDefinition: *definition* itself for any other run; otherwise a
            copy whose ``env`` also points ``OPENAI_BASE_URL`` at the counter,
            blanks ``MAGI_PROVIDER``, removes the proxy variables (a ``None``
            value, :func:`smoke.binary.child_environment`) and sets
            ``NO_PROXY`` to :data:`_LOOPBACK_HOSTS`.

        Raises:
            HarnessError: When there is no workspace, its configuration is
                missing or cannot be rewritten, or the rewritten configuration
                still declares an endpoint off the counter, names a provider
                kind other than :data:`_COUNTED_KIND`, or differs from the
                original in anything but an endpoint.
        """
        if not definition.forbids_model_calls:
            yield definition
            return
        if workspace is None:
            raise HarnessError("run %s forbids model calls but has no review "
                               "workspace to point at a counter" % definition.run_id)
        config = workspace.joinpath(*CONFIG_PATH_PARTS)
        try:
            original = config.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise HarnessError("could not read %s to count its endpoints: %s"
                               % (config, exc)) from exc
        log = None
        try:
            with model_counter() as (url, log):
                point_config_at(config, url)
                off = (endpoints_off_the_counter(config, url)
                       + changes_besides_endpoints(original, config))
                if off:
                    raise HarnessError(
                        "run %s forbids model calls, but its configuration could "
                        "still reach past the request counter: %s"
                        % (definition.run_id, "; ".join(off)))
                yield dataclasses.replace(definition, env=definition.env + _loopback_overlay(url))
        except BaseException as escaping:
            # MAGI FIX (S6 loop 27): an exception other than the timeout
            # skipped the record, so the exit-3 report lost the requests that
            # would explain it (F1a1-melchior). The counter has been joined
            # here, so the log is complete; it rides on the exception.
            seen = () if log is None else requests_past_the_probe(log)
            if seen:
                escaping.add_note("requests the counter saw before this "
                                  "failure: %s" % "; ".join(seen))
            raise
        contacted.extend(requests_past_the_probe(log))

    def _review_workspace(self) -> pathlib.Path:
        """The directory :data:`REVIEW_WORKSPACE_TOKEN` stands for.

        Returns:
            pathlib.Path: ``<scratch>/review-ws``.
        """
        return pathlib.Path(self._env.scratch_dir) / REVIEW_WORKSPACE_DIR

    def _first_link_down_to(self, *below: str):
        """The first link from the repository root down to the workspace path *below*.

        Args:
            *below: Components under the review workspace; none means the
                workspace itself.

        Returns:
            pathlib.Path | None: The first component that is a symlink or a
            junction, the scratch area and the workspace included, or ``None``.

        Raises:
            OSError: When a component cannot be inspected.
        """
        base, scratch = _chain_from_repository(self._env.scratch_dir)
        return _linked_component(
            base, scratch.joinpath(REVIEW_WORKSPACE_DIR, *below))

    def _capture_review_log(self, definition: RunDefinition, unreadable=None):
        """Read the review workspace's run log right after a run.

        MAGI FIX (S6 loop 3): the next review run rebuilds the workspace from
        nothing, so a scenario that read the live directory after the runs
        depended on being evaluated before a later review run wiped it (F4).

        MAGI FIX (S6 loop 12): a file that could not be read was dropped
        without a word, so a locked log read as a product that never logged
        (F1a-c2). It is now named in *unreadable*.

        Args:
            definition: The run that just finished.
            unreadable: A list that receives ``"<path> (<error>)"``, *path*
                relative to ``.magi/logs``, for each
                file that could not be read or was over a cap
                (:func:`_read_bounded`), and each link or unlistable
                directory left out (:func:`_regular_files_without_links`); a
                linked ``.magi`` or ``.magi/logs`` is named by its path under
                the workspace instead, and a linked workspace or component
                above it by its full path. ``None`` discards them.

        Returns:
            tuple[bytes, ...] | None: Each readable file's bytes under
            ``.magi/logs`` within the caps, in sorted path order; ``None`` for a run without a
            review workspace or when the directory does not exist; ``()`` when
            any component from the repository root down to ``.magi/logs`` is
            a link (or cannot be tested), before the walk or after the read,
            which is named in *unreadable* and never followed.
        """
        if REVIEW_WORKSPACE_TOKEN not in definition.argv:
            return None
        workspace = self._review_workspace()
        directory = workspace.joinpath(*LOG_DIR_PARTS)
        # MAGI FIX (S6 loop 15): the walk tests every entry but not its top, and
        # os.scandir follows a linked .magi or .magi/logs, so the harness read
        # what the link points at (F1a1-m1). Each component is tested first.
        # MAGI FIX (S6 loop 17): only .magi and .magi/logs were tested, while
        # the product runs with the workspace as its cwd and may swap the
        # workspace (or a component above it) for a link before it exits
        # (F1a1-caspar, F1a1-melchior). The whole chain from the repository
        # root is tested again here, after the run.
        refusal = self._log_chain_refusal(workspace)
        if refusal is not None:
            if unreadable is not None:
                unreadable.append(refusal)
            return ()
        if not directory.is_dir():
            return None
        # MAGI FIX (S6 loop 14): rglob descended into a junction and read_bytes
        # followed a link, so a link under .magi/logs had the harness read what
        # it points at (F1a1-m3). Links are named in *unreadable*, never read.
        refused, identities = [], {}
        files = _regular_files_without_links(directory, refused, identities)
        captured = _read_bounded(directory, files, refused, identities)
        # MAGI FIX (S6 loop 19): a link swapped onto the chain between the test
        # above and the walk had the walk list, and the read open, what it
        # points at (F1a1-balthasar). The chain is tested once more after the
        # read, and a capture taken through a link is dropped whole.
        refusal = self._log_chain_refusal(workspace)
        if refusal is not None:
            if unreadable is not None:
                unreadable.append(refusal)
            return ()
        if unreadable is not None:
            unreadable.extend(refused)
        return tuple(captured)

    def _log_chain_refusal(self, workspace: pathlib.Path):
        """Why the log capture must not go through the chain down to ``.magi/logs``.

        Args:
            workspace: The review workspace.

        Returns:
            str | None: ``"<component> (<why>)"`` for the first link from the
            repository root down to ``.magi/logs`` (named under *workspace*
            when it lies there, by its full path otherwise), or for a test that
            failed; ``None`` when no component is a link.
        """
        try:
            linked = self._first_link_down_to(*LOG_DIR_PARTS)
        except OSError as exc:
            return "%s (%s)" % ("/".join(LOG_DIR_PARTS), exc)
        if linked is None:
            return None
        named = (linked.relative_to(workspace).as_posix()
                 if workspace in linked.parents else str(linked))
        return "%s (%s)" % (named, LINK_NOT_FOLLOWED)

    def _prepare_review_workspace(self, definition: RunDefinition):
        """Build the nested-repository workspace a review run executes in.

        It is rebuilt from nothing on every run: the environment's ``.magi``
        (configuration and the encrypted store with its vault) is copied in,
        ``git init`` makes the workspace its own repository, the run's files are
        written, and git is asked whether it can see them. Nothing is committed.

        Args:
            definition: The run about to execute.

        Returns:
            pathlib.Path | None: The workspace, or ``None`` for a run that does
            not use one.

        Raises:
            HarnessError: If the workspace cannot be built, or git cannot see
                the run's files.
        """
        if REVIEW_WORKSPACE_TOKEN not in definition.argv:
            return None
        workspace = self._review_workspace()
        scratch = _resolved(self._env.scratch_dir, "the scratch area")
        # MAGI FIX (S6 loop 3): containment is checked before anything is
        # deleted OR created. The tree is deleted wholesale and then rebuilt,
        # so only a path that resolves strictly under the scratch area may be
        # touched at all (F3).
        if scratch not in _resolved(workspace, "the review workspace").parents:
            raise HarnessError(
                "refusing to build the review workspace at %s: it resolves "
                "outside the scratch area %s" % (workspace, scratch))
        # MAGI FIX (S6 loop 10): copytree followed a link in .magi, and a
        # workspace path that is itself a link inside the scratch area passed
        # the resolve() check above (F1a-c4). Both are refused before anything
        # is deleted or copied. What is left is a parent swapped for a link
        # between the check and rmtree: the scratch area lives inside the
        # repository under the environment's lock, rmtree removes links inside
        # the tree without following them, and whoever can swap a directory
        # there already controls the harness's own code.
        # MAGI FIX (S6 loop 12): only the leaf was checked, so a parent inside
        # the scratch area that is a link resolved under it too and rmtree
        # deleted the tree it names (F1a-c1). Every component below the scratch
        # area is checked, the leaf included.
        # MAGI FIX (S6 loop 13): an OSError raised by the link checks escaped the
        # executor as a traceback instead of exit 3 (F1a-c1).
        # MAGI FIX (S6 loop 14): F1a1-c1 read rmtree as following a junction
        # inside the old workspace on 3.11. It does not: since Python 3.8
        # shutil's own Windows walk (``_rmtree_isdir``) treats a directory with
        # the mount-point reparse tag as a link and unlinks it without listing
        # it, whatever ``os.path.isjunction`` says; only the TOP path being a
        # link is unsafe, and that is refused above. Pinned on 3.11 and later by
        # test_rebuilding_the_workspace_never_deletes_through_a_junction_inside_it.
        # MAGI FIX (S6 loop 17): the walk started below the scratch area, so a
        # scratch area that is itself a link (or a linked component above it)
        # passed both checks, and rmtree and copytree went through it
        # (F1a1-caspar). The walk starts at the repository root.
        # MAGI FIX (S6 loop 28): the source .magi was tested with everything
        # under it but not the directories above it, so an environment
        # directory swapped for a link had copytree copy the tree it points at
        # (F1b1-balthasar). Its chain from the repository root is tested too.
        try:
            linked = (self._first_link_down_to()
                      or _linked_ancestor(self._env.magi_dir))
            if linked is None:
                _reject_links(self._env.magi_dir)
        except OSError as exc:
            raise HarnessError("could not check the review workspace at %s "
                               "for links: %s" % (workspace, exc)) from exc
        if linked is not None:
            raise HarnessError(
                "refusing to delete the review workspace at %s: %s is a "
                "link" % (workspace, linked))
        try:
            # MAGI FIX (S6 loop 15): a read-only file in the old workspace made
            # rmtree raise on Windows and every later review run end at exit 3
            # (F1a1-m3); _remove_tree clears the bit and retries once.
            if workspace.exists():
                _remove_tree(workspace)
            workspace.mkdir(parents=True)
            # MAGI FIX (S6 loop 6): the environment's logs/ came along, so the
            # captured review log carried earlier runs' lines too (F1a-m4).
            # MAGI FIX (S6 loop 29): copytree followed whatever stood at each
            # path when it copied, so a link (or a hard link) swapped in after
            # the check above reached the workspace (F1a1b-melchior,
            # F1a1b-caspar). The copy itself refuses them now.
            _copy_tree_without_links(
                self._env.magi_dir, workspace / MAGI_DIR_NAME,
                _skip_top_level_logs(self._env.magi_dir))
            subprocess.run(git_command(workspace, "init", "-q"), check=True,
                           env=git_env(), capture_output=True,
                           timeout=GIT_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError, shutil.Error) as exc:
            # MAGI FIX (S6 loop 15): CalledProcessError's str() carries no
            # captured stderr, so git's own reason was dropped (F1a1-b1).
            raise HarnessError("could not build the review workspace at %s: %s"
                               % (workspace, _error_detail(exc))) from exc
        # MAGI FIX (MS3 §6 loop14, R7a1): a relay that cannot be staged is known before any setup
        # review is paid for; the run is then reported unrunnable with no setup spent.
        if definition.records_requests:
            config = workspace.joinpath(*CONFIG_PATH_PARTS)
            try:
                relay_upstream(config)
            except RelayUnavailable as exc:
                self._unrunnable_cause = str(exc)
                return workspace
            # MAGI FIX (MS3 §6 loop15, R7a1 Melchior): the rest of the relay's staging checks run
            # now too, on a copy, so a configuration they would refuse costs no setup review and
            # is reported unrunnable instead of failing the harness after the spend.
            problems = relay_staging_problems(config)
            if problems:
                self._unrunnable_cause = "the relay cannot be staged: " + "; ".join(problems)
                return workspace
        self._run_setup(definition, workspace)
        self._write_files(definition, workspace)
        # A tracked file the run rewrites (R20's dirty copy) is no untracked file git lists.
        committed = {path for step in definition.setup if isinstance(step, Commit)
                     for path, _ in step.files}
        verify_visible(workspace, [path for path, _ in definition.files
                                   if path not in committed and path not in definition.ignored])
        verify_hidden(workspace, definition.ignored)
        return workspace

    def _write_files(self, definition: RunDefinition,
                     root: pathlib.Path) -> None:
        """Write the files a run reads under *root*.

        Args:
            definition: The run about to execute.
            root: The directory the paths are relative to.

        Raises:
            HarnessError: If a file cannot be written, or its path leaves
                *root*.
        """
        if not definition.files:
            return
        root = _resolved(root, "the workspace of run %s" % definition.run_id)
        for relative, body in definition.files:
            # Containment is checked on the RESOLVED target: resolve() follows
            # every symlink and collapses every "..", so a link under *root*
            # that points outside lands outside and is refused like "../x".
            target = _resolved(root / relative, "a file of run %s" % definition.run_id)
            if root not in target.parents:
                raise HarnessError(
                    "run %s declares a file outside its workspace: %s"
                    % (definition.run_id, relative))
            try:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(body)
            except OSError as exc:
                raise HarnessError(
                    "could not write %s for run %s: %s"
                    % (target, definition.run_id, exc)) from exc

    def archive(self, result: RunResult) -> None:
        """Write one run's command and streams to the environment, scrubbed.

        Each setup invocation's capture goes under ``<run>/setup-<n>`` the same
        way. A setup invocation that hung is the run's own capture (the run's
        hang), so it is under ``<run>`` itself: with the setup's command when it
        left a partial capture, else an empty one carrying the measured command.

        Called per result and immediately, never in a batch at the end: a
        harness that dies mid-run should leave the outputs it already had.

        The passphrase is scrubbed alongside whatever the definition declared.
        It is not in ``planted`` because it is not something one run puts in
        front of the product -- every run gets it -- but it reaches the child
        all the same, so the archive has to be clean of it too.

        Args:
            result: What to persist.

        Raises:
            HarnessError: If the directory or its files cannot be written.
        """
        directory = pathlib.Path(self._env.runs_dir) / result.run_id
        secrets = tuple(result.planted) + (self._passphrase_secret(),)
        # MAGI FIX (S6 B2 loop1): each setup invocation too, under ``setup-<n>`` (1-based, in order):
        # they rode only on the in-memory result.
        captures = [(directory, result.output)] + [
            (directory / ("setup-%d" % number), output)
            for number, output in enumerate(result.setup_outputs, start=1)]
        try:
            for where, output in captures:
                where.mkdir(parents=True, exist_ok=True)
                for name, body in self._archive_parts(output).items():
                    (where / name).write_bytes(scrub(body, secrets))
        except OSError as exc:
            raise HarnessError(
                "could not archive run %s to %s: %s"
                % (result.run_id, directory, exc)
            ) from exc

    @staticmethod
    def _archive_parts(output: ProductOutput) -> dict:
        """The four parts :meth:`archive` writes for one capture, unscrubbed.

        Args:
            output: The capture.

        Returns:
            dict: ``command``, ``stdout``, ``stderr`` and ``exit_code``, each as bytes.
        """
        return {
            "command": " ".join(output.command).encode("utf-8", errors="replace"),
            "stdout": output.stdout,
            "stderr": output.stderr,
            "exit_code": str(output.exit_code).encode("ascii"),
        }

    def _command(self, definition: RunDefinition) -> list[str]:
        """The argv for one definition, with the workspace resolved.

        Args:
            definition: The run.

        Returns:
            list[str]: The arguments, without the program name.

        Raises:
            HarnessError: If the review workspace cannot be resolved.
        """
        root = str(self._env.root)
        resolved = {WORKSPACE_TOKEN: root}
        if REVIEW_WORKSPACE_TOKEN in definition.argv:
            # MAGI FIX (S6 loop 11, F1a-m1): resolved, because the product starts with
            # cwd = this workspace and a relative -w would be joined to it a second time.
            resolved[REVIEW_WORKSPACE_TOKEN] = str(
                _resolved(self._review_workspace(), "the review workspace"))
        return [resolved.get(word, word) for word in definition.argv]

    def _invoke(self, definition: RunDefinition,
                stdin: bytes) -> ProductOutput:
        """Run the product once for *definition*.

        For a run with an error backend (:data:`ERROR_BACKEND_TOKEN`), how
        many requests the backend answered is appended to the run's
        ``_reached`` record, even when the run times out or fails.

        Args:
            definition: The run.
            stdin: What to hand the child, already built.

        Returns:
            ProductOutput: The capture, unscrubbed.

        Raises:
            ProductOutputError: If the product could not be started, or
                :class:`~smoke.errors.TimedOut` if it did not finish in time.
        """
        declared = dict(definition.env)
        if ERROR_BACKEND_TOKEN not in declared.values():
            return self._invoke_with(definition, declared, stdin)
        # MAGI FIX (S6 loop 29): nothing recorded whether the product reached
        # the backend, so a run whose requests went elsewhere (a proxy) let S10
        # search output that never walked the error path (F1a1b-melchior).
        log = RequestLog()
        try:
            with self._authenticated_backend(definition, log) as url:
                resolved = {name: (url if value == ERROR_BACKEND_TOKEN else value)
                            for name, value in declared.items()}
                # MAGI FIX (S6 B2 loop3): behind a proxy the error backend saw
                # nothing; the proxy goes, MAGI_PROVIDER stays (the run measures
                # the product's own provider path, not a forced one).
                resolved.update(_proxy_removal())
                return self._invoke_with(definition, resolved, stdin)
        finally:
            self._reached.append(log.total)

    @contextlib.contextmanager
    def _authenticated_backend(self, definition: RunDefinition, log=None):
        """Serve an error backend the product must AUTHENTICATE against.

        The credential goes into the URL's authority, not only into a header,
        and that is the whole point of the run. The defect it guards lives in
        the vault percent-encoding a credential into the authority: a reserved
        character there moves the last ``@`` that ``redact_url`` anchors on,
        and the function used to return its input unchanged. A credential
        carried in ``Authorization`` never travels that path.

        The product refuses a literal credential in ``base_url`` -- measured,
        with a message that names the placeholder mechanism and does not echo
        the value -- so the credential travels through the vault and the URL
        carries placeholders. The entries are removed afterwards: one left
        behind makes the next run's endpoint authenticated by accident.

        Args:
            definition: The run, for the secret it declares planting.
            log: A :class:`RequestLog` the backend records every request in
                (:func:`error_backend`), or ``None``.

        Yields:
            str: The authenticated URL to hand the product.
        """
        password = definition.planted[0].value if definition.planted else ""
        with error_backend(log) as url:
            # The plant sits INSIDE the try, so a `vault set` that fails
            # part-way still reaches the removal for the entries that did land.
            # Outside it, a failure on the third of four left the first two in
            # the persistent vault with no cleanup path -- and unlike the
            # rotation marker, nothing recovers these.
            planted: list[str] = []
            try:
                for name in PLACEHOLDER_ENTRIES:
                    self._vault_set(
                        name,
                        (password if name.endswith("PASSWORD")
                         else BACKEND_USER).encode("utf-8"))
                    planted.append(name)
                yield url.replace(
                    "http://",
                    "http://%s:%s@" % (USER_PLACEHOLDER, PASSWORD_PLACEHOLDER))
            finally:
                self._remove_placeholders(planted)

    def _remove_placeholders(self, planted: list[str]) -> None:
        """Take every placeholder back out, whatever happened to the others.

        Each removal gets its own attempt: one raising used to skip the rest,
        so a single slow `vault rm` left three entries behind. A failure here
        is reported once, after all four have been tried, because an entry left
        in the vault makes the NEXT run's endpoint authenticated by accident
        and that is worth surfacing rather than swallowing.

        Only what was actually planted is removed. Sweeping all four blindly
        would call ``vault rm`` on names this run never wrote, and a product
        that refuses to remove what is not there would then be reported as a
        leak that does not exist.

        It WARNS rather than raises, and the distinction is the whole point.
        This runs from a ``finally``, so raising replaces whatever exception
        is already in flight -- R6's own ``TimedOut`` among them, which the
        runner needs in order to substitute CANNOT_TEST for S10 -- and then
        escapes ``execute``. Main types only ``PreflightError`` and
        ``HarnessError``, so it would reach the last-resort catch and exit 3,
        which says the HARNESS failed. The event is one ``vault rm`` the
        product refused, and a leftover entry is inert besides: the preflight
        regenerates the environment's ``magi.toml`` on every run, so no
        ``base_url`` declares the placeholders that would read them back.

        Args:
            planted: The entries this run really wrote, in order.
        """
        failed = []
        for name in planted:
            try:
                self._vault_remove(name)
            except (OSError, ProductOutputError) as exc:
                failed.append("%s (%s)" % (name, exc))
        if failed:
            print("[runs] the run left placeholder entries in the vault: %s. "
                  "The next preflight sweeps them." % "; ".join(failed),
                  file=sys.stderr)

    def _invoke_with(self, definition: RunDefinition,
                     declared: dict, stdin: bytes) -> ProductOutput:
        """Run the product once with *declared* overlaid on its environment.

        Args:
            definition: The run.
            declared: The environment the definition asks for, already
                resolved.
            stdin: What to hand the child.

        Returns:
            ProductOutput: The capture, unscrubbed.

        Raises:
            ProductOutputError: If the product could not be started, or
                :class:`~smoke.errors.TimedOut` if it did not finish in time.
        """
        overlay = {PASSPHRASE_VARIABLE: self._config.passphrase}
        overlay.update(declared)
        # MAGI FIX (S6 loop 4): a review run starts IN its workspace, so its
        # relative input ('gen', '.', '../smoke-hostile-target') names the same
        # path whether the product joins it to -w or to its working directory;
        # R16's '.' was the harness's own directory otherwise (F1-2).
        cwd = (self._review_workspace()
               if REVIEW_WORKSPACE_TOKEN in definition.argv else None)
        return self._binary.invoke(
            self._command(definition), stdin=stdin,
            env=overlay, timeout=definition.timeout_s, cwd=cwd)

    def _stdin_for(self, definition: RunDefinition) -> bytes:
        """What actually goes on the run's standard input.

        ``payload_size`` was a declaration nothing read, so the one run that
        exists to carry a quarter of a megabyte went out with its 53-byte
        prompt -- and S8 would have asserted a token floor against a size the
        product never received, which S8's own trap text forbids. The
        declaration is load-bearing now: a run marked :data:`PAYLOAD_LARGE` is
        handed its prompt followed by the generated body.

        The size comes from the CONFIG and not from the module constant, so an
        operator who lowers ``[payload].target_bytes`` for a backend that
        cannot take the default gets the size they asked for rather than a copy
        that forgot to update.

        Args:
            definition: The run about to execute.

        Returns:
            bytes: The prompt, plus the generated payload for a large run.
        """
        if definition.payload_size != PAYLOAD_LARGE:
            return definition.stdin
        # A tree too small to build the payload is a fact about the CHECKOUT,
        # not a bug in the harness, and exit 3 is reserved for the latter. The
        # run goes out carrying its prompt alone, and S8 -- which compares what
        # the run CARRIED against what was declared -- reports CANNOT_TEST
        # naming the shortfall. That branch already existed and nothing could
        # reach it.
        # The executor's OWN binary, not the module-level accessor: this
        # class is handed everything it needs, and reaching for module
        # state here would make it depend on configure() having run.
        try:
            body = PayloadBuilder(self._binary.repo_root).build(
                self._config.payload_target_bytes)
        except PayloadTooSmall:
            return definition.stdin
        return definition.stdin + body

    def _passphrase_secret(self) -> PlantedSecret:
        """The environment's passphrase, as something the scrubber can remove.

        Returns:
            PlantedSecret: Labelled so a reader of an archived run can tell a
            scrubbed artifact from one that never carried the value.
        """
        return PlantedSecret(self._config.passphrase, "vault passphrase")

    @contextlib.contextmanager
    def _rotated_credential(self):
        """Rotate the backend credential for the body, and put it back after.

        Three pieces, each covering a different death. The marker is written
        BEFORE the credential moves, so a process killed in between leaves a
        vault the next preflight can recognise -- written afterwards it would
        be absent in exactly the case it exists for. The restore runs on
        BOTH exits -- the caller has an ``except`` and an ``else`` -- covering
        a failure and an orderly completion alike. What neither covers is a
        power cut, and that is what the marker is for.

        The marker is a separate entry recognised by NAME rather than a
        sentinel recognised by its value, and that is forced by the product:
        it never prints a stored value, so a preflight cannot read one back.

        Yields:
            dict | None: The per-table row counts taken before anything moved,
            so the scenario can tell "the history survived" from "some history
            is there". None when they could not be read.

        Raises:
            HarnessError: If there is no real credential to restore. Rotating a
                value the harness cannot put back would destroy it, so this is
                checked BEFORE anything is written.
        """
        credential = self._real_credential()
        if not credential:
            raise HarnessError(
                "the run that rotates the backend credential has nothing to "
                "put back: export %s, which smoke.toml names as the variable "
                "holding it" % self._config.backend_key_env
            )
        name = self._config.backend_key_env
        baseline = self._history_counts()
        try:
            # Typed for the same reason the restore is: reading the exit code
            # widened what these can raise from "could not start the product"
            # to "the product ran and refused", and an untyped one here
            # escapes execute into main's last-resort catch -- a traceback and
            # exit 3, which says the HARNESS failed.
            self._vault_set(ROTATION_MARKER, ROTATION_MARKER_VALUE)
        except (OSError, ProductOutputError) as exc:
            raise HarnessError(
                "the rotation could not write its marker, so a death part "
                "way through would leave no way to recover: %s" % exc
            ) from exc
        try:
            self._vault_set(name, ROTATION_SENTINEL)
            yield baseline
        except BaseException:
            # The LANGUAGE answers "was something already failing?", rather
            # than sys.exc_info(), which reports the innermost exception being
            # handled anywhere on the stack -- so a caller that happened to be
            # inside an unrelated except block would have made the restore
            # suppress a genuine failure and blame an exception that had
            # already finished. No production caller does that today, which is
            # exactly why it would have gone unnoticed.
            self._restore(name, credential, in_flight=True)
            raise
        else:
            self._restore(name, credential, in_flight=False)

    def _restore(self, name: str, credential: str,
                 in_flight: bool) -> None:
        """Put the real credential back and drop the marker.

        Runs on both exits of the rotation, and the three rules that follow
        from that were learned the expensive way on the placeholder path.

        **It raises a TYPED error.** A ``ProductOutputError`` escaping here
        reaches main's last-resort catch, which is a traceback and exit 3 --
        the code reserved for a defect in the HARNESS -- with no report and
        every finding from every completed run discarded. The event is a
        ``vault set`` the product refused.

        **It stops the run, unlike a leftover placeholder.** Not because the
        sentinel would be used -- it would not. The product resolves the key
        env-first (``resolve_openai_key``), step 3 of the preflight requires
        the real value in the environment, and every child inherits it, so a
        vault entry holding the sentinel is shadowed. What makes this
        different is the MARKER: the rotation writes one before it moves the
        credential, precisely so a death in the middle is recoverable, and
        the restore is what clears it. A restore that quietly failed while
        the removal succeeded leaves the environment rotated with nothing
        left to say so -- the one state the marker's ordering exists to
        prevent.

        **It never replaces an exception already in flight.** R7's own
        ``TimedOut`` is what the runner needs in order to substitute
        CANNOT_TEST for the scenarios that read the run.

        Args:
            name: The variable the backend credential lives under.
            credential: The real value to put back.
            in_flight: Whether the run was already failing when this ran. The
                caller knows, because it has an ``except`` and an ``else``;
                asking ``sys.exc_info()`` here would answer a broader
                question -- the innermost exception being handled anywhere on
                the stack, unrelated ones included.

        Raises:
            HarnessError: If a vault write failed and nothing else was
                already failing.
        """
        try:
            self._vault_set(name, credential.encode("utf-8"))
            self._vault_remove(ROTATION_MARKER)
        except (OSError, ProductOutputError) as exc:
            if in_flight:
                print("[runs] the rotated backend credential could not be "
                      "restored (%s), and the run was already failing. The "
                      "next preflight restores it from %s."
                      % (exc, name), file=sys.stderr)
                return
            raise HarnessError(
                "the rotated backend credential could not be restored: %s. "
                "The environment still holds the sentinel, so every backend "
                "run would fail to authenticate. The next preflight restores "
                "it from %s; if that also fails, run --reset-env."
                % (exc, name)
            ) from exc

    def _real_credential(self) -> str:
        """The credential the rotation has to be able to restore.

        Resolved lazily rather than in the constructor: only one run rotates,
        so every other executor would otherwise read a variable it never uses.

        Returns:
            str: What was handed in, or the value of the variable the
            configuration names. An explicitly empty string is an answer --
            "there is none" -- and never falls back to the environment.
        """
        if self._credential is not None:
            return self._credential
        return os.environ.get(self._config.backend_key_env, "")

    def _history_counts(self) -> dict | None:
        """The environment's per-table row counts, before the run touches it.

        Read through ``vault diagnose``, which needs NO passphrase (REQ-H32) --
        the only reason a baseline can be taken at all without unlocking the
        very envelope the run is about to rotate around.

        Returns:
            dict | None: Table name to row count, or None when the report
            could not be read. None means NOT MEASURED, and the scenario that
            reads it refuses rather than assuming zero.
        """
        try:
            output = self._binary.invoke(
                [_VAULT_SUBCOMMAND, "-w", str(self._env.root), "diagnose"],
                stdin=b"", env={}, timeout=VAULT_TIMEOUT_S)
        except (OSError, ProductOutputError, TimedOut):
            return None
        if output.exit_code != 0:
            return None
        return diagnose_counts(output.stdout) or None

    def _vault_set(self, name: str, value: bytes) -> None:
        """Store one secret, overwriting without asking.

        Args:
            name: The entry's name.
            value: The value, fed on standard input -- never as an argument,
                which any process on the machine could read.

        Raises:
            ProductOutputError: If the product could not be run, or ran and
                refused. The second half is not pedantry: ``invoke`` treats a
                non-zero exit as an answer rather than an error, so without
                this check a ``vault set`` the product REFUSED returned
                normally and the rotation reported a success that never
                happened.
        """
        self._require_zero(self._binary.invoke(
            [_VAULT_SUBCOMMAND, _SET_SUBCOMMAND, name, _FORCE_FLAG,
             "-w", str(self._env.root)],
            stdin=value,
            env={PASSPHRASE_VARIABLE: self._config.passphrase},
            timeout=VAULT_TIMEOUT_S), _SET_SUBCOMMAND, name)

    def _vault_remove(self, name: str) -> None:
        """Delete one secret, skipping the confirmation.

        Args:
            name: The entry's name.

        Raises:
            ProductOutputError: If the product could not be run, or ran and
                refused. Same reason as :meth:`_vault_set`.
        """
        self._require_zero(self._binary.invoke(
            [_VAULT_SUBCOMMAND, _REMOVE_SUBCOMMAND, name, _FORCE_FLAG,
             "-w", str(self._env.root)],
            stdin=b"",
            env={PASSPHRASE_VARIABLE: self._config.passphrase},
            timeout=VAULT_TIMEOUT_S), _REMOVE_SUBCOMMAND, name)

    @staticmethod
    def _require_zero(output, verb: str, name: str):
        """Turn a refusal into the error the callers already handle.

        Args:
            output: What the invocation captured.
            verb: The vault subcommand, for the message.
            name: The entry it acted on.

        Raises:
            ProductOutputError: When it exited non-zero, carrying the
                product's own stderr rather than a summary of it.
        """
        if output.exit_code != 0:
            raise ProductOutputError(
                "vault %s %s exited %d: %s"
                % (verb, name, output.exit_code,
                   output.stderr.decode("utf-8", errors="replace").strip()))
