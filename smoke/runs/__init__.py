# Author: Julian Bolivar
# Version: 0.28.1
# Date: 2026-12-15

"""The single door between a scenario and the product.

``run=None`` never meant *leaves the product alone*. Several standalone
scenarios invoke it -- one runs the product's ``init``, another exercises a
workdir flag, another passes a blank environment variable -- and the dependency
rule of section 2.1 says a scenario reaches the product **through this module**,
never by importing the binary itself. Offering only the named shared runs left
those scenarios with no legal path at all, which was a hole in the design rather
than an edge case for an implementer to improvise around.

What separates a shared run from an ``invoke()`` is **cost, not rank**. The
named runs exist to amortise the trio, the large payload and a session with
accumulated history; a product ``init`` on an empty directory has nothing to
amortise, and promoting it to a shared definition would be a table row exactly
one scenario reads.

Module-level state lives behind this facade (in :mod:`smoke.runs.core`), and
this is the **second** such exception in the harness after the scenario
registry. Two is a number worth writing down, because a third gets added
without a discussion by someone reading these as precedent.
Both are write-once at startup and read-only afterwards, which is what keeps
them out of the concurrency argument, and :func:`invoke` failing loudly when
unconfigured is what makes the write-once half checkable rather than assumed.

The module is a package split by responsibility, and this facade is still the
only door. :mod:`smoke.runs.workspace` holds links, copies without links, tree
removal and git; :mod:`smoke.runs.capture` the bounded log reads;
:mod:`smoke.runs.loopback` the loopback servers and the recording relay;
:mod:`smoke.runs.scripted` the loopback backend that answers from a script;
:mod:`smoke.runs.config_surgery` the ``magi.toml`` rewrites; and
:mod:`smoke.runs.core` the run definitions, the executor and the module state.
A scenario imports ``smoke.runs`` and nothing below it (``test_dependency_rule``
checks it). Every public name is re-exported here explicitly. A private name is
reachable for the harness's own tests through :func:`__getattr__`, which reads
it from the submodule that defines it on every access; it is never bound here,
so a test that patches one has to patch the submodule that looks it up
(``test_patch_targets`` checks it).
"""

# The stdlib modules the harness's own tests patch through ``runs`` (``runs.os.replace``
# and the like patch the module object itself, which every submodule shares).
import http.server  # noqa: F401 - re-exported as runs.http
import os  # noqa: F401 - re-exported as runs.os
import shutil  # noqa: F401 - re-exported as runs.shutil
import subprocess  # noqa: F401 - re-exported as runs.subprocess
import time  # noqa: F401 - re-exported as runs.time

# Names the single-file module exposed from the harness's other modules, kept reachable.
from smoke.config import PLACEHOLDER_ENTRIES, ROTATION_MARKER  # noqa: F401
from smoke.payload import PayloadBuilder  # noqa: F401
from smoke.product import ProductOutput  # noqa: F401
from smoke.runs import capture, config_surgery, core, loopback, scripted, workspace
from smoke.runs.workspace import (CHANGED_AFTER_LISTING, Commit, GIT_ENV_PREFIX, GIT_TIMEOUT_S, GIT_VISIBLE_QUERY,
                                  HARD_LINKED, HARNESS_GIT_CONFIG, JUNCTION_REPARSE_TAG, LINK_NOT_FOLLOWED,
                                  LOG_DIR_PARTS, MAX_COPIED_MAGI_ENTRIES, MAX_REVIEW_LOG_ENTRIES, NOT_A_REGULAR_FILE,
                                  PRODUCT_GIT_VARIABLES, PRODUCT_MAX_OPERATOR_GIT_CONFIG_ENTRIES,
                                  PRODUCT_OPERATOR_GIT_PREFIXES, PRODUCT_OPERATOR_GIT_VARIABLES, READ_CHUNK_BYTES,
                                  REPOSITORY_ROOT, TRIMMED_TRAILING, commit_files, git_command, git_env,
                                  protected_candidates, same_product_name, verify_hidden, verify_visible,
                                  visible_paths)
from smoke.runs.capture import (MAX_ENVIRONMENT_LOG_FILE_BYTES, MAX_ENVIRONMENT_LOG_TOTAL_BYTES,
                                MAX_REVIEW_LOG_FILE_BYTES, MAX_REVIEW_LOG_TOTAL_BYTES, OVER_ENTRY_CAP, OVER_FILE_CAP,
                                OVER_TOTAL_CAP, read_log_files)
from smoke.runs.loopback import (BACKEND_USER, BoundedThreadsMixIn, CREDENTIAL_PLACEHOLDER, EMBEDDING_PATH_SUFFIXES,
                                 ERROR_BACKEND_STATUS, ERROR_BACKEND_TIMEOUT_S, ERROR_BACKEND_TOKEN, GATE_PATH_SUFFIXES,
                                 HTTP_REDIRECT_FIRST, HTTP_REDIRECT_LAST, MAX_CONTENT_LENGTH_DIGITS,
                                 MAX_LOOPBACK_HANDLER_THREADS, MAX_REQUEST_LINE_BYTES, MODEL_COUNTER_CHUNK_BYTES,
                                 MODEL_COUNTER_CONNECTION_DEADLINE_S, MODEL_COUNTER_MAX_RECORDED, MODEL_COUNTER_STATUS,
                                 PASSWORD_PLACEHOLDER, PROBE_PATHS, RELAY_BODY_TIMEOUT_S, RELAY_EXTRA_BYTES_WAIT_S,
                                 RELAY_MAX_BODY_BYTES, RELAY_MAX_REQUESTS, RELAY_REDIRECT_REFUSED,
                                 RELAY_SETTLE_TIMEOUT_S, RELAY_UPSTREAM_TIMEOUT_S, RelayUnavailable, RequestBodies,
                                 RequestLog, TRIO_PATH_SUFFIXES, UNPARSED_REQUEST, USER_PLACEHOLDER, embedding_bodies,
                                 error_backend, gate_bodies, model_counter, recording_relay, relayed_headers,
                                 requests_past_the_probe, trio_bodies)
from smoke.runs.scripted import (GateModel, MageReply, SCRIPTED_GATE_FAIL, SCRIPTED_GATE_KEEP, SCRIPTED_GATE_LEAN,
                                 SCRIPTED_MAX_RECORDED, SCRIPTED_VERDICTS, SCRIPTED_WINDOW_TOKENS, SEATS,
                                 SEAT_MARKER, Script,
                                 ScriptedBackend, ScriptedRequest, ToolCall, gate_models, model_calls)
from smoke.runs.config_surgery import (RESTORE_RETRY_DELAY_S, changes_besides_endpoints, embedder_pointed_away,
                                       embedding_dim, endpoints_off_the_counter, point_config_at,
                                       point_embedding_at, relay_staging_problems, relay_upstream,
                                       rewrite_code_review)
from smoke.runs.core import (Attempt, BATCH_WINDOW_FRACTION, BYTES_PER_TOKEN, COMMON_FLAGS, CONFIG_PATH_PARTS,
                             RULES_CONTEXT_PATH, RULES_CONTEXT_REVIEW_ARGV, RULES_CONTEXT_SENTINEL, DEFINITIONS,
                             DROP_FAILING_MODEL, DROP_KEEPING_MODEL, DROP_LEAN_MODEL,
                             EMBED_DOCUMENT_PREFIX, ENVELOPE_FLAGS, GATE_DROP_FINDING_COUNT, Invocation,
                             LARGE_CONSULT_CEILING_S, LARGE_CONSULT_TIMEOUT_S, LAST_ELIGIBLE_FINDING_COUNT,
                             MEASURED_WALL_CLOCK_MARGIN, MIN_MEASURED_ALLOWANCE_S,
                             PASSPHRASE_VARIABLE, PAYLOAD_LARGE, PAYLOAD_SMALL, REASON_SENTINEL, RECALL_PROMPT,
                             REPORTING_SEAT,
                             REVIEW_COMMITTED_DOC,
                             REVIEW_CONTEXT_DIR, REVIEW_DIRTY_DOC, REVIEW_DOCREV_FILE, REVIEW_FILE_BYTES, REVIEW_FLAGS,
                             REVIEW_GEN_DIR, REVIEW_GEN_PATHS, REVIEW_HISTORY_BUGGY_LINES, REVIEW_HISTORY_FILE,
                             REVIEW_KEYBLOCK_BODY_LINES, REVIEW_KEYBLOCK_DIR, REVIEW_KEYBLOCK_FILE,
                             REVIEW_KEYBLOCK_FOOTER, REVIEW_KEYBLOCK_HEADER, REVIEW_KEYBLOCK_LINES, REVIEW_MASKED_DIR,
                             REVIEW_MASKED_DOC, REVIEW_MASKED_FILE, REVIEW_MASKED_KEY, REVIEW_MASKED_PATTERN,
                             REVIEW_MIN_BATCHES, REVIEW_OUTSIDE_COMPONENT, REVIEW_OUTSIDE_PATH, REVIEW_PARENT_DOC,
                             REVIEW_ROOT_PATH, REVIEW_SECRET_PATH_SHOWN, REVIEW_SIZING_WINDOW_TOKENS,
                             REVIEW_SKIPPED_DIR, REVIEW_TOO_SHORT_TIMEOUT_S, REVIEW_WORKSPACE_DIR,
                             REVIEW_WORKSPACE_TOKEN, ROTATION_MARKER_VALUE, ROTATION_SENTINEL, RULES_A,
                             RULES_A_V2_REASON, RULES_B, RULES_BAD, RULES_NEVER_SENT_CAUSE, RULES_OUTSIDE_CAUSE,
                             RunDefinition,
                             RunExecutor, RunResult, SCRIPTED_DIR, SCRIPTED_REVIEW_ARGV, STALE_REASON,
                             SUPPRESSION_FINDINGS, SYSTEM_CAP_DEFAULT_BYTES,
                             TOY_KEY_PREFIX, TRIO_RUNS_MEASURED_S, UNMEASURED_WINDOW_TOKENS,
                             UNUSED_SUPPRESSION_FILE, VAULT_TIMEOUT_S,
                             WORKSPACE_TOKEN, archive_root, attempt, configure, context_file, invoke,
                             measured_allowance,
                             needed_runs, passphrase, payload_floor, payload_target, repo_root, reset_for_test,
                             review_context_files, review_gen_line_counts, review_input_files, review_keyblock_files,
                             review_masked_files, review_skipped_files, scratch_root, scripted_batch_files,
                             scripted_finding, scripted_source_files, workspace_root)

#: Every public name of the package, re-exported above.
__all__ = [
    "Attempt", "BACKEND_USER", "BATCH_WINDOW_FRACTION", "BYTES_PER_TOKEN", "BoundedThreadsMixIn",
    "CHANGED_AFTER_LISTING", "COMMON_FLAGS", "CONFIG_PATH_PARTS", "RULES_CONTEXT_PATH",
    "RULES_CONTEXT_REVIEW_ARGV", "RULES_CONTEXT_SENTINEL", "CREDENTIAL_PLACEHOLDER", "Commit", "DEFINITIONS",
    "DROP_FAILING_MODEL", "DROP_KEEPING_MODEL", "DROP_LEAN_MODEL", "EMBEDDING_PATH_SUFFIXES",
    "EMBED_DOCUMENT_PREFIX", "ENVELOPE_FLAGS", "ERROR_BACKEND_STATUS", "ERROR_BACKEND_TIMEOUT_S",
    "ERROR_BACKEND_TOKEN", "GATE_DROP_FINDING_COUNT", "GATE_PATH_SUFFIXES", "GIT_ENV_PREFIX", "GIT_TIMEOUT_S",
    "GIT_VISIBLE_QUERY", "GateModel", "HARD_LINKED", "HARNESS_GIT_CONFIG", "HTTP_REDIRECT_FIRST",
    "HTTP_REDIRECT_LAST", "Invocation", "JUNCTION_REPARSE_TAG", "LARGE_CONSULT_CEILING_S",
    "LARGE_CONSULT_TIMEOUT_S", "LAST_ELIGIBLE_FINDING_COUNT", "LINK_NOT_FOLLOWED", "LOG_DIR_PARTS",
    "MAX_CONTENT_LENGTH_DIGITS",
    "MAX_COPIED_MAGI_ENTRIES", "MAX_ENVIRONMENT_LOG_FILE_BYTES", "MAX_ENVIRONMENT_LOG_TOTAL_BYTES",
    "MAX_LOOPBACK_HANDLER_THREADS", "MAX_REQUEST_LINE_BYTES", "MAX_REVIEW_LOG_ENTRIES", "MAX_REVIEW_LOG_FILE_BYTES",
    "MAX_REVIEW_LOG_TOTAL_BYTES", "MEASURED_WALL_CLOCK_MARGIN", "MIN_MEASURED_ALLOWANCE_S",
    "MODEL_COUNTER_CHUNK_BYTES", "MODEL_COUNTER_CONNECTION_DEADLINE_S", "MODEL_COUNTER_MAX_RECORDED",
    "MODEL_COUNTER_STATUS", "MageReply", "NOT_A_REGULAR_FILE", "OVER_ENTRY_CAP", "OVER_FILE_CAP", "OVER_TOTAL_CAP",
    "PASSPHRASE_VARIABLE", "PASSWORD_PLACEHOLDER", "PAYLOAD_LARGE", "PAYLOAD_SMALL", "PROBE_PATHS",
    "PRODUCT_GIT_VARIABLES", "PRODUCT_MAX_OPERATOR_GIT_CONFIG_ENTRIES", "PRODUCT_OPERATOR_GIT_PREFIXES",
    "PRODUCT_OPERATOR_GIT_VARIABLES", "READ_CHUNK_BYTES", "REASON_SENTINEL", "RECALL_PROMPT", "REPORTING_SEAT",
    "RELAY_BODY_TIMEOUT_S",
    "RELAY_EXTRA_BYTES_WAIT_S", "RELAY_MAX_BODY_BYTES", "RELAY_MAX_REQUESTS", "RELAY_REDIRECT_REFUSED",
    "RELAY_SETTLE_TIMEOUT_S", "RELAY_UPSTREAM_TIMEOUT_S", "REPOSITORY_ROOT", "RESTORE_RETRY_DELAY_S",
    "REVIEW_COMMITTED_DOC", "REVIEW_CONTEXT_DIR", "REVIEW_DIRTY_DOC", "REVIEW_DOCREV_FILE", "REVIEW_FILE_BYTES",
    "REVIEW_FLAGS", "REVIEW_GEN_DIR", "REVIEW_GEN_PATHS", "REVIEW_HISTORY_BUGGY_LINES", "REVIEW_HISTORY_FILE",
    "REVIEW_KEYBLOCK_BODY_LINES", "REVIEW_KEYBLOCK_DIR", "REVIEW_KEYBLOCK_FILE", "REVIEW_KEYBLOCK_FOOTER",
    "REVIEW_KEYBLOCK_HEADER", "REVIEW_KEYBLOCK_LINES", "REVIEW_MASKED_DIR", "REVIEW_MASKED_DOC",
    "REVIEW_MASKED_FILE", "REVIEW_MASKED_KEY", "REVIEW_MASKED_PATTERN", "REVIEW_MIN_BATCHES",
    "REVIEW_OUTSIDE_COMPONENT", "REVIEW_OUTSIDE_PATH", "REVIEW_PARENT_DOC", "REVIEW_ROOT_PATH",
    "REVIEW_SECRET_PATH_SHOWN", "REVIEW_SIZING_WINDOW_TOKENS", "REVIEW_SKIPPED_DIR", "REVIEW_TOO_SHORT_TIMEOUT_S",
    "REVIEW_WORKSPACE_DIR", "REVIEW_WORKSPACE_TOKEN", "ROTATION_MARKER_VALUE", "ROTATION_SENTINEL",
    "RULES_A", "RULES_A_V2_REASON", "RULES_B", "RULES_BAD", "RULES_NEVER_SENT_CAUSE", "RULES_OUTSIDE_CAUSE",
    "RelayUnavailable", "RequestBodies", "RequestLog",
    "RunDefinition", "RunExecutor", "RunResult",
    "SCRIPTED_DIR", "SCRIPTED_GATE_FAIL", "SCRIPTED_GATE_KEEP", "SCRIPTED_GATE_LEAN", "SCRIPTED_MAX_RECORDED",
    "SCRIPTED_REVIEW_ARGV",
    "SCRIPTED_VERDICTS", "SCRIPTED_WINDOW_TOKENS", "SEATS", "SEAT_MARKER", "STALE_REASON", "SUPPRESSION_FINDINGS",
    "SYSTEM_CAP_DEFAULT_BYTES", "Script",
    "ScriptedBackend", "ScriptedRequest",
    "TOY_KEY_PREFIX", "TRIMMED_TRAILING", "TRIO_PATH_SUFFIXES", "TRIO_RUNS_MEASURED_S", "ToolCall",
    "UNMEASURED_WINDOW_TOKENS", "UNPARSED_REQUEST", "UNUSED_SUPPRESSION_FILE", "USER_PLACEHOLDER", "VAULT_TIMEOUT_S",
    "WORKSPACE_TOKEN",
    "archive_root", "attempt", "changes_besides_endpoints", "commit_files", "configure", "context_file",
    "embedder_pointed_away",
    "embedding_bodies", "embedding_dim", "endpoints_off_the_counter", "error_backend", "gate_bodies", "gate_models",
    "git_command",
    "git_env", "invoke", "measured_allowance", "model_calls", "model_counter", "needed_runs", "passphrase",
    "payload_floor", "payload_target", "point_config_at", "point_embedding_at", "protected_candidates",
    "read_log_files", "recording_relay", "relay_staging_problems", "relay_upstream", "relayed_headers", "repo_root",
    "requests_past_the_probe", "reset_for_test", "review_context_files", "review_gen_line_counts",
    "review_input_files", "review_keyblock_files", "review_masked_files", "review_skipped_files",
    "rewrite_code_review", "same_product_name", "scratch_root", "scripted_batch_files", "scripted_finding",
    "scripted_source_files",
    "trio_bodies", "verify_hidden", "verify_visible", "visible_paths",
    "workspace_root",
]

#: Where a private name is read from, lowest layer first: a higher submodule imports a lower
#: one's name, so the first hit is the module that defines it.
_HOMES = (workspace, capture, loopback, scripted, config_surgery, core)


def __getattr__(name: str):
    """Read a private name from the submodule that holds it, on every access.

    The module state (``_binary``, ``_env``, ``_config``) and the private helpers
    are never bound in the facade: a binding taken at import time would go stale
    the moment :func:`configure` or :func:`reset_for_test` rebinds the original,
    and a patch on it would reach no caller.

    Args:
        name: The attribute Python did not find on the facade.

    Returns:
        object: The value bound to *name* in the first of :data:`_HOMES` that holds it.

    Raises:
        AttributeError: When no submodule holds *name*.
    """
    for home in _HOMES:
        try:
            return vars(home)[name]
        except KeyError:
            continue
    raise AttributeError("module %r has no attribute %r" % (__name__, name))
