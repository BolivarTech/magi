# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12
"""Tests for the CLI surface and the four exit codes."""

import contextlib
import io
import pathlib
import re
import shutil
import subprocess
import sys
import unittest
from unittest import mock

from smoke import __main__ as main
from smoke.lock import RunLock
from smoke.preflight import BackendStatus
from smoke.product import ProductOutput
from smoke.runs import RunResult
from smoke.env import Growth
from smoke.errors import HarnessError, PreflightError
from smoke.registry import (DECLARED_ASSERTION_COUNT,
                            DECLARED_SCENARIO_COUNT, DEFAULT_REGISTRY)
from smoke.__main__ import (
    EXIT_HARNESS,
    EXIT_NOT_PASSED,
    EXIT_OK,
    EXIT_PREFLIGHT,
    exit_code_for,
    parse_args,
)
from smoke.outcome import Outcome
from smoke.runner import StampedFinding
from smoke.tests import support

#: How long the child interpreter is given to import the entry point, in
#: seconds. It imports modules and touches no network, so anything past this is
#: hung rather than slow.
_IMPORT_TIMEOUT_S = 120


def _finding(outcome: Outcome) -> StampedFinding:
    return StampedFinding("S1", "it holds", outcome, "", None)


class ExitCodeTests(unittest.TestCase):
    """Each code means one thing, and 3 is never a verdict."""

    def test_all_pass_exits_zero(self) -> None:
        self.assertEqual(EXIT_OK, exit_code_for([_finding(Outcome.PASS)]))

    def test_out_of_scope_does_not_count_against_a_green_run(self) -> None:
        findings = [_finding(Outcome.PASS), _finding(Outcome.OUT_OF_SCOPE)]
        self.assertEqual(EXIT_OK, exit_code_for(findings))

    def test_a_fail_exits_one(self) -> None:
        self.assertEqual(EXIT_NOT_PASSED, exit_code_for([_finding(Outcome.FAIL)]))

    def test_a_cannot_test_also_exits_one(self) -> None:
        self.assertEqual(
            EXIT_NOT_PASSED, exit_code_for([_finding(Outcome.CANNOT_TEST)])
        )

    def test_the_four_codes_are_distinct(self) -> None:
        self.assertEqual(
            4, len({EXIT_OK, EXIT_NOT_PASSED, EXIT_PREFLIGHT, EXIT_HARNESS})
        )

    def test_a_harness_failure_prints_the_notes_it_carries(self) -> None:
        """[MAGI §6 MS2 loop 27, F1a1-melchior] a refusal run that fails after
        reaching the counter attaches what it sent as a note; printing only
        the message dropped it from the exit-3 report."""
        error = HarnessError("the stand-in failed")
        error.add_note("requests the counter saw: POST /api/chat")
        stderr = io.StringIO()
        with mock.patch.object(main.SmokeConfig, "load", side_effect=error), \
                contextlib.redirect_stderr(stderr):
            code = main.main(["--smoke-1"])
        self.assertEqual(EXIT_HARNESS, code)
        self.assertIn("harness failure: the stand-in failed", stderr.getvalue())
        self.assertIn("requests the counter saw: POST /api/chat", stderr.getvalue())

    def test_a_preflight_failure_prints_the_notes_it_carries(self) -> None:
        """[MAGI §6 MS2 loop 28, F1a1-caspar] notes were printed for a
        harness failure only; any other exception that reaches the outer
        guard prints them with its traceback, but a preflight failure is
        reported by its message alone and lost them."""
        error = PreflightError("the backend is down")
        error.add_note("requests the counter saw: POST /api/chat")
        stderr = io.StringIO()
        with mock.patch.object(main.SmokeConfig, "load", side_effect=error), \
                contextlib.redirect_stderr(stderr):
            code = main.main(["--smoke-1"])
        self.assertEqual(EXIT_PREFLIGHT, code)
        self.assertIn("requests the counter saw: POST /api/chat", stderr.getvalue())


class ArgumentTests(unittest.TestCase):
    """No --defaults flag exists; absent --profile is the certifying mode."""

    def test_absent_profile_is_none(self) -> None:
        self.assertIsNone(parse_args(["--smoke-2"]).profile)

    def test_profile_is_captured(self) -> None:
        parsed = parse_args(["--smoke-1", "--profile", "smoke/smoke.toml"])
        self.assertEqual("smoke/smoke.toml", parsed.profile)

    def test_smoke_1_and_smoke_2_are_mutually_exclusive(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--smoke-1", "--smoke-2"])

    def test_init_env_and_reset_env_are_mutually_exclusive(self) -> None:
        with self.assertRaises(SystemExit):
            parse_args(["--init-env", "--reset-env"])


class AmbientOrderingTests(unittest.TestCase):
    """The environment's [memory] table is read AFTER the preflight writes it.

    Step 7b is what normalises ``magi.toml``. Reading the table before it
    means S9's saturation ceiling derives from the PREVIOUS run's file, or
    from nothing at all on a first run where the file does not exist yet --
    and then 3b is CANNOT_TEST, assertion 3 degrades with it, and no
    certificate can be emitted on a fresh environment. The tree snapshot has
    the opposite requirement and must still be taken before.

    Checked against the source: the two reads have to sit on opposite sides of
    the preflight call, and nothing else in this module can say which side.
    """

    def test_the_memory_table_is_read_after_the_preflight_runs(self) -> None:
        text = pathlib.Path(main.__file__).read_text(encoding="utf-8")
        preflight = text.index("Preflight(config, env, binary")
        settings = text.index("env.memory_settings()")
        snapshot = text.index("capture_tree(REPO_ROOT)")
        self.assertLess(snapshot, preflight,
                        "the tree snapshot must precede the preflight")
        self.assertGreater(settings, preflight,
                           "the memory table must be read after step 7b "
                           "writes magi.toml")

class RegistrationOnTheProductPathTests(unittest.TestCase):
    """The scenarios have to be registered on the path the OPERATOR takes."""

    def test_running_the_module_registers_the_scenarios(self) -> None:
        """A SUBPROCESS, and that is the whole value of this test.

        In this process every scenario module has already been imported by the
        scenario tests, so ``DEFAULT_REGISTRY`` is populated no matter what
        ``smoke.__main__`` does. Only a fresh interpreter that imports nothing
        but the entry point can answer whether the operator's ``python -m
        smoke`` sees any scenario at all.

        Without this the harness ran to completion, evaluated NOTHING, and
        exited 0 -- a green run over an empty registry, which is the exact
        shape of guardian this harness exists to refuse. The reconciliation
        cannot catch it: with nothing registered, registered, invoked and
        reported are all empty and every set difference is empty too.
        """
        result = subprocess.run(
            [sys.executable, "-c",
             "import smoke.__main__;"
             "from smoke.registry import DEFAULT_REGISTRY;"
             "print(len(DEFAULT_REGISTRY.registered_ids()))"],
            cwd=str(pathlib.Path(__file__).resolve().parent.parent.parent),
            capture_output=True, text=True, timeout=_IMPORT_TIMEOUT_S,
            check=True,
        )
        self.assertGreater(int(result.stdout.strip()), 0,
                           "python -m smoke would evaluate nothing and exit 0")


class ImportTimeFailureTests(unittest.TestCase):
    """A scenario module that cannot import is a HARNESS failure, exit 3.

    The scenarios are registered by a side-effect import at module level, so
    a module that raises while importing does so before ``main`` exists to
    catch anything. Python's own answer to an uncaught exception is exit 1 --
    and in this harness exit 1 means "a scenario did not pass", which is a
    verdict on the PRODUCT. A syntax error in the harness would have been
    reported as the product failing.

    Driven in a SUBPROCESS over a copied tree, because the failure happens at
    import and cannot be reached from a process that has already imported the
    module successfully.
    """

    def _broken_tree(self, relative: str) -> pathlib.Path:
        """Copy the package and make one module raise on import.

        Args:
            relative: The module to break, relative to ``smoke/``.

        Returns:
            pathlib.Path: The root to run ``python -m smoke`` from.
        """
        root = support.scratch_dir(self)
        shutil.copytree(pathlib.Path(main.__file__).parent, root / "smoke")
        target = root / "smoke" / relative
        target.write_text("raise RuntimeError('deliberately broken')\n",
                          encoding="utf-8")
        return root

    def _exit_code(self, root: pathlib.Path):
        """Run the harness from *root* and return its exit code and stderr.

        Args:
            root: The tree to run in.

        Returns:
            tuple[int, str]: The exit code and what reached standard error.
        """
        result = subprocess.run(
            [sys.executable, "-m", "smoke", "--smoke-1"], cwd=str(root),
            capture_output=True, text=True, timeout=_IMPORT_TIMEOUT_S)
        return result.returncode, result.stderr

    def test_a_harness_module_that_cannot_import_also_exits_three(self) -> None:
        """The other half, and the half the first fix left open.

        Wrapping only the scenario import covers the module that registers
        scenarios and leaves every other ``from smoke...`` above it exiting 1
        -- so a syntax error in the report, the runner or the registry was
        still reported as the product having failed. There is nothing special
        about the scenario package here: the whole harness-loading phase is
        one operation, and either all of it names its own exit code or none
        of it does.
        """
        code, stderr = self._exit_code(self._broken_tree("report.py"))
        self.assertEqual(EXIT_HARNESS, code,
                         "a harness module that cannot import must not report "
                         "the product as having failed")
        self.assertIn("deliberately broken", stderr)

    def test_a_review_input_too_small_for_its_batches_exits_three(self) -> None:
        """[MAGI §6 MS2 loop 18, F1a1-melchior] ``DEFINITIONS`` builds the
        review input at import, so the batch-size invariant raises while
        ``smoke.runs`` loads; that is the harness's own defect, never a
        product verdict."""
        root = support.scratch_dir(self)
        shutil.copytree(pathlib.Path(main.__file__).parent, root / "smoke")
        target = root / "smoke" / "runs" / "core.py"
        source = target.read_text(encoding="utf-8").replace("\r", "")
        # [MAGI §6 MS2 loop 28, F1b2b-balthasar] the rewrite matched one exact spelling of the line; it now
        # takes any value and spacing, and still insists on exactly one definition to rewrite.
        definition = re.compile(r"^REVIEW_FILE_BYTES[ \t]*=[ \t]*[\d_]+[ \t]*$", re.M)
        self.assertEqual(1, len(definition.findall(source)),
                         "smoke/runs/core.py must define REVIEW_FILE_BYTES once, as an integer literal")
        target.write_text(definition.sub("REVIEW_FILE_BYTES = 1000", source), encoding="utf-8")
        code, stderr = self._exit_code(root)
        self.assertEqual(EXIT_HARNESS, code,
                         "a broken harness invariant must not report the "
                         "product as having failed")
        self.assertIn("the generated review input is", stderr)

    def test_a_scenario_that_cannot_import_exits_three(self) -> None:
        root = support.scratch_dir(self)
        shutil.copytree(pathlib.Path(main.__file__).parent, root / "smoke")
        broken = root / "smoke" / "scenarios" / "broken.py"
        broken.write_text("raise RuntimeError('deliberately broken')\n",
                          encoding="utf-8")
        package = root / "smoke" / "scenarios" / "__init__.py"
        package.write_text(
            package.read_text(encoding="utf-8")
            + "\nfrom smoke.scenarios import broken  # noqa: F401\n",
            encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-m", "smoke", "--smoke-1"], cwd=str(root),
            capture_output=True, text=True, timeout=_IMPORT_TIMEOUT_S)
        self.assertEqual(EXIT_HARNESS, result.returncode,
                         "a harness that cannot import must not report the "
                         "product as having failed")
        self.assertIn("deliberately broken", result.stderr)


class DeclaredCountAtRuntimeTests(unittest.TestCase):
    """The registry is checked against the declared count BEFORE anything runs.

    A unit test already guards the two against drifting apart, and a test is
    the wrong place for the whole guarantee: it catches the change that is made
    with the suite watching, not the deployment where a module quietly failed
    to import. The count is what the certificate publishes as "N of N", so the
    harness verifies it about ITSELF, at startup, and a mismatch is exit 3 --
    a defect in the harness, never a verdict on the product.
    """

    def test_a_registry_short_of_the_declared_count_is_refused(self) -> None:
        with self.assertRaises(HarnessError) as caught:
            main.require_declared_count(18)
        self.assertIn("18", str(caught.exception))
        self.assertIn(str(DECLARED_SCENARIO_COUNT), str(caught.exception))

    def test_the_real_registry_matches(self) -> None:
        main.require_declared_count(len(DEFAULT_REGISTRY.registered_ids()))

    def test_a_registry_short_of_the_declared_assertions_is_refused(self) -> None:
        """The coverage loss the reconciliation cannot see, by construction.

        Reconciliation asks whether a scenario ANSWERED what it declared, so
        deleting an assertion from the module constant and its yield together
        satisfies it: both sides shrank. Nineteen scenarios still register,
        nineteen still report, the certificate still says "19 of 19", and the
        harness quietly promises less than the spec's sixty assertions.

        Scenario count and assertion count are different questions, and only
        the second sees this one.
        """
        with self.assertRaises(HarnessError) as caught:
            main.require_declared_assertions(59)
        self.assertIn("59", str(caught.exception))
        self.assertIn(str(DECLARED_ASSERTION_COUNT), str(caught.exception))

    def test_the_real_registry_declares_every_assertion(self) -> None:
        main.require_declared_assertions(
            sum(len(DEFAULT_REGISTRY.get(one).assertions)
                for one in DEFAULT_REGISTRY.registered_ids()))


#: What the patched preflight answers: a reachable backend, so the run
#: proceeds to the executor where the lock is actually checked.
_REACHABLE = BackendStatus(reachable=True, cause="")


class LockLifetimeTests(unittest.TestCase):
    """The lock is held while the RUNS execute, not only while the preflight does.

    ``Preflight.run`` acquires it and nothing released it, which read as "held
    for the process". It was not: ``main`` passed ``RunLock(LOCK_PATH)`` as a
    temporary, so the object was collected at the end of that statement, its
    file handle finalized, and both ``flock`` and ``msvcrt.locking`` release on
    close. The eight product runs -- the only part that mutates the shared
    persistent environment -- then ran unlocked, which is the exact race
    ``smoke/lock.py`` says produces a false verdict rather than an error.
    """

    def test_a_second_run_cannot_start_while_the_runs_execute(self) -> None:
        root = support.scratch_dir(self)
        held: list[bool] = []

        def executing(self, definition):
            """Stand in for one product run, and try to take the lock."""
            try:
                RunLock(root / ".lock").acquire()
                held.append(False)
            except PreflightError:
                held.append(True)
            return RunResult(
                run_id=definition.run_id,
                output=ProductOutput(stdout=b"{}", stderr=b"", exit_code=0,
                                     command=["magi-rs"]),
                duration_s=0.0, timed_out=False, planted=())

        def preflight(self, certifying, profile):
            """Stand in for the preflight: take the lock, as step 2 does."""
            self.lock.acquire()
            return BackendStatus(reachable=True, cause="")

        environment = mock.Mock()
        environment.return_value.growth.return_value = Growth(
            db_bytes=0, runs_bytes=0, active_memories=None)

        patches = [
            mock.patch.object(main, "LOCK_PATH", root / ".lock"),
            mock.patch.object(main, "ENV_ROOT", root / "env"),
            mock.patch.object(main, "CONFIG_PATH", root / "smoke.toml"),
            mock.patch.object(main.SmokeConfig, "load"),
            mock.patch.object(main, "Environment", environment),
            mock.patch.object(main, "ReleaseBinary"),
            mock.patch.object(main, "capture_tree"),
            mock.patch.object(main.runs, "configure"),
            mock.patch.object(main, "require_declared_count"),
            mock.patch.object(main, "needed_runs", return_value=["R1"]),
            mock.patch.object(main, "DEFINITIONS", {"R1": mock.Mock()}),
            mock.patch.object(main.RunExecutor, "execute", executing),
            mock.patch.object(main.RunExecutor, "archive"),
            mock.patch.object(main.Preflight, "run", preflight),
            mock.patch.object(main.Runner, "run", return_value=[]),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            main.main(["--smoke-1"])

        self.assertEqual([True], held,
                         "the lock must still be held while a run executes")

    def test_a_second_run_cannot_start_while_the_certificate_is_written(self):
        """The same race, moved later rather than closed.

        Freeing the lock in a ``finally`` around the runs leaves everything
        after it unlocked, and what comes after is not bookkeeping: the growth
        figures the certificate publishes, ``RoundCounter``'s bump and reset --
        which WRITE inside the environment -- the binary's digest, and the
        document itself. A second run may take the lock the instant the
        ``finally`` executes, and ``--reset-env`` would then rmtree the
        directory the counter is about to write into, while the first run is
        still deciding what its certificate says.
        """
        root = support.scratch_dir(self)
        held: list[bool] = []

        def certifying(*args, **kwargs):
            """Stand in for the certificate, and try to take the lock."""
            try:
                RunLock(root / ".lock").acquire()
                held.append(False)
            except PreflightError:
                held.append(True)

        def preflight(self, certifying_run, profile):
            """Stand in for the preflight: take the lock, as step 2 does."""
            self.lock.acquire()
            return _REACHABLE

        environment = mock.Mock()
        environment.return_value.growth.return_value = Growth(
            db_bytes=0, runs_bytes=0, active_memories=None)

        patches = [
            mock.patch.object(main, "LOCK_PATH", root / ".lock"),
            mock.patch.object(main, "ENV_ROOT", root / "env"),
            mock.patch.object(main, "CONFIG_PATH", root / "smoke.toml"),
            mock.patch.object(main.SmokeConfig, "load"),
            mock.patch.object(main, "Environment", environment),
            mock.patch.object(main, "ReleaseBinary"),
            mock.patch.object(main, "capture_tree"),
            mock.patch.object(main.runs, "configure"),
            mock.patch.object(main, "require_declared_count"),
            mock.patch.object(main, "needed_runs", return_value=[]),
            mock.patch.object(main, "DEFINITIONS", {}),
            mock.patch.object(main.Preflight, "run", preflight),
            mock.patch.object(main.Runner, "run", return_value=[]),
            mock.patch.object(main, "certify", certifying),
        ]
        with contextlib.ExitStack() as stack:
            for patch in patches:
                stack.enter_context(patch)
            # The real Report renders here, and a unit suite that prints a
            # run report into its own log makes the log unreadable for the
            # failures it exists to show.
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            main.main(["--smoke-2"])

        self.assertEqual([True], held,
                         "the lock must still be held while the certificate "
                         "is decided and written")


if __name__ == "__main__":
    unittest.main()
