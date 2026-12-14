# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Guards that the Linux CI job is blocking and gates the release (REQ-L03)."""
import re
import unittest
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
LINUX_JOB_IN_CI = "linux"
LINUX_JOB_IN_RELEASE = "ci-linux"
RELEASE_JOBS_GATED_BY_LINUX = ("build", "build-macos", "publish")


def _read(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8").replace("\r", "")


def _job_block(text: str, job: str) -> str:
    """Return the text of one top-level job (from its key to the next job key)."""
    match = re.search(rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:\n|\Z)", text, re.S | re.M)
    if match is None:
        raise AssertionError(f"job {job!r} not found")
    return match.group(1)


class LinuxCiTests(unittest.TestCase):
    def test_ci_has_a_linux_job_that_runs_clippy_nextest_and_the_harness_tests(self) -> None:
        block = _job_block(_read("ci.yml"), LINUX_JOB_IN_CI)
        self.assertIn("runs-on: ubuntu-latest", block)
        self.assertIn("cargo clippy --all-targets --locked -- -D warnings", block)
        self.assertIn("cargo nextest run --locked", block)
        self.assertIn("python -m unittest discover -s smoke/tests -t .", block)
        self.assertIn("actions/setup-python", block)
        self.assertNotIn("continue-on-error", block, "the Linux job must be blocking")

    def test_release_runs_the_same_linux_checks_and_does_not_tolerate_failure(self) -> None:
        block = _job_block(_read("release.yml"), LINUX_JOB_IN_RELEASE)
        self.assertIn("runs-on: ubuntu-latest", block)
        # [CP2-1-C4] «the same commands» as the ci.yml job: clippy, nextest and the harness tests.
        self.assertIn("cargo clippy --all-targets --locked -- -D warnings", block)
        self.assertIn("cargo nextest run --locked", block)
        self.assertIn("python -m unittest discover -s smoke/tests -t .", block)
        self.assertIn("actions/setup-python", block)  # [RD2-2] python on PATH, as in ci.yml
        self.assertNotIn("continue-on-error", block)

    def test_every_release_stage_after_ci_waits_for_the_linux_job(self) -> None:
        text = _read("release.yml")
        for job in RELEASE_JOBS_GATED_BY_LINUX:
            needs = re.search(r"^    needs: \[(.*?)\]", _job_block(text, job), re.M)
            self.assertIsNotNone(needs, f"{job} has no needs list")
            self.assertIn(LINUX_JOB_IN_RELEASE, needs.group(1), f"{job} does not wait for Linux")

    def test_the_linux_jobs_share_the_release_gate_and_the_windows_toolchain_pin(self) -> None:
        # [CP2-2-C2] A broken `if:` on ci-linux skips it and, by skip propagation, build and publish.
        release = _read("release.yml")
        ci_block = _job_block(release, "ci")
        linux_block = _job_block(release, LINUX_JOB_IN_RELEASE)
        self.assertRegex(linux_block, r"(?m)^    needs: gate$")
        ci_if = re.search(r"(?m)^    if: .*$", ci_block)
        self.assertIsNotNone(ci_if, "the ci job has no if: line")
        self.assertIn(ci_if.group(0), linux_block, "ci-linux must run exactly when ci runs")
        # MAGI FIX (S6 A loop2): a missing pin is an assertion failure, not an AttributeError.
        pin_match = re.search(r"dtolnay/rust-toolchain@[0-9.]+", ci_block)
        self.assertIsNotNone(pin_match, "the ci job pins no toolchain")
        pin = pin_match.group(0)
        self.assertIn(pin, linux_block)
        self.assertIn(pin, _job_block(_read("ci.yml"), LINUX_JOB_IN_CI))


if __name__ == "__main__":
    unittest.main()
