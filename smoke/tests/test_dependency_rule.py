# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12
"""The dependency rule of section 2.1, checked instead of trusted."""

import ast
import pathlib
import sys
import unittest

from smoke import runs

FORBIDDEN_IMPORT = "smoke.binary"

#: The scenario modules the dependency rules read.
SCENARIO_DIR = pathlib.Path(__file__).resolve().parent.parent / "scenarios"

#: A scenario reaches the product only through the facade; a submodule of it is a side door.
FORBIDDEN_SUBMODULE = "smoke.runs."


def _submodule_imports(tree) -> list[str]:
    """Every import of a ``smoke.runs`` submodule in *tree*, as written.

    Args:
        tree: A parsed module.

    Returns:
        list[str]: ``smoke.runs.x`` for ``import smoke.runs.x`` / ``from smoke.runs.x import y``,
        and ``smoke.runs.x`` for ``from smoke.runs import x`` when ``x`` is a submodule file.
    """
    package = pathlib.Path(runs.__file__).parent
    submodules = {p.stem for p in package.glob("*.py") if p.stem != "__init__"}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names if a.name.startswith(FORBIDDEN_SUBMODULE)]
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.startswith(FORBIDDEN_SUBMODULE):
                found.append(node.module)
            elif node.module == "smoke.runs":
                found += ["smoke.runs." + a.name for a in node.names if a.name in submodules]
    return found


class DependencyRuleTests(unittest.TestCase):
    """No scenario reaches the binary directly; it goes through runs."""

    def test_no_scenario_imports_binary(self) -> None:
        """Parsed, not grepped.

        A substring search flags a comment that merely NAMES the module -- and
        the honest comment explaining why a scenario must not import it is
        exactly such a comment, so the naive check punishes the documentation
        it should encourage. ``ast`` sees imports and nothing else.
        """
        package = pathlib.Path(__file__).resolve().parent.parent / "scenarios"
        offenders = []
        for path in package.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                if any(name == FORBIDDEN_IMPORT or
                       name.startswith(FORBIDDEN_IMPORT + ".") for name in names):
                    offenders.append(path.name)
        self.assertEqual(
            [],
            offenders,
            "scenarios must reach the product through runs.py, so the "
            f"invocation count stays auditable; offenders: {offenders}",
        )

    def test_no_third_party_imports_anywhere(self) -> None:
        package = pathlib.Path(__file__).resolve().parent.parent
        offenders: list[str] = []
        for path in package.rglob("*.py"):
            # Parsed, not split on whitespace. ``import os, sys`` names two
            # modules and the string version reads only the first, so a
            # third-party module in second position walks straight past the
            # guard -- a dependency-rule test that admits dependencies.
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    modules = [node.module or ""]
                else:
                    continue
                for dotted in modules:
                    root = dotted.split(".")[0]
                    if root in sys.stdlib_module_names or root == "smoke":
                        continue
                    offenders.append(f"{path.name}: {dotted}")
        self.assertEqual([], offenders, f"REQ-S02 allows stdlib only: {offenders}")


class SubmoduleRuleTests(unittest.TestCase):
    """No scenario imports a submodule of smoke.runs (REQ-D03, D-S2)."""

    def test_no_scenario_imports_a_runs_submodule(self) -> None:
        for path in sorted(SCENARIO_DIR.glob("*.py")):
            with self.subTest(scenario=path.name):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                self.assertEqual([], _submodule_imports(tree))

    def test_a_side_door_import_is_caught(self) -> None:
        for source in ("import smoke.runs.core\n", "from smoke.runs.core import invoke\n",
                       "from smoke.runs import core\n"):
            with self.subTest(source=source):
                self.assertTrue(_submodule_imports(ast.parse(source)))


if __name__ == "__main__":
    unittest.main()
