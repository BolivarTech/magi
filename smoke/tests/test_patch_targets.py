# Author: Julian Bolivar
# Version: 0.28.0
# Date: 2026-12-12

"""Every patch a test puts on smoke.runs lands on the module that looks the name up when it calls."""

import ast
import pathlib
import tempfile
import unittest

TESTS = pathlib.Path(__file__).resolve().parent
PACKAGE = TESTS.parent / "runs"
#: The facade's stem: a patch on ``runs`` itself lands here.
FACADE = "__init__"


def _submodules() -> set[str]:
    """The stems of the package's submodules, the facade excluded.

    Returns:
        set[str]: ``{"core", "workspace", ...}``; empty before the split.
    """
    return {p.stem for p in PACKAGE.glob("*.py") if p.stem != FACADE}


def _is_facade(node: ast.expr) -> bool:
    """Whether *node* names the facade: ``runs``, or ``<module>.runs`` (a scenario's own binding).

    Args:
        node: The expression a patch is put on.

    Returns:
        bool: True for ``runs`` and for ``x.runs``.
    """
    return (isinstance(node, ast.Name) and node.id == "runs") or (
        isinstance(node, ast.Attribute) and node.attr == "runs" and isinstance(node.value, ast.Name))


def _runs_owner(node: ast.expr, subs: set[str]) -> str | None:
    """The package module a ``mock.patch.object`` owner names, or ``None`` outside the package.

    MAGI FIX (S6 A loop4): ``<module>.runs`` and ``<module>.runs.<sub>`` are the facade and its
    submodules under a scenario module's binding; they were not read as targets.

    Args:
        node: The patch's first argument.
        subs: The submodule stems (:func:`_submodules`).

    Returns:
        str | None: ``FACADE``, a submodule stem, or ``None``.
    """
    if _is_facade(node):
        return FACADE
    if isinstance(node, ast.Attribute) and node.attr in subs and _is_facade(node.value):
        return node.attr
    return None


def _patch_targets(source: str) -> set[tuple[str, str]]:
    """Where each patch a test module puts on ``smoke.runs`` lands, as ``(module stem, name)``.

    Args:
        source: The test module's text.

    Returns:
        set[tuple[str, str]]: ``(FACADE, "X")`` for ``mock.patch.object(runs, "X")`` (or a
        scenario module's ``<module>.runs``, :func:`_runs_owner`) and for
        ``mock.patch("smoke.runs.X...")`` when ``X`` is not a submodule; ``(sub, "X")`` for
        ``mock.patch.object(runs.<sub>, "X")`` and ``mock.patch("smoke.runs.<sub>.X...")``. So
        ``smoke.runs.os.replace`` yields ``(FACADE, "os")`` and ``smoke.runs.capture.os.replace``
        yields ``("capture", "os")``. ``mock.patch.object(runs.os, "replace")`` patches the stdlib
        module itself and is not a target here: if the facade stops exposing ``os`` it fails loudly.
    """
    subs = _submodules()
    targets = set()
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        args = node.args
        if node.func.attr == "object" and len(args) >= 2 and isinstance(args[1], ast.Constant):
            module = _runs_owner(args[0], subs)
            if module is not None:
                targets.add((module, args[1].value))
        if node.func.attr == "patch" and args and isinstance(args[0], ast.Constant) \
                and isinstance(args[0].value, str) and args[0].value.startswith("smoke.runs."):
            parts = args[0].value[len("smoke.runs."):].split(".")
            if parts[0] in subs and len(parts) > 1:
                targets.add((parts[0], parts[1]))
            else:
                targets.add((FACADE, parts[0]))
    return targets


def _looked_up_in(name: str, package: pathlib.Path = PACKAGE) -> list[str]:
    """The package modules where *name* is looked up when the harness runs.

    A submodule looks a name up when its code loads it as a bare global. The facade also
    counts when it re-exports *name* (``from smoke.runs.<sub> import name``): scenarios reach
    the product as ``runs.name``, so a patch on the facade's binding is live for them.

    Args:
        name: An attribute a test patches.
        package: The package directory (the real one by default; a synthetic one in tests).

    Returns:
        list[str]: The module stems with an ``ast.Name`` load of *name*, plus ``FACADE`` when
        the facade re-exports it.
    """
    found = []
    for path in sorted(package.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        loads = any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                    for n in ast.walk(tree))
        # [CP2-2-C9] a facade re-export is a lookup by every consumer of `runs`.
        re_exports = path.stem == FACADE and any(
            isinstance(n, ast.ImportFrom) and (alias.asname or alias.name) == name
            for n in ast.walk(tree) for alias in getattr(n, "names", ()))
        if loads or re_exports:
            found.append(path.stem)
    return found


class PatchTargetTests(unittest.TestCase):
    """A patch on a module that never looks the name up patches nothing."""

    def test_every_patched_name_is_looked_up_in_the_facade_or_patched_where_it_is_looked_up(self) -> None:
        for path in sorted(TESTS.glob("test_*.py")):
            for module, name in sorted(_patch_targets(path.read_text(encoding="utf-8"))):
                with self.subTest(test=path.name, module=module, name=name):
                    users = _looked_up_in(name)
                    self.assertTrue(users, "%s patches runs.%s, which no runs module looks up" % (path.name, name))
                    self.assertIn(module, users, "%s patches %s.%s, but only %s look it up: patch it there"
                                  % (path.name, module, name, users))

    def test_a_dead_patch_is_reported(self) -> None:
        self.assertEqual({(FACADE, "gone")}, _patch_targets('mock.patch.object(runs, "gone", 1)\n'))
        self.assertEqual([], _looked_up_in("a_name_no_runs_module_uses_42"))

    def test_a_patch_through_a_scenario_modules_runs_is_a_target(self) -> None:
        # MAGI FIX (S6 A loop4): `<module>.runs` is the facade under another name, and
        # `<module>.runs.<sub>` a submodule; a dead patch written that way went unchecked.
        self.assertEqual({(FACADE, "gone")}, _patch_targets('mock.patch.object(docs.runs, "gone", 1)\n'))
        self.assertEqual({("core", "gone")}, _patch_targets('mock.patch.object(docs.runs.core, "gone", 1)\n'))

    def test_a_patch_on_a_facade_re_export_is_live(self) -> None:
        # [CP2-2-C9] `from smoke.runs.core import invoke` binds `invoke` in the facade without an
        # ast.Name load there; scenarios still look it up as `runs.invoke`.
        with tempfile.TemporaryDirectory() as tmp:
            package = pathlib.Path(tmp)
            (package / "__init__.py").write_text("from smoke.runs.core import invoke\n", encoding="utf-8")
            (package / "core.py").write_text("def invoke():\n    pass\n\ndef run():\n    invoke()\n",
                                              encoding="utf-8")
            self.assertEqual([FACADE, "core"], _looked_up_in("invoke", package))
            self.assertEqual([], _looked_up_in("run_unused_42", package))
