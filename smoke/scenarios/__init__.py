# Author: Julian Bolivar
# Version: 0.25.0
# Date: 2026-11-18
"""Imports every scenario module so the decorator registers them.

The imports are EXPLICIT and ORDERED. Never ``pkgutil``, never ``glob``:
automatic discovery registers in whatever order the filesystem returns, which
varies between platforms, so two runs of the same commit would emit
certificates differing only in line order, and a diff that moves by itself
destroys the value of ``git log -p`` over a fixed path.

Modules are added here as their phase lands. A module present on disk and
missing from this list never registers, and the reconciliation cannot see it,
so ``ScenarioModuleImportTests`` compares the two.
"""

from smoke.scenarios import workspace  # noqa: F401
from smoke.scenarios import vault  # noqa: F401
from smoke.scenarios import config_fatal  # noqa: F401
from smoke.scenarios import hygiene  # noqa: F401
from smoke.scenarios import flags  # noqa: F401
from smoke.scenarios import docs  # noqa: F401
from smoke.scenarios import contract  # noqa: F401
from smoke.scenarios import tools  # noqa: F401
from smoke.scenarios import memory  # noqa: F401
from smoke.scenarios import trio  # noqa: F401
from smoke.scenarios import agent_path  # noqa: F401
from smoke.scenarios import redaction  # noqa: F401
from smoke.scenarios import migration  # noqa: F401
from smoke.scenarios import logging  # noqa: F401
from smoke.scenarios import screen_policy  # noqa: F401
from smoke.scenarios import decide  # noqa: F401
from smoke.scenarios import keys  # noqa: F401
from smoke.scenarios import system_field  # noqa: F401
from smoke.scenarios import code_review  # noqa: F401
from smoke.scenarios import review_context  # noqa: F401
from smoke.scenarios import review_masking  # noqa: F401
from smoke.scenarios import review_gate_drop  # noqa: F401
from smoke.scenarios import review_rules  # noqa: F401
from smoke.scenarios import review_rules_tool  # noqa: F401
