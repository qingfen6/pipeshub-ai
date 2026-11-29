"""The WeftMem core must stay harness-neutral.

Other harnesses (pi, MCP clients) use the engine through a service or as a
library, so the core may import only the standard library, pydantic and
itself. A PipesHub import here would make every non-PipesHub integration
drag in the whole backend.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

import app.modules.weftmem as weftmem

PACKAGE = "app.modules.weftmem"
ALLOWED_THIRD_PARTY = frozenset({"pydantic"})
CORE_DIR = Path(weftmem.__file__).parent
# Harness adapters live in subpackages and may import their harness.
ADAPTER_DIRS = frozenset({"adapters"})
# Vendored third-party code has its own, stricter rule below (no host imports at
# all); it is not held to the core's pydantic-only bar because upstream needs
# httpx/aiohttp/croniter to do its job.
VENDOR_DIR = CORE_DIR / "vendor"


def _core_files() -> list[Path]:
    return [
        path
        for path in sorted(CORE_DIR.rglob("*.py"))
        if not set(path.relative_to(CORE_DIR).parts[:-1]) & ADAPTER_DIRS
        and not path.is_relative_to(VENDOR_DIR)
    ]


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.append(node.module)
    return names


def _allowed(module: str) -> bool:
    top = module.split(".")[0]
    return (
        module == PACKAGE
        or module.startswith(PACKAGE + ".")
        or top in sys.stdlib_module_names
        or top in ALLOWED_THIRD_PARTY
    )


def test_core_files_are_found() -> None:
    assert len(_core_files()) >= 5


VENDOR_DIR = CORE_DIR / "vendor"


VENDOR_DIR = CORE_DIR / "vendor"


def test_vendor_imports_only_stdlib_and_itself() -> None:
    """Vendored code is reviewed and updated as-is, so it may never reach into
    the host: that would make the next upstream re-copy a merge instead of a
    file swap. Third-party libraries are fine (upstream uses httpx, aiohttp,
    croniter); an ``app.*`` import is not, except one named bridge — the module
    that supplies the few helpers upstream keeps in its provider factory, which
    we deliberately do not vendor."""
    vendor_package = f"{PACKAGE}.vendor"
    bridges = frozenset({f"{PACKAGE}.adapters.hindsight_llm"})
    offenders: list[str] = []
    for path in sorted(VENDOR_DIR.rglob("*.py")):
        for module in _imports(path):
            top = module.split(".")[0]
            if module == vendor_package or module.startswith(vendor_package + "."):
                continue
            if module in bridges:
                continue
            if top != "app":
                continue  # stdlib or third-party: not the host
            offenders.append(f"{path.name} -> {module}")
    assert offenders == []


@pytest.mark.parametrize("path", _core_files(), ids=lambda p: p.name)
def test_core_imports_nothing_from_the_host(path: Path) -> None:
    bad = [m for m in _imports(path) if not _allowed(m)]
    assert bad == [], f"{path.name} imports {bad}"
