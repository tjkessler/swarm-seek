"""Package metadata, public exports, import behavior, and layering."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

import swarm_seek

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "swarm_seek"

# Lower layers first; a module may import its own layer and those before it.
LAYERS = [
    {"errors", "types", "_validation", "space"},
    {"backends"},
    {"variants"},
    {"colony"},
    {"abc"},
    {"integrations", "benchmarks"},
]


def test_root_exports() -> None:
    assert swarm_seek.__all__ == [
        "ABC",
        "ContinuousSpace",
        "PermutationSpace",
        "Solution",
        "__version__",
    ]
    assert all(hasattr(swarm_seek, name) for name in swarm_seek.__all__)


def test_released_versions_agree() -> None:
    """CITATION.cff must describe the newest dated changelog section."""
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    version, date = re.findall(r"^## \[(\d[^\]]*)\] - (\S+)$", changelog, re.M)[0]
    assert f"\nversion: {version}\n" in citation
    assert f'\ndate-released: "{date}"\n' in citation


def test_package_version_is_released_or_in_development() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    released = re.findall(r"^## \[(\d[^\]]*)\]", changelog, re.M)
    version = swarm_seek.__version__
    assert version == released[0] or re.fullmatch(r"\d+\.\d+\.\d+\.dev\d+", version)


def test_ci_covers_the_lower_bounds() -> None:
    """The job with the oldest dependencies must install the declared bounds."""
    workflow = ROOT / ".github" / "workflows" / "ci.yml"
    if not workflow.exists():
        pytest.skip("not part of the source distribution")
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    runtime = pyproject[: pyproject.index("\ndev = [")]
    bounds = dict(re.findall(r'^    "([\w-]+)>=([\d.]+)",', runtime, re.M))
    pins = dict(re.findall(r"([\w-]+)==([\d.]+)", workflow.read_text(encoding="utf-8")))
    assert set(bounds) == {"numpy", "numba", "jax", "scikit-learn", "optuna"}
    assert pins == {**bounds, "jaxlib": bounds["jax"]}


def test_package_is_typed() -> None:
    assert files("swarm_seek").joinpath("py.typed").is_file()


def test_import_does_not_load_optional_extras() -> None:
    code = (
        "import sys, swarm_seek, swarm_seek.integrations, swarm_seek.backends; "
        "print([n for n in ('sklearn', 'optuna', 'numba', 'jax') if n in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert result.stdout.strip() == "[]"


def _imported_components(path: Path) -> set[str]:
    """Return the ``swarm_seek`` components that a module imports at runtime."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    typing_only = {
        id(node)
        for block in ast.walk(tree)
        if isinstance(block, ast.If) and ast.unparse(block.test) == "TYPE_CHECKING"
        for node in ast.walk(block)
    }
    modules: set[str] = set()
    for node in ast.walk(tree):
        if id(node) in typing_only:
            continue
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path} uses a relative import"
            modules.update(f"{node.module}.{alias.name}" for alias in node.names)
    parts = [m.split(".") for m in modules if m.split(".")[0] == "swarm_seek"]
    return {p[1] for p in parts if len(p) > 1}


@pytest.mark.parametrize("level", range(len(LAYERS)))
def test_modules_import_only_lower_layers(level: int) -> None:
    allowed = set().union(*LAYERS[: level + 1])
    for component in LAYERS[level]:
        path = SRC / component
        modules = path.rglob("*.py") if path.is_dir() else [path.with_suffix(".py")]
        for module in modules:
            assert _imported_components(module) <= allowed, module


def test_every_component_has_a_layer() -> None:
    components = {p.stem for p in SRC.iterdir() if p.suffix == ".py" or p.is_dir()}
    assert components - {"__init__", "__pycache__"} == set().union(*LAYERS)


def test_variants_do_not_import_backends_at_runtime() -> None:
    for module in (SRC / "variants").rglob("*.py"):
        assert "backends" not in _imported_components(module), module
