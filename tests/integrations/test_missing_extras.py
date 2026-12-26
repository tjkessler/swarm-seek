"""The adapters must explain how to install a missing library."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec

import pytest

import swarm_seek.integrations as integrations


@pytest.mark.parametrize(
    ("name", "library"), [("ABCSearchCV", "sklearn"), ("ABCSampler", "optuna")]
)
def test_missing_library_names_the_install_command(name: str, library: str) -> None:
    code = (
        f"import sys; sys.modules[{library!r}] = None\n"
        f"from swarm_seek.integrations import {name}"
    )
    env = {**os.environ, "PYTHON_COLORS": "0"}  # FORCE_COLOR may be set
    result = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert f"\nImportError: {name} requires" in result.stderr
    assert f'pip install "swarm-seek[{library}]"' in result.stderr


@pytest.mark.parametrize("blocked", [[], ["optuna"], ["sklearn"]])
def test_adapters_are_listed_if_their_library_is_installed(blocked: list[str]) -> None:
    code = (
        f"import sys; sys.modules.update(dict.fromkeys({blocked!r}))\n"
        "import inspect, pydoc\n"
        "import swarm_seek.integrations as module\n"
        "assert 'Optional ecosystem adapters' in pydoc.render_doc(module)\n"
        "print(*(name for name, _ in inspect.getmembers(module) if 'ABC' in name))"
    )
    libraries = {"ABCSampler": "optuna", "ABCSearchCV": "sklearn"}
    expected = [
        name
        for name, library in libraries.items()
        if library not in blocked and find_spec(library)
    ]
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
    assert result.stdout.split() == expected


def test_unknown_lazy_export() -> None:
    with pytest.raises(AttributeError, match="ABCThing"):
        _ = integrations.ABCThing
