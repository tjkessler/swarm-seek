"""Run the snippets in the README, docs, and docstrings, and check quoted results."""

from __future__ import annotations

import csv
import doctest
import importlib
import math
import re
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs" / "source").glob("*.rst"))]


def _snippets(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".md":
        return re.findall(r"```python\n(.*?)```", text, re.S)
    blocks = re.findall(
        r"^\.\. code-block:: python\n\n((?:(?:   .*)?\n)+)", text + "\n", re.M
    )
    return [textwrap.dedent(block) for block in blocks]


CASES = [
    pytest.param(snippet, id=f"{path.name}-{i}")
    for path in PAGES
    for i, snippet in enumerate(_snippets(path))
]


def test_snippets_are_found() -> None:
    assert len(CASES) >= 5


@pytest.mark.parametrize("snippet", CASES)
def test_snippet_runs(snippet: str) -> None:
    for extra in ("sklearn", "optuna"):
        if extra in snippet:
            pytest.importorskip(extra)
    exec(compile(snippet, "<snippet>", "exec"), {"__name__": "__snippet__"})


def test_figures_of_the_readme_exist() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    # GitHub resolves these paths. The release workflow makes them absolute for PyPI.
    paths = re.findall(r'(?:src|srcset)="(docs/source/_static/figures/[^"]+)"', readme)
    assert len(paths) >= 7
    assert readme.count("<img ") == len(re.findall(r'<img src="docs/', readme))
    for path in paths:
        assert (ROOT / path).is_file(), path


def test_quoted_validation_numbers_match_the_results_table() -> None:
    table = ROOT / "docs" / "source" / "published_results.csv"
    with table.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    ratios = [float(row["Ratio"]) for row in rows]
    within_2 = sum(0.5 <= ratio <= 2.0 for ratio in ratios)
    mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
    assert all(1 / 3 <= ratio <= 3 for ratio in ratios)
    column = next(name for name in rows[0] if name.startswith("Swarm Seek"))
    n_runs = column.removeprefix("Swarm Seek (").removesuffix(" runs)")

    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    page = (ROOT / "docs" / "source" / "validation.rst").read_text(encoding="utf-8")
    for variant in ("original", "mabc"):
        count = sum(row["Variant"] == variant for row in rows)
        assert re.search(rf'"{variant}"`[^\n]*?{count} published means', readme)
        assert f"- {count} of {count}\n" in page
    assert f"Averaged over {n_runs} runs each, all {len(rows)} published" in readme
    assert f"{within_2} of them within a factor of 2" in readme
    assert f"the geometric mean ratio is {mean:.2f}" in readme
    page = " ".join(page.split())
    assert f"The Swarm Seek column averages {n_runs}," in page
    assert f"All {len(rows)} ratios lie between 1/3 and 3" in page
    assert f"{within_2} lie between 1/2 and 2" in page
    assert f"geometric mean is {mean:.2f}" in page


@pytest.mark.parametrize(
    ("library", "name"), [("sklearn", "sklearn"), ("optuna", "optuna_sampler")]
)
def test_docstring_examples_of_the_adapters(library: str, name: str) -> None:
    pytest.importorskip(library)
    module = importlib.import_module(f"swarm_seek.integrations.{name}")
    results = doctest.testmod(module)
    assert results.attempted > 0
    assert results.failed == 0
