"""Rerun every matching literature oracle and write the table shown in the docs.

The paper averages 30 runs per table cell, which takes a few minutes here. The table in
the documentation averages 1,000 runs, so that the choice of seeds matters little for
most cells. That takes about half an hour on 9 processes::

    python scripts/reproduce_published_results.py --runs 1000 --jobs 9 \
        --output docs/source/published_results.csv

With ``--impostor VARIANT`` every cell is run with that variant and its default
parameters instead. The cells that still agree with the paper cannot tell the two
apart.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from swarm_seek.benchmarks import ORACLES, LiteratureOracle
from swarm_seek.types import FloatArray
from swarm_seek.variants import VARIANT_NAMES


def _run(task: tuple[str, int, str | None]) -> FloatArray:
    oracle_id, n_runs, impostor = task
    oracle = ORACLES[oracle_id]
    if impostor is not None:
        oracle = dataclasses.replace(oracle, variant=impostor, variant_params={})
    return oracle.run(n_runs)


def _digits(value: float, n: int) -> str:
    """Format with ``n`` significant digits, keeping trailing zeros."""
    return f"{value:#.{n}g}".rstrip(".")


def _row(oracle: LiteratureOracle, variant: str, bests: FloatArray) -> list[str]:
    mean = float(np.mean(bests))
    std = float(np.std(bests, ddof=1)) if bests.size > 1 else 0.0
    assert oracle.published_std is not None  # only floor oracles lack it
    table, function, setting = oracle.locator.split(", ")
    return [
        table.removeprefix("Table "),
        function,
        setting.removeprefix("row "),
        variant,
        f"{_digits(oracle.published_mean, 3)} ± {_digits(oracle.published_std, 3)}",
        f"{_digits(mean, 3)} ± {_digits(std, 2)}",
        f"{mean / oracle.published_mean:.3f}",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=30, help="runs per table cell")
    parser.add_argument("--jobs", type=int, default=4, help="parallel processes")
    parser.add_argument(
        "--impostor",
        choices=[name for name in VARIANT_NAMES if name != "cabc"],
        help="run every cell with this variant instead",
    )
    parser.add_argument("--output", type=Path, help="CSV file (default: stdout)")
    args = parser.parse_args()
    if min(args.runs, args.jobs) < 1:
        parser.error("--runs and --jobs must be at least 1")
    if args.output:
        # Fail before the long computation, not after it.
        try:
            args.output.open("a").close()
        except OSError as exc:
            parser.error(f"cannot write {args.output}: {exc.strerror}")

    oracles = [oracle for oracle in ORACLES.values() if not oracle.is_floor]
    tasks = [(oracle.id, args.runs, args.impostor) for oracle in oracles]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(zip(oracles, pool.map(_run, tasks), strict=True))

    with (
        args.output.open("w", newline="", encoding="utf-8")
        if args.output
        else nullcontext(sys.stdout) as stream
    ):
        writer = csv.writer(stream, lineterminator="\n")
        columns = ["Table", "Function", "Row", "Variant", "Published (30 runs)"]
        writer.writerow([*columns, f"Swarm Seek ({args.runs:,} runs)", "Ratio"])
        writer.writerows(
            _row(oracle, args.impostor or oracle.variant, bests)
            for oracle, bests in results
        )

    for variant in dict.fromkeys(oracle.variant for oracle in oracles):
        cells = [pair for pair in results if pair[0].variant == variant]
        n_agree = sum(oracle.agrees(bests) for oracle, bests in cells)
        print(f"{variant}: {n_agree} of {len(cells)} cells agree", file=sys.stderr)
    with np.errstate(divide="ignore"):  # a wrong variant can reach exactly 0
        logs = [np.log(np.mean(bests) / o.published_mean) for o, bests in results]
    print(f"geometric mean ratio: {np.exp(np.mean(logs)):.2f}", file=sys.stderr)


if __name__ == "__main__":
    main()
