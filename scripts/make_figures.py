"""Make the figures and animations of the README and the documentation.

Every figure shows real runs of the library with fixed seeds. Requires Matplotlib and
Pillow, which are not dependencies of the package::

    pip install matplotlib pillow
    python scripts/make_figures.py            # all figures
    python scripts/make_figures.py colony     # one of them
"""

from __future__ import annotations

import argparse
import csv
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from swarm_seek import ABC, ContinuousSpace, PermutationSpace
from swarm_seek.benchmarks import ackley, griewank, rastrigin, rosenbrock
from swarm_seek.benchmarks.tsp import tour_length
from swarm_seek.types import FloatArray

SOURCE = Path(__file__).resolve().parents[1] / "docs" / "source"
FIGURES = SOURCE / "_static" / "figures"

HALF = 5.12  # the usual bounds of the Rastrigin function are -5.12 and 5.12
PHASES = {
    "init": "Random start",
    "employed": "Employed bees: one try per food source",
    "onlooker": "Onlooker bees: more tries near the better ones",
    "scout": "Scout bee: replaces an exhausted source",
}
N_EXPLAINED = 5  # the first batches of the animation have a caption each

mpl.use("Agg")

# Checked for color-blind readers on both backgrounds, those of GitHub.
THEMES: dict[str, dict[str, Any]] = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e4e4e4",
        "series": ["#257de0", "#f47230", "#00b894"],
        "landscape": ["#f4f9ff", "#cce3fd", "#9dc8f7", "#6aabf1"],
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2a2f36",
        "series": ["#338ced", "#e76624", "#00a888"],
        "landscape": ["#0f1b2b", "#10294a", "#0f3a72", "#1757ac"],
    },
}


def _style(theme: dict[str, Any]) -> dict[str, Any]:
    return {
        "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"],
        "savefig.facecolor": theme["surface"],
        "text.color": theme["text"],
        "axes.labelcolor": theme["muted"],
        "xtick.color": theme["muted"],
        "ytick.color": theme["muted"],
        "axes.edgecolor": theme["grid"],
        "axes.titlecolor": theme["text"],
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": theme["grid"],
        "grid.linewidth": 0.8,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "ytick.minor.size": 0,
        "lines.linewidth": 2,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
    }


def _save_animation(
    path: Path, frames: list[Image.Image], durations: list[int], surface: str
) -> None:
    """Write a looping GIF with one palette for all frames, so that nothing flickers."""
    palette = frames[-1].quantize(colors=255, dither=Image.Dither.NONE)
    background = [int(surface[i : i + 2], 16) for i in (1, 3, 5)]
    colors = [*palette.getpalette()[: 3 * 255], *background]
    palette.putpalette(colors)
    images = []
    for frame in frames:
        indices = np.array(frame.quantize(palette=palette, dither=Image.Dither.NONE))
        # The background has to be exact, or it would stand out from the page.
        indices[np.all(np.asarray(frame) == background, axis=-1)] = 255
        image = Image.fromarray(indices, mode="P")
        image.putpalette(colors)
        images.append(image)
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=durations,
        loop=0,
        optimize=True,
        disposal=1,
    )


def _snapshot(figure: Any) -> Image.Image:
    figure.canvas.draw()
    return Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB")


Step = tuple[str, FloatArray, FloatArray, int, float]


def _colony_steps() -> list[Step]:
    """Return phase, food sources, candidates, evaluations, and best value per batch.

    The seed gives a typical run: of 200 seeds, about 4 of 10 end with a worse value.
    """
    optimizer = ABC(
        ContinuousSpace([(-HALF, HALF)] * 2),
        variant="gabc",
        pop_size=14,
        max_evals=700,
        seed=49,
    )
    steps: list[Step] = []
    while not optimizer.converged:
        phase = optimizer.colony.phase
        candidates = optimizer.ask()
        optimizer.tell(rastrigin(candidates))
        steps.append(
            (
                phase,
                optimizer.colony._population.copy(),
                candidates.copy(),
                optimizer.n_evals,
                optimizer.best.fitness,
            )
        )
    return steps


def _landscape(axes: Any, theme: dict[str, Any]) -> None:
    axis = np.linspace(-HALF, HALF, 400)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    values = np.asarray(rastrigin(grid.reshape(-1, 2))).reshape(400, 400)
    colors = LinearSegmentedColormap.from_list("landscape", theme["landscape"])
    axes.contourf(axis, axis, values, levels=8, cmap=colors)
    axes.set(xticks=[], yticks=[], aspect="equal")
    axes.set(xlim=(-HALF, HALF), ylim=(-HALF, HALF))
    axes.grid(visible=False)
    axes.spines[:].set_visible(False)


def colony(name: str, theme: dict[str, Any]) -> None:
    """Animate a colony on the two-dimensional Rastrigin function."""
    steps = _colony_steps()
    accent = theme["series"][1]
    ring = {"edgecolors": theme["surface"], "linewidths": 1.5, "clip_on": False}
    with mpl.rc_context(_style(theme)):
        figure, (left, right) = plt.subplots(
            1, 2, figsize=(7.2, 3.62), dpi=200, width_ratios=[1, 1.05]
        )
        figure.subplots_adjust(0.015, 0.15, 0.965, 0.91, wspace=0.24)
        _landscape(left, theme)
        left.set_title("Many local minima, + is the lowest")
        caption = left.text(
            0, -0.045, "", transform=left.transAxes, color=theme["muted"], va="top"
        )
        left.scatter([0], [0], s=110, marker="+", color=theme["text"], linewidths=1.5)
        tried = left.scatter(
            [], [], s=14, color=theme["text"], alpha=0.55, linewidths=0
        )
        sources = left.scatter([], [], s=85, color=accent, zorder=3, **ring)
        right.set(yscale="log", xlim=(0, steps[-1][3]), ylim=(steps[-1][4] / 4, 60))
        right.set_xlabel("Evaluations")
        right.set_title("Best value so far (log scale)")
        (line,) = right.plot([], [], color=accent)
        end = right.scatter([], [], s=70, color=accent, zorder=3, **ring)
        frames, durations = [], []
        for i, (phase, population, candidates, n_evals, best) in enumerate(steps):
            explained = i < N_EXPLAINED or phase == "scout"
            caption.set_text(PHASES[phase] if explained else "The cycle repeats")
            if i == len(steps) - 1:
                n_found = np.all(np.abs(population) < 0.5, axis=1).sum()
                caption.set_text(
                    f"{n_found} of {len(population)} overlap in the lowest valley"
                )
                candidates = candidates[:0]
            tried.set_offsets(candidates)
            sources.set_offsets(population)
            line.set_data(
                [s[3] for s in steps[: i + 1]], [s[4] for s in steps[: i + 1]]
            )
            end.set_offsets([(n_evals, best)])
            frames.append(_snapshot(figure))
            durations.append(1200 if explained else 220)
        durations[-1] = 3500
        plt.close(figure)
    _save_animation(FIGURES / f"colony-{name}.gif", frames, durations, theme["surface"])


def card(name: str, theme: dict[str, Any]) -> None:
    """Draw the preview image that appears when someone shares a link."""
    if name != "light":
        return
    _, population, _, _, _ = _colony_steps()[12]
    with mpl.rc_context(_style(theme)):
        figure = plt.figure(figsize=(12.8, 6.4), dpi=100)
        axes = figure.add_axes((0.5, 0, 0.5, 1))
        _landscape(axes, theme)
        axes.scatter(
            *population.T,
            s=420,
            color=theme["series"][1],
            edgecolors=theme["surface"],
            linewidths=3,
        )
        figure.text(0.055, 0.6, "Swarm Seek", fontsize=54, weight="bold")
        figure.text(
            0.055,
            0.4,
            "Artificial Bee Colony\noptimization for Python",
            fontsize=29,
            linespacing=1.35,
        )
        figure.text(
            0.055,
            0.13,
            "Ask/tell · scikit-learn · Optuna",
            fontsize=21,
            color=theme["muted"],
        )
        figure.savefig(FIGURES / "card.png")
        plt.close(figure)


def tour(name: str, theme: dict[str, Any]) -> None:
    """Animate a round trip through 20 random cities getting shorter.

    The run ends with the shortest possible tour (4.3713, found by dynamic programming),
    as do 11 of 20 runs with the seeds 0 to 19.
    """
    cities = np.random.default_rng(7).uniform(size=(20, 2))
    optimizer = ABC(
        PermutationSpace(len(cities)), variant="cabc", max_evals=40_000, seed=0
    )
    states: list[tuple[int, float, FloatArray]] = []
    n_evals = 0
    while not optimizer.converged:
        tours = optimizer.ask()
        optimizer.tell(tour_length(tours, cities))
        n_evals += len(tours)
        best = optimizer.best
        if not states or best.fitness < states[-1][1] - 1e-9:
            states.append((n_evals, best.fitness, best.x.astype(int)))
    keep = np.unique(np.linspace(0, len(states) - 1, 40).astype(int))

    with mpl.rc_context(_style(theme)):
        figure, axes = plt.subplots(figsize=(4.6, 4.9), dpi=150)
        figure.subplots_adjust(0.03, 0.08, 0.97, 0.93)
        axes.set(xticks=[], yticks=[], aspect="equal")
        axes.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.03))
        axes.grid(visible=False)
        axes.spines[:].set_visible(False)
        title = axes.set_title("")
        (line,) = axes.plot([], [], color=theme["series"][0])
        axes.scatter(*cities.T, s=60, color=theme["series"][1], zorder=3)
        caption = axes.text(
            0, -0.02, "", transform=axes.transAxes, color=theme["muted"], va="top"
        )
        frames, durations = [], []
        for i in keep:
            n_done, length, order = states[i]
            line.set_data(*cities[np.append(order, order[0])].T)
            title.set_text(f"Length of the tour: {length:.2f}")
            caption.set_text(f"{n_done:,} evaluations")
            frames.append(_snapshot(figure))
            durations.append(180)
        durations[0], durations[-1] = 1200, 3500
        plt.close(figure)
    _save_animation(FIGURES / f"tour-{name}.gif", frames, durations, theme["surface"])


N_RUNS = 60
N_DIM = 10
N_EVALS = 10_000
CHECKPOINTS = np.arange(100, N_EVALS + 1, 100)
ROTATED = "Rastrigin, rotated"
FUNCTIONS: dict[str, tuple[Any, float]] = {
    "Ackley": (ackley, 32.0),
    "Rastrigin": (rastrigin, 5.12),
    ROTATED: (rastrigin, 5.12),
    "Griewank": (griewank, 600.0),
    "Rosenbrock": (rosenbrock, 5.0),
}
METHODS = {
    "original": "Original ABC",
    "gabc": "Gbest-guided ABC",
    "qabc": "Quick ABC",
    "random": "Random search",
}
# Line styles help readers who cannot tell the colors apart.
LINES: dict[str, Any] = {
    "original": "-",
    "gabc": "-",
    "qabc": (0, (6, 1.2)),
    "random": (0, (1.5, 1.2)),
}


def _run(task: tuple[str, str, int]) -> FloatArray:
    """Return the best value of one run after every checkpoint."""
    function_name, method, seed = task
    function, half = FUNCTIONS[function_name]
    # The optimum is moved away from the center, which some methods find too easily.
    rng = np.random.default_rng([seed, 1])
    shift = rng.uniform(-0.4 * half, 0.4 * half, N_DIM)
    axes = np.eye(N_DIM)
    if function_name == ROTATED:  # makes the parameters depend on each other
        axes = np.linalg.qr(rng.normal(size=(N_DIM, N_DIM)))[0]

    def evaluate(points: FloatArray) -> FloatArray:
        return np.asarray(function((points - shift) @ axes))

    values: list[float] = []
    if method == "random":
        points = np.random.default_rng(seed).uniform(-half, half, (N_EVALS, N_DIM))
        values.extend(evaluate(points))
    else:
        space = ContinuousSpace([(-half, half)] * N_DIM)
        optimizer = ABC(space, variant=method, max_evals=N_EVALS, seed=seed)
        while not optimizer.converged:
            fitness = evaluate(optimizer.ask())
            optimizer.tell(fitness)
            values.extend(fitness)
    return np.minimum.accumulate(values)[CHECKPOINTS - 1]


_curves: dict[tuple[str, str], FloatArray] = {}


def _all_curves() -> dict[tuple[str, str], FloatArray]:
    if not _curves:
        cells = [(f, m) for f in FUNCTIONS for m in METHODS]
        tasks = [(*cell, seed) for cell in cells for seed in range(N_RUNS)]
        with ProcessPoolExecutor(3) as pool:
            results = np.array(list(pool.map(_run, tasks, chunksize=N_RUNS // 4)))
        for cell, curves in zip(cells, np.split(results, len(cells)), strict=True):
            _curves[cell] = curves
    return _curves


def convergence(name: str, theme: dict[str, Any]) -> None:
    """Compare three variants with random search on five problems."""
    curves = _all_curves()
    colors = dict(zip(METHODS, [*theme["series"], theme["text"]], strict=True))
    with mpl.rc_context(_style(theme)):
        figure, axes = plt.subplots(2, 3, figsize=(7.6, 5), dpi=220)
        figure.subplots_adjust(0.075, 0.1, 0.955, 0.94, wspace=0.42, hspace=0.5)
        for panel, function_name in zip(axes.flat, FUNCTIONS, strict=False):
            for method in reversed(METHODS):
                runs = curves[function_name, method]
                low, middle, high = np.quantile(runs, [0.25, 0.5, 0.75], axis=0)
                color = colors[method]
                panel.fill_between(
                    CHECKPOINTS, low, high, color=color, alpha=0.14, linewidth=0
                )
                panel.plot(CHECKPOINTS, middle, color=color, linestyle=LINES[method])
            panel.set(yscale="log", xlim=(0, N_EVALS), title=function_name)
            panel.set_xticks([0, 5_000, 10_000], ["0", "", "10,000"])
        # The same axis for both shows how much ABC loses.
        axes.flat[2].set_ylim(axes.flat[1].get_ylim())
        for panel in axes.flat[2:5]:
            panel.set_xlabel("Evaluations")
        legend = axes.flat[5]
        legend.axis("off")
        legend.set_title("Best value (log scale)")
        handles = [
            mpl.lines.Line2D([], [], color=color, linestyle=LINES[method])
            for method, color in colors.items()
        ]
        legend.legend(
            handles,
            list(METHODS.values()),
            frameon=False,
            loc="upper left",
            bbox_to_anchor=(-0.04, 1.0),
        )
        legend.text(
            0,
            -0.04,
            f"{N_DIM} dimensions,\n20 food sources, {N_RUNS} runs.\n"
            "Lines: medians.\nBands: middle half.",
            color=theme["muted"],
            fontsize=10,
            transform=legend.transAxes,
        )
        figure.savefig(FIGURES / f"convergence-{name}.png")
        plt.close(figure)


def validation(name: str, theme: dict[str, Any]) -> None:
    """Show all published means next to the results of Swarm Seek."""
    with (SOURCE / "published_results.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    functions = ["Sphere", "Rosenbrock", "Ackley", "Griewank", "Rastrigin"]
    names = {"original": "Original ABC", "mabc": "Modified ABC"}
    with mpl.rc_context(_style(theme)):
        figure, axes = plt.subplots(figsize=(7.4, 3.3), dpi=220)
        figure.subplots_adjust(0.125, 0.225, 0.95, 0.86)
        axes.axvspan(0.5, 2, color=theme["muted"], alpha=0.1, linewidth=0)
        axes.axvline(1, color=theme["muted"], linewidth=1.5)
        for color, (variant, label) in zip(
            theme["series"], names.items(), strict=False
        ):
            offset = 0.17 if variant == "original" else -0.17
            chosen = [row for row in rows if row["Variant"] == variant]
            axes.scatter(
                [float(row["Ratio"]) for row in chosen],
                [
                    len(functions) - functions.index(r["Function"]) + offset
                    for r in chosen
                ],
                s=60,
                color=color,
                edgecolors=theme["surface"],
                linewidths=1.2,
                label=f"{label} ({len(chosen)})",
                zorder=3,
            )
        axes.set(xscale="log", xlim=(1 / 3.1, 3.1), ylim=(0.4, len(functions) + 0.6))
        axes.set_yticks(range(len(functions), 0, -1), functions)
        ticks = [1 / 3, 0.5, 1, 2, 3]
        axes.set_xticks(ticks, ["1/3", "1/2", "same", "2 times", "3 times"])
        axes.minorticks_off()
        axes.grid(visible=False, axis="y")
        axes.set_xlabel(
            "Mean of Swarm Seek relative to the published mean\n"
            "← lower is better · higher is worse →"
        )
        axes.legend(
            frameon=False,
            ncols=2,
            loc="lower left",
            bbox_to_anchor=(-0.01, 1.0),
            handletextpad=0.2,
            borderaxespad=0.2,
        )
        figure.savefig(FIGURES / f"validation-{name}.png")
        plt.close(figure)


FIGURE_MAKERS: dict[str, Callable[[str, dict[str, Any]], None]] = {
    "card": card,
    "colony": colony,
    "convergence": convergence,
    "tour": tour,
    "validation": validation,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", help=", ".join(FIGURE_MAKERS))
    names = parser.parse_args().names or list(FIGURE_MAKERS)
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name in names:
        for theme_name, theme in THEMES.items():
            FIGURE_MAKERS[name](theme_name, theme)


if __name__ == "__main__":
    main()
