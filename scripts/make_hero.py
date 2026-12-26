"""Render the animation at the top of the README, and the preview card for links.

The animation shows a real run of gbest-guided ABC on the two-dimensional Ackley
function. Each column of the honeycomb is a small part of the search space, and the
higher it is, the better the value there. Every flight of a bee ends at a point that the
run evaluated, batch by batch, and lights up the column. The flight paths, the waves
that mark a much better value, and the circling above the peak are decoration.

Requires Matplotlib (for its fonts) and Pillow, which the package does not depend on::

    pip install matplotlib pillow
    python scripts/make_hero.py              # about a minute
    python scripts/make_hero.py --frame 200  # one frame, to try out changes
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from swarm_seek import ABC, ContinuousSpace
from swarm_seek.benchmarks import ackley
from swarm_seek.types import FloatArray

FIGURES = (
    Path(__file__).resolve().parents[1] / "docs" / "source" / "_static" / "figures"
)

# A typical run: of 200 seeds, about half end with a better value than this one.
SEED, N_BEES, N_EVALS = 37, 24, 720
HALF = 3.3  # the search space goes from -HALF to HALF, the picture from -1 to 1
OPTIMUM = np.array([0.5, -0.35]) / HALF

FPS = 20
WIDTH, HEIGHT = 1040, 560
SCALE = 2  # drawn larger and then reduced, for smooth edges
BACKGROUND = np.array([13.0, 17.0, 23.0])  # GitHub's in dark mode
COOL = [(20, 29, 50), (27, 43, 82), (40, 60, 120), (70, 78, 156), (128, 96, 176)]
HONEY = [(70, 60, 150), (190, 70, 120), (245, 120, 50), (255, 180, 50), (255, 232, 150)]
GOLD, WHITE_HOT = np.array([255.0, 176.0, 58.0]), np.array([255.0, 236.0, 190.0])
LIGHT = np.array([-0.45, 0.35, 0.82]) / np.linalg.norm([-0.45, 0.35, 0.82])


def objective(points: FloatArray) -> FloatArray:
    """Return the Ackley function of points in the picture's coordinates."""
    return np.asarray(ackley((points - OPTIMUM) * HALF))


def goodness(points: FloatArray) -> FloatArray:
    return np.clip(1.0 - objective(points) / 10.5, 0.0, 1.0)


def height(points: FloatArray) -> FloatArray:
    return np.asarray(0.66 * goodness(np.clip(points, -1.0, 1.0)) ** 1.45)


def smooth(x: Any) -> Any:
    """Go from 0 to 1 while ``x`` does, slowly at both ends."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ramp(x: FloatArray, colors: list[tuple[int, int, int]]) -> FloatArray:
    """Interpolate between evenly spaced colors."""
    stops = np.linspace(0.0, 1.0, len(colors))
    channels = np.array(colors, dtype=float).T
    return np.stack([np.interp(x, stops, channel) for channel in channels], axis=-1)


class Camera:
    """A perspective camera that looks at the middle of the landscape."""

    def __init__(self, azimuth: float, elevation: float, zoom: float, shift: float):
        flat = np.cos(elevation)
        away = np.array(
            [np.cos(azimuth) * flat, np.sin(azimuth) * flat, np.sin(elevation)]
        )
        self.eye = np.array([0.0, 0.0, 0.07]) + 3.55 * away
        self.forward = -away
        right = np.cross(self.forward, [0.0, 0.0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up = np.cross(self.right, self.forward)
        self.zoom, self.shift = zoom, shift

    def __call__(self, points: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Return positions in the enlarged picture, and depths."""
        offset = points - self.eye
        depth = offset @ self.forward
        factor = self.zoom * HEIGHT * SCALE / depth
        x = (0.5 + self.shift) * WIDTH * SCALE + (offset @ self.right) * factor
        y = 0.5 * HEIGHT * SCALE - (offset @ self.up) * factor
        return np.stack([x, y], axis=-1), depth


class Landscape:
    """The honeycomb."""

    RADIUS = 0.03

    def __init__(self) -> None:
        dx, dy = np.sqrt(3.0) * self.RADIUS, 1.5 * self.RADIUS
        columns = np.arange(-int(1 / dx) - 1, int(1 / dx) + 2)
        rows = np.arange(-int(1 / dy), int(1 / dy) + 1)
        cells = np.array(
            [(c * dx + r % 2 * dx / 2, r * dy) for r in rows for c in columns]
        )
        self.cells = cells[np.all(np.abs(cells) <= 1.0, axis=1)]
        self.heights = height(self.cells)
        self.goodness = goodness(self.cells)
        angles = np.arange(6) * np.pi / 3
        corners = np.stack([np.sin(angles), np.cos(angles)], axis=-1)
        self.corners = self.cells[:, None] + 0.95 * self.RADIUS * corners
        angles = angles + np.pi / 6
        self.normals = np.stack([np.sin(angles), np.cos(angles), 0 * angles], axis=-1)

    def nearest(self, points: FloatArray) -> Any:
        distances = np.linalg.norm(points[:, None] - self.cells, axis=-1)
        return distances.argmin(axis=1)

    def draw(self, camera: Camera, heat: FloatArray, rise: FloatArray) -> FloatArray:
        """Return the picture, given how much each column glows and has risen."""
        heights = self.heights * rise
        _, depth = camera(np.c_[self.cells, heights])
        top = np.concatenate(
            [self.corners, np.repeat(heights[:, None, None], 6, axis=1)], axis=-1
        )
        bottom = top.copy()
        bottom[..., 2] = -0.1
        upper, lower = camera(top)[0], camera(bottom)[0]

        hot, fog = heat[:, None], 0.55 * np.clip((depth - 2.2) / 2.2, 0, 1)[:, None]
        cool = ramp(self.goodness**1.2, COOL)
        glow = ramp(self.goodness**1.5, HONEY)
        lid = (cool * (1 - hot) + glow * hot) * (1 - fog) + BACKGROUND * fog
        edge = np.minimum(1.35 * lid + 14, 255)
        side = cool * 0.55 * (1 - 0.8 * hot) + glow * 0.42 * hot
        side = side * (1 - fog) + BACKGROUND * fog
        shades = 0.35 + 0.65 * np.clip(self.normals @ LIGHT, 0, 1)
        visible = [k for k in range(6) if self.normals[k] @ camera.forward < -0.02]
        emission = glow * hot**1.5

        size = (WIDTH * SCALE, HEIGHT * SCALE)
        picture = Image.new("RGB", size, _color(BACKGROUND))
        lights = Image.new("RGB", (size[0] // 4, size[1] // 4))
        draw, draw_lights = ImageDraw.Draw(picture), ImageDraw.Draw(lights)
        for i in np.argsort(-depth):  # near columns cover those behind them
            for k in visible:
                n = (k + 1) % 6
                face = np.concatenate(
                    [upper[i, k], upper[i, n], lower[i, n], lower[i, k]]
                )
                draw.polygon(face.tolist(), fill=_color(side[i] * shades[k]))
                draw_lights.polygon((face / 4).tolist(), fill=_color(emission[i] / 4))
            face = upper[i].ravel()
            draw.polygon(face.tolist(), fill=_color(lid[i]), outline=_color(edge[i]))
            draw_lights.polygon((face / 4).tolist(), fill=_color(emission[i]))
        image = np.asarray(_reduce(picture), dtype=float)
        for radius, strength in ((1.5, 0.55), (4.5, 0.75), (13.0, 1.0)):
            halo = lights.filter(ImageFilter.GaussianBlur(radius))
            image = image + strength * np.asarray(
                halo.resize((WIDTH, HEIGHT), Image.Resampling.BICUBIC), dtype=float
            )
        return image


def _color(values: FloatArray) -> tuple[int, ...]:
    return tuple(int(value) for value in values)


def _reduce(image: Image.Image) -> Image.Image:
    return image.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)


def _font(size: int) -> Any:
    family = ["Helvetica Neue", "Arial", "DejaVu Sans"]
    font = font_manager.FontProperties(family=family)
    return ImageFont.truetype(font_manager.findfont(font), size)


def _match(bees: FloatArray, points: FloatArray) -> FloatArray:
    """Give every bee a point of the next batch, mostly one nearby."""
    distances = np.linalg.norm(bees[:, None, :2] - points[None], axis=-1)
    order = np.empty(len(bees), dtype=int)
    free = np.ones(len(points), dtype=bool)
    for bee in distances.min(axis=1).argsort()[::-1]:
        order[bee] = np.where(free, distances[bee], np.inf).argmin()
        free[order[bee]] = False
    return np.asarray(points[order])


class Film:
    """The run, and what every moment of it looks like."""

    def __init__(self) -> None:
        space = ContinuousSpace([(-HALF, HALF)] * 2)
        optimizer = ABC(
            space, variant="gabc", pop_size=N_BEES, max_evals=N_EVALS, seed=SEED
        )
        self.counts: list[int] = []
        self.bests: list[float] = []
        batches = []
        while not optimizer.converged:
            points = np.array(optimizer.ask()) / HALF
            optimizer.tell(objective(points))
            batches.append(points)
            self.counts.append(optimizer.n_evals)
            self.bests.append(optimizer.best.fitness)
        final = optimizer.colony._population / HALF

        rng = np.random.default_rng(5)
        angles = rng.uniform(0, 2 * np.pi, N_BEES)
        sky = np.c_[
            2.6 * np.cos(angles), 2.6 * np.sin(angles), rng.uniform(1.2, 1.8, N_BEES)
        ]
        stops, times, pause = [sky], [0.2], 1.15
        for points in batches:  # slow at first, then faster and faster
            stops.append(self._above(_match(stops[-1], points), 0.045))
            times.append(times[-1] + pause)
            pause = max(0.205, 0.8 * pause)
        stops.append(self._above(_match(stops[-1], final), 0.05))
        self.t_final = times[-1] + 0.5
        self.t_leave = self.t_final + 1.7
        self.duration = self.t_leave + 1.25
        self.stops = np.array([*stops, stops[-1], sky])
        self.times = np.array([*times, self.t_final, self.t_leave, self.t_leave + 0.9])
        self.n_batches = len(batches)
        self.n_frames = round(self.duration * FPS)
        self.delays = rng.uniform(0, 0.22, N_BEES)
        self.phases = rng.uniform(0, 2 * np.pi, (N_BEES, 3))
        self.ranks = rng.permutation(N_BEES) / N_BEES
        self.offsets = rng.permutation(N_BEES) / N_BEES

    @staticmethod
    def _above(points: FloatArray, gap: float) -> FloatArray:
        return np.asarray(np.c_[points, height(points) + gap])

    @cached_property
    def landscape(self) -> Landscape:
        return Landscape()

    def _bees(self, t: float) -> FloatArray:
        """Return the positions of the bees."""
        i = int(
            np.clip(np.searchsorted(self.times, t, "right") - 1, 0, len(self.times) - 2)
        )
        start, end = self.stops[i], self.stops[i + 1]
        progress = (t - self.times[i]) / (self.times[i + 1] - self.times[i])
        done = smooth((progress - self.delays) / (0.96 - self.delays))
        bees = start + (end - start) * done[:, None]
        if i < len(self.times) - 2:  # fly in an arc
            distances = np.linalg.norm((end - start)[:, :2], axis=1)
            bees[:, 2] += 0.42 * np.minimum(distances, 0.9) * np.sin(np.pi * done)
        inside = np.all(np.abs(bees[:, :2]) < 1.02, axis=1)
        floor = height(bees[:, :2]) + 0.04
        bees[:, 2] = np.where(inside, np.maximum(bees[:, 2], floor), bees[:, 2])

        # Bees that share a spot circle above it, so that each of them stays visible.
        gaps = np.linalg.norm(bees[:, None, :2] - bees[None, :, :2], axis=-1)
        crowd = smooth((np.exp(-((gaps / 0.07) ** 2)).sum(axis=1) - 1) / 7) * inside
        angles = 2 * np.pi * self.ranks + t * (2.6 + 0.5 * self.offsets)
        radii = crowd * (0.12 + 0.07 * self.offsets)
        bees[:, 0] += radii * np.cos(angles)
        bees[:, 1] += radii * np.sin(angles)
        bees[:, 2] += crowd * (0.015 + 0.11 * self.offsets)
        return np.asarray(
            bees + 0.01 * np.sin(t * np.array([5.1, 4.3, 6.7]) + self.phases)
        )

    def _heat(self, t: float) -> FloatArray:
        """Return how much every column glows, from 0 to 1."""
        cells = self.landscape.cells
        heat = np.zeros(len(cells))
        for k in range(self.n_batches):
            age = t - self.times[k + 1] + 0.05
            if age <= 0:
                break
            points = self.stops[k + 1][:, :2]
            tried = self.landscape.nearest(points)
            np.maximum.at(heat, tried, 0.78 + 0.22 * np.exp(-age / 0.55))
            if k == 0 or self.bests[k] < 0.45 * self.bests[k - 1]:  # a wave
                center = cells[tried[objective(points).argmin()]]
                distances = np.linalg.norm(cells - center, axis=1)
                ring = np.exp(-(((distances - 1.15 * age) / 0.05) ** 2))
                heat = np.maximum(heat, 0.42 * ring * np.exp(-age / 0.55))
        if t > self.t_final:
            heat[self.landscape.heights.argmax()] = 1.0
        return heat

    def picture(self, t: float, zoom: float = 1.7, shift: float = 0.0) -> FloatArray:
        """Return the scene at a time in seconds."""
        turn = 2 * np.pi * t / self.duration
        camera = Camera(
            0.92 + 0.3 * np.sin(turn - 0.6), 0.6 + 0.05 * np.sin(turn), zoom, shift
        )
        distances = np.linalg.norm(self.landscape.cells - OPTIMUM, axis=1)
        rise = smooth((1.5 * t - 0.55 * distances) / 0.75)
        fall = smooth((t - self.t_leave - 0.35 - 0.12 * (1.6 - distances)) / 0.7)
        heat = self._heat(t) * (1 - self._fade(t))
        image = self.landscape.draw(camera, heat, 0.03 + 0.97 * rise * (1 - fall))
        image = self._draw_bees(image, camera, t)
        bright = 225 + 30 * (1 - np.exp(-(image - 225) / 60))
        return np.where(image > 225, bright, image)

    def _fade(self, t: float) -> Any:
        return smooth((t - self.t_leave - 0.15) / 0.95)

    def _draw_bees(self, image: FloatArray, camera: Camera, t: float) -> FloatArray:
        n_trail = 22
        trail = [self._bees(max(t - 0.013 * i, 0.0)) for i in reversed(range(n_trail))]
        points, depths = camera(np.array(trail))
        layer = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE))
        draw = ImageDraw.Draw(layer)
        for i in range(n_trail - 1):
            age = ((i + 1) / n_trail) ** 2.2
            for start, end, depth in zip(
                points[i], points[i + 1], depths[i], strict=True
            ):
                width = max(1, round(SCALE * (0.6 + 2 * age) * 3.3 / depth))
                draw.line([*start, *end], fill=_color(0.95 * age * GOLD), width=width)
        layer = _reduce(layer)
        blurred = layer.filter(ImageFilter.GaussianBlur(4))
        image = image + np.asarray(layer, float) + 0.7 * np.asarray(blurred, float)

        n = 22
        y, x = np.mgrid[-n : n + 1, -n : n + 1]
        spot = np.exp(-(x**2 + y**2) / 2.7**2) + 0.35 * np.exp(-(x**2 + y**2) / 8.0**2)
        glow = spot[..., None] * (0.95 * WHITE_HOT + 0.45 * GOLD)
        padded = np.pad(image, ((n, n), (n, n), (0, 0)))
        for (left, top), depth in zip(points[-1] / SCALE, depths[-1], strict=True):
            i, k = round(top), round(left)
            if 0 <= i < HEIGHT and 0 <= k < WIDTH:
                padded[i : i + 2 * n + 1, k : k + 2 * n + 1] += glow * 3.3 / depth
        return padded[n:-n, n:-n]

    def frame(self, number: int) -> Image.Image:
        t = number / FPS
        image = self.picture(t)
        k = (
            int(np.searchsorted(self.times[1 : self.n_batches + 1], t + 0.02, "right"))
            - 1
        )
        if k >= 0:
            texts = Image.new("L", (WIDTH, HEIGHT))
            draw = ImageDraw.Draw(texts)
            best = self.bests[k]
            value = f"{best:.4f}" if best >= 0.001 else f"{best:.5f}"
            large, small = _font(42), _font(23)
            y, y_label = HEIGHT - 84, HEIGHT - 38
            draw.text((38, y), str(self.counts[k]), font=large, fill=245)
            draw.text((38, y_label), "evaluations", font=small, fill=165)
            draw.text((WIDTH - 38, y), value, font=large, fill=245, anchor="ra")
            label = "gap to the best possible value"
            draw.text((WIDTH - 38, y_label), label, font=small, fill=165, anchor="ra")
            opacity = smooth((t - 0.9) / 0.5) * (1 - self._fade(t))
            mask = np.asarray(texts, dtype=float)[..., None] / 255 * opacity
            image = image * (1 - mask) + 245 * mask
        return Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))


def make_card(film: Film) -> Image.Image:
    """Return the preview image that appears when someone shares a link."""
    scene = film.picture(film.t_final + 0.6, zoom=1.55, shift=0.17)
    size = (1280, 640)
    image = Image.fromarray(np.clip(scene, 0, 255).astype(np.uint8))
    scaled = image.resize(
        (size[0], size[0] * HEIGHT // WIDTH), Image.Resampling.LANCZOS
    )
    card = scaled.crop((0, 0, *size))
    draw = ImageDraw.Draw(card)
    draw.text((70, 70), "Swarm Seek", font=_font(84), fill="#f4f4f4")
    text = "Artificial Bee Colony\noptimization for Python"
    draw.text((74, 180), text, font=_font(38), fill="#d8d8d8", spacing=14)
    text = "Ask/tell · scikit-learn · Optuna"
    draw.text((74, 560), text, font=_font(27), fill="#a8a8a8")
    return card


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, help="only show this frame")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    film = Film()
    if args.frame is not None:
        film.frame(args.frame).show()
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    make_card(film).save(FIGURES / "card.png", optimize=True)
    with ProcessPoolExecutor(args.jobs) as pool:
        frames = list(pool.map(film.frame, range(film.n_frames), chunksize=8))
    frames[0].save(
        FIGURES / "hero.webp",
        save_all=True,
        append_images=frames[1:],
        duration=1000 // FPS,
        loop=0,
        quality=45,
        method=4,
    )


if __name__ == "__main__":
    main()
