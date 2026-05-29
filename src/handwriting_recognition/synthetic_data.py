"""Synthetic handwritten letter data generated from vector stroke templates."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

import torch
from torch.utils.data import Dataset

from .config import DEFAULT_CLASSES, IMAGE_SIZE
from .render import render_strokes
from .strokes import Point, Stroke, Strokes, normalize_strokes


def _poly(*points: Point) -> Stroke:
    return list(points)


def _cubic(p0: Point, p1: Point, p2: Point, p3: Point, steps: int = 18) -> Stroke:
    points: Stroke = []
    for index in range(steps + 1):
        t = index / steps
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1]
        points.append((x, y))
    return points


def _arc(
    center: Point,
    radius_x: float,
    radius_y: float,
    start_degrees: float,
    end_degrees: float,
    steps: int = 28,
) -> Stroke:
    points: Stroke = []
    for index in range(steps + 1):
        angle = math.radians(start_degrees + (end_degrees - start_degrees) * index / steps)
        points.append((center[0] + radius_x * math.cos(angle), center[1] + radius_y * math.sin(angle)))
    return points


LETTER_TEMPLATES: dict[str, Strokes] = {
    "A": [_poly((0.18, 0.88), (0.50, 0.12), (0.82, 0.88)), _poly((0.33, 0.58), (0.67, 0.58))],
    "B": [
        _poly((0.24, 0.12), (0.24, 0.88)),
        _cubic((0.24, 0.12), (0.78, 0.10), (0.80, 0.42), (0.24, 0.50)),
        _cubic((0.24, 0.50), (0.82, 0.58), (0.76, 0.92), (0.24, 0.88)),
    ],
    "C": [_arc((0.55, 0.50), 0.34, 0.39, -60, -300)],
    "D": [_poly((0.24, 0.12), (0.24, 0.88)), _cubic((0.24, 0.12), (0.82, 0.18), (0.82, 0.82), (0.24, 0.88))],
    "E": [_poly((0.75, 0.12), (0.24, 0.12), (0.24, 0.88), (0.78, 0.88)), _poly((0.24, 0.50), (0.68, 0.50))],
    "F": [_poly((0.24, 0.88), (0.24, 0.12), (0.78, 0.12)), _poly((0.24, 0.50), (0.66, 0.50))],
    "G": [_arc((0.55, 0.50), 0.34, 0.39, -55, -320), _poly((0.56, 0.55), (0.82, 0.55), (0.82, 0.73))],
    "H": [_poly((0.22, 0.12), (0.22, 0.88)), _poly((0.78, 0.12), (0.78, 0.88)), _poly((0.22, 0.50), (0.78, 0.50))],
    "I": [_poly((0.30, 0.12), (0.70, 0.12)), _poly((0.50, 0.12), (0.50, 0.88)), _poly((0.30, 0.88), (0.70, 0.88))],
    "J": [_poly((0.25, 0.12), (0.75, 0.12)), _cubic((0.64, 0.12), (0.64, 0.70), (0.52, 0.90), (0.28, 0.76))],
    "K": [_poly((0.24, 0.12), (0.24, 0.88)), _poly((0.78, 0.12), (0.24, 0.51), (0.82, 0.88))],
    "L": [_poly((0.24, 0.12), (0.24, 0.88), (0.80, 0.88))],
    "M": [_poly((0.18, 0.88), (0.18, 0.12), (0.50, 0.55), (0.82, 0.12), (0.82, 0.88))],
    "N": [_poly((0.20, 0.88), (0.20, 0.12), (0.80, 0.88), (0.80, 0.12))],
    "O": [_arc((0.50, 0.50), 0.34, 0.40, -90, 270, 36)],
    "P": [_poly((0.24, 0.88), (0.24, 0.12)), _cubic((0.24, 0.12), (0.78, 0.10), (0.80, 0.46), (0.24, 0.52))],
    "Q": [_arc((0.50, 0.50), 0.34, 0.40, -90, 270, 36), _poly((0.58, 0.66), (0.82, 0.90))],
    "R": [
        _poly((0.24, 0.88), (0.24, 0.12)),
        _cubic((0.24, 0.12), (0.78, 0.10), (0.80, 0.46), (0.24, 0.52)),
        _poly((0.45, 0.52), (0.82, 0.88)),
    ],
    "S": [
        _cubic((0.78, 0.20), (0.36, 0.02), (0.18, 0.36), (0.48, 0.50), 16)
        + _cubic((0.48, 0.50), (0.86, 0.64), (0.62, 0.98), (0.22, 0.80), 16)[1:]
    ],
    "T": [_poly((0.18, 0.12), (0.82, 0.12)), _poly((0.50, 0.12), (0.50, 0.88))],
    "U": [_poly((0.20, 0.12), (0.20, 0.62)) + _cubic((0.20, 0.62), (0.20, 0.92), (0.80, 0.92), (0.80, 0.62))[1:] + _poly((0.80, 0.62), (0.80, 0.12))[1:]],
    "V": [_poly((0.18, 0.14), (0.50, 0.88), (0.82, 0.14))],
    "W": [_poly((0.16, 0.14), (0.32, 0.88), (0.50, 0.45), (0.68, 0.88), (0.84, 0.14))],
    "X": [_poly((0.20, 0.14), (0.80, 0.88)), _poly((0.80, 0.14), (0.20, 0.88))],
    "Y": [_poly((0.18, 0.14), (0.50, 0.50), (0.82, 0.14)), _poly((0.50, 0.50), (0.50, 0.88))],
    "Z": [_poly((0.20, 0.14), (0.80, 0.14), (0.20, 0.88), (0.82, 0.88))],
}


def augment_strokes(strokes: Sequence[Sequence[Point]], rng: random.Random, jitter: float = 0.018) -> Strokes:
    """Apply small geometric perturbations to a stroke template."""
    angle = math.radians(rng.uniform(-12.0, 12.0))
    scale_x = rng.uniform(0.88, 1.10)
    scale_y = rng.uniform(0.88, 1.10)
    shear = rng.uniform(-0.10, 0.10)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    augmented: Strokes = []
    for stroke in strokes:
        new_stroke: Stroke = []
        for x, y in stroke:
            x += rng.gauss(0.0, jitter)
            y += rng.gauss(0.0, jitter)
            x -= 0.5
            y -= 0.5
            x += shear * y
            x *= scale_x
            y *= scale_y
            rotated_x = x * cos_a - y * sin_a
            rotated_y = x * sin_a + y * cos_a
            new_stroke.append((rotated_x + 0.5, rotated_y + 0.5))
        augmented.append(new_stroke)
    return augmented


def make_synthetic_image(
    label: str,
    rng: random.Random,
    image_size: int = IMAGE_SIZE,
    augment: bool = True,
) -> torch.Tensor:
    """Generate one [1, H, W] tensor for the requested label."""
    if label not in LETTER_TEMPLATES:
        raise ValueError(f"Unsupported label: {label}")

    strokes = LETTER_TEMPLATES[label]
    if augment:
        strokes = augment_strokes(strokes, rng)
    padding = rng.uniform(0.08, 0.16) if augment else 0.12
    thickness = rng.uniform(0.035, 0.065) if augment else 0.047
    image = render_strokes(normalize_strokes(strokes, padding=padding), image_size, thickness, normalize=False)

    if augment:
        generator = torch.Generator().manual_seed(rng.randint(0, 2_147_483_647))
        image = image + torch.rand(image.shape, generator=generator) * rng.uniform(0.0, 0.035)
        keep = torch.rand(image.shape, generator=generator) > rng.uniform(0.0, 0.018)
        image = image * keep.float()
    return image.clamp(0.0, 1.0)


class SyntheticHandwritingDataset(Dataset):
    """Balanced synthetic dataset for uppercase handwritten letters."""

    def __init__(
        self,
        classes: Sequence[str] = DEFAULT_CLASSES,
        samples_per_class: int = 250,
        image_size: int = IMAGE_SIZE,
        seed: int = 42,
        augment: bool = True,
    ) -> None:
        self.classes = tuple(classes)
        self.samples_per_class = int(samples_per_class)
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.augment = bool(augment)

        unsupported = [label for label in self.classes if label not in LETTER_TEMPLATES]
        if unsupported:
            raise ValueError(f"Unsupported labels: {', '.join(unsupported)}")

    def __len__(self) -> int:
        return len(self.classes) * self.samples_per_class

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        class_index = index % len(self.classes)
        sample_index = index // len(self.classes)
        label = self.classes[class_index]
        rng = random.Random(self.seed + class_index * 100_003 + sample_index * 997)
        return make_synthetic_image(label, rng, self.image_size, self.augment), class_index
