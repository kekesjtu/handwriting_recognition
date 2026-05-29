"""Rasterize normalized pen strokes to PyTorch tensors."""

from __future__ import annotations

from functools import lru_cache

import torch

from .config import IMAGE_SIZE
from .strokes import Point, Strokes, normalize_strokes


@lru_cache(maxsize=16)
def _pixel_grid(image_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    axis = (torch.arange(image_size, dtype=torch.float32) + 0.5) / image_size
    yy, xx = torch.meshgrid(axis, axis, indexing="ij")
    return xx, yy


def _segment_ink(
    image_size: int,
    start: Point,
    end: Point,
    thickness: float,
) -> torch.Tensor:
    """Return an anti-aliased ink mask for one line segment."""
    xx, yy = _pixel_grid(image_size)
    ax, ay = start
    bx, by = end
    vx = bx - ax
    vy = by - ay
    segment_length_sq = vx * vx + vy * vy

    if segment_length_sq < 1e-10:
        distance = torch.sqrt((xx - ax) ** 2 + (yy - ay) ** 2)
    else:
        projection = ((xx - ax) * vx + (yy - ay) * vy) / segment_length_sq
        projection = torch.clamp(projection, 0.0, 1.0)
        nearest_x = ax + projection * vx
        nearest_y = ay + projection * vy
        distance = torch.sqrt((xx - nearest_x) ** 2 + (yy - nearest_y) ** 2)

    edge = max(thickness * 0.45, 1.0 / image_size)
    return torch.clamp((thickness + edge - distance) / edge, 0.0, 1.0)


def render_strokes(
    strokes: Strokes,
    image_size: int = IMAGE_SIZE,
    thickness: float = 0.045,
    normalize: bool = True,
    padding: float = 0.12,
) -> torch.Tensor:
    """Render strokes into a [1, H, W] tensor with white ink on black background."""
    prepared = normalize_strokes(strokes, padding=padding) if normalize else strokes
    image = torch.zeros((image_size, image_size), dtype=torch.float32)

    for stroke in prepared:
        if len(stroke) == 1:
            image = torch.maximum(image, _segment_ink(image_size, stroke[0], stroke[0], thickness))
            continue
        for start, end in zip(stroke, stroke[1:]):
            image = torch.maximum(image, _segment_ink(image_size, start, end, thickness))

    return image.clamp(0.0, 1.0).unsqueeze(0)


def ascii_preview(image: torch.Tensor, width: int = 28) -> str:
    """Create a compact terminal preview for debugging."""
    if image.dim() == 3:
        image = image[0]
    chars = []
    for row in image:
        line = "".join("#" if value.item() > 0.35 else "." for value in row[:width])
        chars.append(line)
    return "\n".join(chars)
