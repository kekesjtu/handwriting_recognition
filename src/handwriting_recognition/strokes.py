"""Stroke geometry helpers shared by training, inference and UI."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

Point = tuple[float, float]
Stroke = list[Point]
Strokes = list[Stroke]


def clamp01(value: float) -> float:
    """Clamp a coordinate to the normalized drawing area."""
    return max(0.0, min(1.0, value))


def clean_strokes(strokes: Iterable[Sequence[Sequence[float]]]) -> Strokes:
    """Convert nested coordinates to a normalized list representation."""
    cleaned: Strokes = []
    for stroke in strokes:
        points: Stroke = []
        for point in stroke:
            if len(point) < 2:
                continue
            points.append((float(point[0]), float(point[1])))
        if points:
            cleaned.append(points)
    return cleaned


def bounding_box(strokes: Sequence[Sequence[Point]]) -> tuple[float, float, float, float]:
    """Return min_x, min_y, max_x, max_y for all points."""
    points = [point for stroke in strokes for point in stroke]
    if not points:
        return 0.0, 0.0, 1.0, 1.0
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def normalize_strokes(strokes: Sequence[Sequence[Point]], padding: float = 0.12) -> Strokes:
    """Center strokes and preserve aspect ratio inside a unit square."""
    cleaned = clean_strokes(strokes)
    if not cleaned:
        return []

    min_x, min_y, max_x, max_y = bounding_box(cleaned)
    width = max(max_x - min_x, 1e-6)
    height = max(max_y - min_y, 1e-6)
    scale = (1.0 - 2.0 * padding) / max(width, height)

    content_width = width * scale
    content_height = height * scale
    offset_x = (1.0 - content_width) / 2.0 - min_x * scale
    offset_y = (1.0 - content_height) / 2.0 - min_y * scale

    normalized: Strokes = []
    for stroke in cleaned:
        normalized.append([(x * scale + offset_x, y * scale + offset_y) for x, y in stroke])
    return normalized


def prune_close_points(stroke: Sequence[Point], min_distance: float = 0.004) -> Stroke:
    """Drop very dense mouse samples while keeping the stroke shape."""
    if not stroke:
        return []

    kept: Stroke = [stroke[0]]
    min_distance_sq = min_distance * min_distance
    for point in stroke[1:]:
        last = kept[-1]
        distance_sq = (point[0] - last[0]) ** 2 + (point[1] - last[1]) ** 2
        if distance_sq >= min_distance_sq:
            kept.append(point)

    if kept[-1] != stroke[-1]:
        kept.append(stroke[-1])
    return kept


def normalize_canvas_point(x: float, y: float, width: int, height: int) -> Point:
    """Map a canvas pixel coordinate into [0, 1] x [0, 1]."""
    return clamp01(x / max(width, 1)), clamp01(y / max(height, 1))
