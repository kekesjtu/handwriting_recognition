"""Read and write user-created stroke samples."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from .config import USER_SAMPLE_DIR
from .strokes import Strokes, clean_strokes


def save_sample(label: str, strokes: Strokes, output_root: Path = USER_SAMPLE_DIR) -> Path:
    """Save one normalized stroke sample as JSON."""
    label = label.strip().upper()
    if not label:
        raise ValueError("label is required")

    cleaned = clean_strokes(strokes)
    if not cleaned:
        raise ValueError("strokes are empty")

    target_dir = output_root / label
    target_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = target_dir / f"{label}_{timestamp}.json"
    payload = {
        "label": label,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "strokes": cleaned,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_sample(path: Path) -> tuple[str, Strokes]:
    """Load label and strokes from one JSON sample."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    label = str(payload.get("label") or path.parent.name).strip().upper()
    strokes = clean_strokes(payload.get("strokes", []))
    return label, strokes


def find_sample_files(root: Path, classes: tuple[str, ...]) -> list[Path]:
    """Find usable sample JSON files under root."""
    if not root.exists():
        return []
    class_set = set(classes)
    files: list[Path] = []
    for path in root.rglob("*.json"):
        try:
            label, strokes = load_sample(path)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        if label in class_set and strokes:
            files.append(path)
    return sorted(files)
