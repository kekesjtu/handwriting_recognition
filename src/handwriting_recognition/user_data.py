"""Dataset wrapper for user-saved stroke JSON samples."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset

from .config import IMAGE_SIZE
from .render import render_strokes
from .sample_io import find_sample_files, load_sample
from .strokes import normalize_strokes


class StrokeJsonDataset(Dataset):
    """Use UI-saved samples during training or fine-tuning."""

    def __init__(
        self,
        root: Path,
        classes: tuple[str, ...],
        image_size: int = IMAGE_SIZE,
        repeats: int = 20,
        seed: int = 2026,
        augment: bool = False,
    ) -> None:
        self.root = Path(root)
        self.classes = tuple(classes)
        self.class_to_index = {label: index for index, label in enumerate(self.classes)}
        self.files = find_sample_files(self.root, self.classes)
        self.image_size = int(image_size)
        self.repeats = max(1, int(repeats))
        self.seed = int(seed)
        self.augment = False

    def __len__(self) -> int:
        return len(self.files) * self.repeats

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        file_index = index % len(self.files)
        label, strokes = load_sample(self.files[file_index])
        image = render_strokes(
            normalize_strokes(strokes, padding=0.12),
            self.image_size,
            thickness=0.047,
            normalize=False,
        )
        return image, self.class_to_index[label]
