"""EMNIST uppercase-letter dataset integration."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from .config import DEFAULT_UPPERLETTER_CLASSES, DEFAULT_UPPER_EMNIST_SPLIT, EMNIST_DIR


UPPER_EMNIST_TARGET_OFFSET = 10


def _import_torchvision():
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "Uppercase EMNIST training requires torchvision, numpy and pillow. "
            "Install them in pytorch_env before training uppercase EMNIST."
        ) from exc
    return datasets, transforms


class EmnistUpperLabelDataset(Dataset):
    """Map EMNIST ByClass uppercase labels into this project's class indices."""

    def __init__(self, dataset: Dataset, target_to_index: dict[int, int]) -> None:
        self.dataset = dataset
        self.target_to_index = target_to_index

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, target = self.dataset[index]
        return image, self.target_to_index[int(target)]


def _emnist_transform(orientation_fix: bool = True):
    _datasets, transforms = _import_torchvision()
    transform_steps = [transforms.ToTensor()]
    if orientation_fix:
        # EMNIST IDX files are stored with height/width axes transposed.
        transform_steps.append(transforms.Lambda(lambda image: image.transpose(1, 2)))
    return transforms.Compose(transform_steps)


def _validate_upperletter_classes(classes: tuple[str, ...]) -> None:
    unsupported = [label for label in classes if label not in DEFAULT_UPPERLETTER_CLASSES]
    if unsupported:
        raise ValueError(
            "Uppercase EMNIST training supports A-Z labels only. "
            f"Unsupported classes: {', '.join(unsupported)}"
        )


def _upper_byclass_target_map(classes: tuple[str, ...]) -> dict[int, int]:
    """Map EMNIST ByClass raw labels 10-35 to local class indices."""
    _validate_upperletter_classes(classes)
    return {
        UPPER_EMNIST_TARGET_OFFSET + ord(label) - ord("A"): index
        for index, label in enumerate(classes)
    }


def _filtered_indices(dataset: Dataset, target_to_index: dict[int, int], limit_per_class: int | None) -> list[int]:
    targets = [int(target) for target in getattr(dataset, "targets")]
    counts = {target: 0 for target in target_to_index}
    indices: list[int] = []

    for index, target in enumerate(targets):
        if target not in target_to_index:
            continue
        if limit_per_class is not None and counts[target] >= limit_per_class:
            continue
        indices.append(index)
        counts[target] += 1
    return indices


def build_emnist_dataset(
    train: bool,
    classes: tuple[str, ...],
    root: Path = EMNIST_DIR,
    download: bool = False,
    limit_per_class: int | None = None,
    orientation_fix: bool = True,
) -> Dataset:
    """Build the uppercase-only EMNIST ByClass dataset."""
    datasets, _transforms = _import_torchvision()
    target_to_index = _upper_byclass_target_map(classes)
    dataset = datasets.EMNIST(
        root=str(root),
        split=DEFAULT_UPPER_EMNIST_SPLIT,
        train=train,
        download=download,
        transform=_emnist_transform(orientation_fix=orientation_fix),
    )

    indices = _filtered_indices(dataset, target_to_index, limit_per_class=limit_per_class)
    if not indices:
        raise RuntimeError(
            f"No uppercase EMNIST samples found under {root}. "
            "Use --download-emnist once or check the dataset path."
        )
    return EmnistUpperLabelDataset(Subset(dataset, indices), target_to_index)

