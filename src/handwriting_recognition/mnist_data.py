"""MNIST handwritten digit dataset integration."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from .config import DEFAULT_DIGIT_CLASSES, MNIST_DIR


def _import_torchvision():
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "MNIST training requires torchvision, numpy and pillow. "
            "Install them in pytorch_env before using --task digits."
        ) from exc
    return datasets, transforms


class MnistLabelDataset(Dataset):
    """Map torchvision MNIST labels into this project's class indices."""

    def __init__(self, dataset: Dataset, target_to_index: dict[int, int]) -> None:
        self.dataset = dataset
        self.target_to_index = target_to_index

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image, target = self.dataset[index]
        return image, self.target_to_index[int(target)]


def _mnist_transform():
    _datasets, transforms = _import_torchvision()
    return transforms.ToTensor()


def _target_map(classes: tuple[str, ...]) -> dict[int, int]:
    unsupported = [label for label in classes if label not in DEFAULT_DIGIT_CLASSES]
    if unsupported:
        raise ValueError(
            "MNIST supports digit labels 0-9 only. "
            f"Unsupported classes: {', '.join(unsupported)}"
        )
    return {int(label): index for index, label in enumerate(classes)}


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


def build_mnist_dataset(
    train: bool,
    classes: tuple[str, ...] = DEFAULT_DIGIT_CLASSES,
    root: Path = MNIST_DIR,
    download: bool = False,
    limit_per_class: int | None = None,
) -> Dataset:
    """Build an MNIST dataset for handwritten digit recognition."""
    datasets, _transforms = _import_torchvision()
    target_to_index = _target_map(classes)
    dataset = datasets.MNIST(
        root=str(root),
        train=train,
        download=download,
        transform=_mnist_transform(),
    )

    indices = _filtered_indices(dataset, target_to_index, limit_per_class=limit_per_class)
    if not indices:
        raise RuntimeError(
            f"No MNIST samples found under {root}. "
            "Use --download-mnist once or check the dataset path."
        )
    return MnistLabelDataset(Subset(dataset, indices), target_to_index)
