"""EMNIST dataset integration.

The imports for torchvision are intentionally lazy so the synthetic dataset and
UI still work in minimal PyTorch environments.
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import Dataset, Subset

from .config import DEFAULT_CLASSES, DEFAULT_EMNIST_CASE, DEFAULT_EMNIST_SPLIT, EMNIST_DIR


def _import_torchvision():
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "EMNIST training requires torchvision, numpy and pillow. "
            "Install them in pytorch_env before using --data-source emnist."
        ) from exc
    return datasets, transforms


class EmnistLabelDataset(Dataset):
    """Map torchvision EMNIST labels into this project's class indices."""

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
        # A horizontal flip would turn p-like samples into q-like samples.
        transform_steps.append(transforms.Lambda(lambda image: image.transpose(1, 2)))
    return transforms.Compose(transform_steps)


def _validate_letter_classes(classes: tuple[str, ...], source_name: str) -> None:
    unsupported = [label for label in classes if label not in DEFAULT_CLASSES]
    if unsupported:
        raise ValueError(
            f"{source_name} supports A-Z labels only. "
            f"Unsupported classes: {', '.join(unsupported)}"
        )


def _letters_target_map(classes: tuple[str, ...]) -> dict[int, int]:
    _validate_letter_classes(classes, "EMNIST letters")
    # torchvision EMNIST(split="letters") uses targets 1..26 for A..Z.
    return {ord(label) - ord("A") + 1: index for index, label in enumerate(classes)}


def _byclass_target_map(classes: tuple[str, ...], case: str) -> dict[int, int]:
    _validate_letter_classes(classes, "EMNIST byclass")
    if case not in {"uppercase", "lowercase", "merged"}:
        raise ValueError("--emnist-case must be uppercase, lowercase or merged")

    target_to_index: dict[int, int] = {}
    for index, label in enumerate(classes):
        letter_offset = ord(label) - ord("A")
        if case in {"uppercase", "merged"}:
            target_to_index[10 + letter_offset] = index
        if case in {"lowercase", "merged"}:
            target_to_index[36 + letter_offset] = index
    return target_to_index


def build_target_map(classes: tuple[str, ...], split: str, case: str) -> dict[int, int]:
    """Map raw EMNIST target ids to this project's class indices."""
    if split == "letters":
        if case != "merged":
            raise ValueError(
                "EMNIST split='letters' merges uppercase and lowercase samples. "
                "Use --emnist-case merged for case-insensitive training, or "
                "--emnist-split byclass --emnist-case uppercase for uppercase-only training."
            )
        return _letters_target_map(classes)
    if split == "byclass":
        return _byclass_target_map(classes, case)
    raise ValueError("This project supports EMNIST split='byclass' or split='letters' for A-Z recognition.")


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
    split: str = DEFAULT_EMNIST_SPLIT,
    case: str = DEFAULT_EMNIST_CASE,
    download: bool = False,
    limit_per_class: int | None = None,
    orientation_fix: bool = True,
) -> Dataset:
    """Build an EMNIST dataset for this project's label space."""
    datasets, _transforms = _import_torchvision()
    target_to_index = build_target_map(classes, split=split, case=case)
    dataset = datasets.EMNIST(
        root=str(root),
        split=split,
        train=train,
        download=download,
        transform=_emnist_transform(orientation_fix=orientation_fix),
    )

    indices = _filtered_indices(dataset, target_to_index, limit_per_class=limit_per_class)
    if not indices:
        raise RuntimeError(
            f"No EMNIST samples found under {root}. "
            "Use --download-emnist once or check the dataset path."
        )
    return EmnistLabelDataset(Subset(dataset, indices), target_to_index)
