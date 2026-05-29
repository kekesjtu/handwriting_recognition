"""Training entry point for the handwriting recognizer."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

from .config import (
    DEFAULT_CHECKPOINT,
    DEFAULT_CLASSES,
    DEFAULT_DATA_SOURCE,
    DEFAULT_EMNIST_CASE,
    DEFAULT_EMNIST_SPLIT,
    EMNIST_DIR,
    IMAGE_SIZE,
    USER_SAMPLE_DIR,
)
from .emnist_data import build_emnist_dataset
from .model import HandwritingCNN, count_parameters
from .synthetic_data import SyntheticHandwritingDataset
from .user_data import StrokeJsonDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a handwritten uppercase character recognizer.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--samples-per-class", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classes", type=str, default="".join(DEFAULT_CLASSES))
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, cuda:0 ...")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--data-source", choices=("synthetic", "emnist", "mixed"), default=DEFAULT_DATA_SOURCE)
    parser.add_argument("--emnist-root", type=Path, default=EMNIST_DIR)
    parser.add_argument("--emnist-split", choices=("byclass", "letters"), default=DEFAULT_EMNIST_SPLIT)
    parser.add_argument("--emnist-case", choices=("uppercase", "lowercase", "merged"), default=DEFAULT_EMNIST_CASE)
    parser.add_argument(
        "--download-emnist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download EMNIST automatically when it is missing. Use --no-download-emnist for offline runs.",
    )
    parser.add_argument("--emnist-limit-per-class", type=int, default=None)
    parser.add_argument("--no-emnist-orientation-fix", action="store_true")
    parser.add_argument("--user-data", type=Path, default=USER_SAMPLE_DIR)
    parser.add_argument("--user-repeats", type=int, default=20)
    parser.add_argument("--no-user-data", action="store_true")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def build_dataloaders(args: argparse.Namespace, classes: tuple[str, ...]) -> tuple[DataLoader, DataLoader, int]:
    train_datasets = []

    if args.data_source in {"synthetic", "mixed"}:
        train_datasets.append(
            SyntheticHandwritingDataset(
                classes=classes,
                samples_per_class=args.samples_per_class,
                image_size=args.image_size,
                seed=args.seed,
                augment=True,
            )
        )

    if args.data_source in {"emnist", "mixed"}:
        train_datasets.append(
            build_emnist_dataset(
                train=True,
                classes=classes,
                root=args.emnist_root,
                split=args.emnist_split,
                case=args.emnist_case,
                download=args.download_emnist,
                limit_per_class=args.emnist_limit_per_class,
                orientation_fix=not args.no_emnist_orientation_fix,
            )
        )
        val_dataset = build_emnist_dataset(
            train=False,
            classes=classes,
            root=args.emnist_root,
            split=args.emnist_split,
            case=args.emnist_case,
            download=args.download_emnist,
            limit_per_class=None,
            orientation_fix=not args.no_emnist_orientation_fix,
        )
    else:
        val_dataset = SyntheticHandwritingDataset(
            classes=classes,
            samples_per_class=max(40, args.samples_per_class // 5),
            image_size=args.image_size,
            seed=args.seed + 12345,
            augment=True,
        )

    if not train_datasets:
        raise ValueError("No training dataset selected")
    train_dataset = train_datasets[0] if len(train_datasets) == 1 else ConcatDataset(train_datasets)

    user_count = 0
    if not args.no_user_data:
        user_dataset = StrokeJsonDataset(
            root=args.user_data,
            classes=classes,
            image_size=args.image_size,
            repeats=args.user_repeats,
            seed=args.seed + 777,
            augment=True,
        )
        user_count = len(user_dataset.files)
        if user_count:
            train_dataset = ConcatDataset([train_dataset, user_dataset])

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader, user_count


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, dtype=torch.float32)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, dtype=torch.float32)
            labels = labels.to(device, dtype=torch.long)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def main() -> None:
    args = parse_args()
    classes = tuple(args.classes.strip().upper())
    if not classes:
        raise ValueError("--classes must not be empty")

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    train_loader, val_loader, user_count = build_dataloaders(args, classes)

    model = HandwritingCNN(num_classes=len(classes), image_size=args.image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"Device: {device}")
    print(f"Classes: {''.join(classes)}")
    print(f"Data source: {args.data_source}")
    if args.data_source in {"emnist", "mixed"}:
        print(f"EMNIST root: {args.emnist_root}")
        print(f"EMNIST split: {args.emnist_split}")
        print(f"EMNIST case: {args.emnist_case}")
    print(f"Image size: {args.image_size}x{args.image_size}")
    print(f"Train batches: {len(train_loader)}, validation batches: {len(val_loader)}")
    print(f"User samples: {user_count}")
    print(f"Parameters: {count_parameters(model):,}")

    best_accuracy = 0.0
    history: list[dict[str, float | int]] = []
    best_state = model.state_dict()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_accuracy = evaluate(model, val_loader, criterion, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
        if val_accuracy >= best_accuracy:
            best_accuracy = val_accuracy
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.3f} "
            f"val_loss={val_loss:.4f} val_acc={val_accuracy:.3f}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": best_state,
        "classes": list(classes),
        "image_size": args.image_size,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "best_val_accuracy": best_accuracy,
        "history": history,
        "train_config": vars(args),
    }
    torch.save(checkpoint, args.output)
    print(f"Saved checkpoint: {args.output}")
    print(f"Best validation accuracy: {best_accuracy:.3f}")


if __name__ == "__main__":
    main()
