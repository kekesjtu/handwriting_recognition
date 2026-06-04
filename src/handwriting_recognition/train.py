"""Training entry point for uppercase-letter and digit recognizers."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from .config import (
    DEFAULT_DIGIT_CHECKPOINT,
    DEFAULT_DIGIT_CLASSES,
    DEFAULT_TASK,
    DEFAULT_UPPERLETTER_CHECKPOINT,
    DEFAULT_UPPERLETTER_CLASSES,
    EMNIST_DIR,
    IMAGE_SIZE,
    MNIST_DIR,
    USER_SAMPLE_DIR,
)
from .emnist_data import build_emnist_dataset
from .mnist_data import build_mnist_dataset
from .model import HandwritingCNN, count_parameters
from .user_data import StrokeJsonDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a handwritten uppercase-letter or digit recognizer.")
    parser.add_argument("--task", choices=("letters", "digits"), default=DEFAULT_TASK)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classes", type=str, default=None)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, cuda:0 ...")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)

    parser.add_argument("--emnist-root", type=Path, default=EMNIST_DIR)
    parser.add_argument(
        "--download-emnist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download EMNIST automatically when it is missing. Use --no-download-emnist for offline runs.",
    )
    parser.add_argument("--emnist-limit-per-class", type=int, default=None)
    parser.add_argument("--no-emnist-orientation-fix", action="store_true")

    parser.add_argument("--mnist-root", type=Path, default=MNIST_DIR)
    parser.add_argument(
        "--download-mnist",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download MNIST automatically when it is missing. Use --no-download-mnist for offline runs.",
    )
    parser.add_argument("--mnist-limit-per-class", type=int, default=None)

    parser.add_argument("--user-data", type=Path, default=USER_SAMPLE_DIR)
    parser.add_argument("--user-repeats", type=int, default=20)
    parser.add_argument("--no-user-data", action="store_true")
    return parser.parse_args()


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def resolve_task_defaults(args: argparse.Namespace) -> tuple[tuple[str, ...], Path, str]:
    if args.task == "digits":
        classes = tuple(args.classes.strip()) if args.classes else DEFAULT_DIGIT_CLASSES
        return classes, args.output or DEFAULT_DIGIT_CHECKPOINT, "mnist"

    classes = tuple(args.classes.strip().upper()) if args.classes else DEFAULT_UPPERLETTER_CLASSES
    return classes, args.output or DEFAULT_UPPERLETTER_CHECKPOINT, "emnist"


def build_upperletter_datasets(args: argparse.Namespace, classes: tuple[str, ...]) -> tuple[Dataset, Dataset]:
    train_dataset = build_emnist_dataset(
        train=True,
        classes=classes,
        root=args.emnist_root,
        download=args.download_emnist,
        limit_per_class=args.emnist_limit_per_class,
        orientation_fix=not args.no_emnist_orientation_fix,
    )
    val_dataset = build_emnist_dataset(
        train=False,
        classes=classes,
        root=args.emnist_root,
        download=args.download_emnist,
        limit_per_class=None,
        orientation_fix=not args.no_emnist_orientation_fix,
    )
    return train_dataset, val_dataset


def build_digit_datasets(args: argparse.Namespace, classes: tuple[str, ...]) -> tuple[Dataset, Dataset]:
    train_dataset = build_mnist_dataset(
        train=True,
        classes=classes,
        root=args.mnist_root,
        download=args.download_mnist,
        limit_per_class=args.mnist_limit_per_class,
    )
    val_dataset = build_mnist_dataset(
        train=False,
        classes=classes,
        root=args.mnist_root,
        download=args.download_mnist,
        limit_per_class=None,
    )
    return train_dataset, val_dataset


def build_dataloaders(
    args: argparse.Namespace,
    classes: tuple[str, ...],
) -> tuple[DataLoader, DataLoader, int]:
    if args.task == "digits":
        train_dataset, val_dataset = build_digit_datasets(args, classes)
    else:
        train_dataset, val_dataset = build_upperletter_datasets(args, classes)

    user_count = 0
    if not args.no_user_data:
        user_dataset = StrokeJsonDataset(
            root=args.user_data,
            classes=classes,
            image_size=args.image_size,
            repeats=args.user_repeats,
            seed=args.seed + 777,
            augment=False,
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
    classes, output, data_source = resolve_task_defaults(args)
    if not classes:
        raise ValueError("--classes must not be empty")

    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    train_loader, val_loader, user_count = build_dataloaders(args, classes)

    model = HandwritingCNN(num_classes=len(classes), image_size=args.image_size).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    print(f"Task: {args.task}")
    print(f"Device: {device}")
    print(f"Classes: {''.join(classes)}")
    print(f"Data source: {data_source}")
    if args.task == "letters":
        print(f"EMNIST root: {args.emnist_root}")
        print("EMNIST split: byclass")
        print("EMNIST case: uppercase-only")
    if args.task == "digits":
        print(f"MNIST root: {args.mnist_root}")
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

    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state": best_state,
        "classes": list(classes),
        "image_size": args.image_size,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "best_val_accuracy": best_accuracy,
        "history": history,
        "train_config": {**vars(args), "classes": "".join(classes), "output": output, "data_source": data_source},
    }
    torch.save(checkpoint, output)
    print(f"Saved checkpoint: {output}")
    print(f"Best validation accuracy: {best_accuracy:.3f}")


if __name__ == "__main__":
    main()

