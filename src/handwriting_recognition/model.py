"""CNN model used by the handwritten character recognizer."""

from __future__ import annotations

import torch
from torch import nn


class HandwritingCNN(nn.Module):
    """Small CNN sized for 28x28 grayscale images and personal PC training."""

    def __init__(self, num_classes: int, image_size: int = 28) -> None:
        super().__init__()
        if image_size != 28:
            raise ValueError("HandwritingCNN currently expects 28x28 inputs")

        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.20),
            nn.Linear(96 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.15),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    """Count trainable parameters for reporting."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
