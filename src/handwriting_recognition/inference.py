"""Checkpoint loading and prediction API."""

from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from .config import DEFAULT_CHECKPOINT, IMAGE_SIZE
from .model import HandwritingCNN
from .render import render_strokes
from .strokes import Strokes


class Recognizer:
    """High-level recognizer used by scripts and the UI."""

    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str = "auto") -> None:
        self.checkpoint = Path(checkpoint)
        self.device = self._resolve_device(device)
        payload = torch.load(self.checkpoint, map_location=self.device, weights_only=False)

        self.classes = tuple(payload.get("classes", []))
        self.image_size = int(payload.get("image_size", IMAGE_SIZE))
        if not self.classes:
            raise ValueError(f"Checkpoint {self.checkpoint} does not contain class metadata")

        self.model = HandwritingCNN(num_classes=len(self.classes), image_size=self.image_size).to(self.device)
        self.model.load_state_dict(payload["model_state"])
        self.model.eval()

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def predict_tensor(self, image: torch.Tensor, top_k: int = 5) -> list[dict[str, float | str]]:
        """Predict from a [1, H, W] or [H, W] tensor."""
        if image.dim() == 2:
            image = image.unsqueeze(0)
        if image.dim() == 3:
            image = image.unsqueeze(0)

        with torch.no_grad():
            logits = self.model(image.to(self.device, dtype=torch.float32))
            probabilities = F.softmax(logits, dim=1)[0]
            values, indices = torch.topk(probabilities, k=min(top_k, len(self.classes)))

        return [
            {"label": self.classes[index.item()], "probability": float(value.item())}
            for value, index in zip(values, indices)
        ]

    def predict_strokes(self, strokes: Strokes, top_k: int = 5) -> list[dict[str, float | str]]:
        """Rasterize normalized strokes and return top-k predictions."""
        image = render_strokes(strokes, image_size=self.image_size, thickness=0.047, normalize=True)
        return self.predict_tensor(image, top_k=top_k)


def require_checkpoint(path: Path = DEFAULT_CHECKPOINT) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {path}. Run `python train.py --output {path}` first."
        )
