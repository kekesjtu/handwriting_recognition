"""Project-wide constants."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

IMAGE_SIZE = 28
CANVAS_SIZE = 420
DEFAULT_CLASSES = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DEFAULT_DATA_SOURCE = "mixed"
DEFAULT_EMNIST_SPLIT = "byclass"
DEFAULT_EMNIST_CASE = "uppercase"

MODEL_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
USER_SAMPLE_DIR = DATA_DIR / "user_samples"
EMNIST_DIR = DATA_DIR / "emnist"
DEFAULT_CHECKPOINT = MODEL_DIR / "handwriting_cnn.pt"
