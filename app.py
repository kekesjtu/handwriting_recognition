"""Convenience wrapper for `python app.py`."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from handwriting_recognition.ui import main


if __name__ == "__main__":
    main()
