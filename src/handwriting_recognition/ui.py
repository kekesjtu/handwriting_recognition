"""Tkinter mouse-writing UI."""

from __future__ import annotations

import argparse
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from .config import (
    CANVAS_SIZE,
    DEFAULT_DIGIT_CHECKPOINT,
    DEFAULT_DIGIT_CLASSES,
    DEFAULT_UPPERLETTER_CHECKPOINT,
    DEFAULT_UPPERLETTER_CLASSES,
    USER_SAMPLE_DIR,
)
from .inference import Recognizer
from .sample_io import save_sample
from .strokes import Stroke, Strokes, normalize_canvas_point, prune_close_points

TASK_LABELS = {"letters": "大写字母", "digits": "数字"}
TASK_BY_LABEL = {label: task for task, label in TASK_LABELS.items()}


class HandwritingApp:
    """Desktop UI for drawing, predicting and saving handwritten samples."""

    def __init__(
        self,
        root: tk.Tk,
        letter_checkpoint: Path,
        digit_checkpoint: Path,
        sample_dir: Path,
        device: str = "auto",
    ) -> None:
        self.root = root
        self.checkpoints = {"letters": letter_checkpoint, "digits": digit_checkpoint}
        self.sample_dir = sample_dir
        self.device = device
        self.canvas_size = CANVAS_SIZE
        self.strokes: Strokes = []
        self.current_stroke: Stroke = []
        self.last_pixel: tuple[int, int] | None = None

        self.root.title("Handwriting Recognition")
        self.root.geometry("900x540")
        self.root.minsize(800, 520)

        self.current_task = "letters"
        self.recognizers: dict[str, Recognizer | None] = {}
        self.recognizer: Recognizer | None = None
        self.classes: tuple[str, ...] = tuple()
        self._load_model(self.current_task)
        self._build_layout()

    def _default_classes(self, task: str) -> tuple[str, ...]:
        return DEFAULT_DIGIT_CLASSES if task == "digits" else DEFAULT_UPPERLETTER_CLASSES

    def _load_model(self, task: str) -> None:
        if task not in self.recognizers:
            checkpoint = self.checkpoints[task]
            self.recognizers[task] = Recognizer(checkpoint, device=self.device) if checkpoint.exists() else None
        self.recognizer = self.recognizers[task]
        self.classes = self.recognizer.classes if self.recognizer is not None else self._default_classes(task)

    def _build_layout(self) -> None:
        self.root.columnconfigure(0, weight=0)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)

        canvas_frame = ttk.Frame(self.root, padding=18)
        canvas_frame.grid(row=0, column=0, sticky="nsew")
        canvas_frame.rowconfigure(0, weight=1)
        canvas_frame.columnconfigure(0, weight=1)

        self.canvas = tk.Canvas(
            canvas_frame,
            width=self.canvas_size,
            height=self.canvas_size,
            background="#111217",
            highlightthickness=1,
            highlightbackground="#6b7280",
            cursor="crosshair",
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>", self._on_press)
        self.canvas.bind("<B1-Motion>", self._on_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_release)

        panel = ttk.Frame(self.root, padding=(6, 18, 18, 18))
        panel.grid(row=0, column=1, sticky="nsew")
        panel.columnconfigure(0, weight=1)

        self.task_var = tk.StringVar(value=TASK_LABELS[self.current_task])
        self.prediction_var = tk.StringVar(value="-")
        self.confidence_var = tk.StringVar(value="0.0%")
        self.status_var = tk.StringVar(value=self._initial_status())
        self.label_var = tk.StringVar()
        self.label_options = self.classes

        mode_row = ttk.Frame(panel)
        mode_row.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        mode_row.columnconfigure(1, weight=1)
        ttk.Label(mode_row, text="识别模式").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.task_combo = ttk.Combobox(
            mode_row,
            textvariable=self.task_var,
            values=tuple(TASK_BY_LABEL),
            state="readonly",
            width=12,
        )
        self.task_combo.grid(row=0, column=1, sticky="ew")
        self.task_combo.bind("<<ComboboxSelected>>", self._on_task_change)

        ttk.Label(panel, textvariable=self.prediction_var, font=("Segoe UI", 72, "bold")).grid(row=1, column=0, sticky="w")
        ttk.Label(panel, textvariable=self.confidence_var, font=("Segoe UI", 14)).grid(row=2, column=0, sticky="w", pady=(0, 18))

        self.result_box = tk.Listbox(panel, height=8, font=("Consolas", 13), activestyle="none")
        self.result_box.grid(row=3, column=0, sticky="nsew", pady=(0, 16))

        button_row = ttk.Frame(panel)
        button_row.grid(row=4, column=0, sticky="ew", pady=(0, 12))
        button_row.columnconfigure((0, 1), weight=1)
        ttk.Button(button_row, text="识别", command=self.recognize).grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(button_row, text="清空", command=self.clear).grid(row=0, column=1, sticky="ew", padx=(6, 0))

        sample_row = ttk.Frame(panel)
        sample_row.grid(row=5, column=0, sticky="ew", pady=(0, 10))
        sample_row.columnconfigure(1, weight=1)
        ttk.Label(sample_row, text="标签").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.label_combo = ttk.Combobox(
            sample_row,
            textvariable=self.label_var,
            values=self.label_options,
            state="readonly",
            width=8,
        )
        self.label_combo.grid(row=0, column=1, sticky="ew", padx=(0, 8))
        ttk.Button(sample_row, text="保存样本", command=self.save_current_sample).grid(row=0, column=2, sticky="e")

        ttk.Label(panel, textvariable=self.status_var, wraplength=350, foreground="#4b5563").grid(row=6, column=0, sticky="ew")

        self.root.bind("<Return>", lambda _event: self.recognize())
        self.root.bind("<Escape>", lambda _event: self.clear())

    def _initial_status(self) -> str:
        checkpoint = self.checkpoints[self.current_task]
        if self.recognizer is None:
            return f"未找到{TASK_LABELS[self.current_task]}模型: {checkpoint}"
        return f"{TASK_LABELS[self.current_task]}模型已加载: {checkpoint}"

    def _on_task_change(self, _event: tk.Event) -> None:
        selected_label = self.task_var.get()
        self.current_task = TASK_BY_LABEL[selected_label]
        self._load_model(self.current_task)
        self.label_options = self.classes
        self.label_var.set("")
        self.label_combo.configure(values=self.label_options)
        self.clear()

    def _on_press(self, event: tk.Event) -> None:
        point = normalize_canvas_point(event.x, event.y, self.canvas_size, self.canvas_size)
        self.current_stroke = [point]
        self.last_pixel = (event.x, event.y)

    def _on_drag(self, event: tk.Event) -> None:
        if self.last_pixel is None:
            return
        x = max(0, min(self.canvas_size, int(event.x)))
        y = max(0, min(self.canvas_size, int(event.y)))
        last_x, last_y = self.last_pixel
        self.canvas.create_line(last_x, last_y, x, y, fill="#ffffff", width=22, capstyle=tk.ROUND, smooth=True)
        self.last_pixel = (x, y)
        self.current_stroke.append(normalize_canvas_point(x, y, self.canvas_size, self.canvas_size))

    def _on_release(self, _event: tk.Event) -> None:
        stroke = prune_close_points(self.current_stroke)
        if stroke:
            self.strokes.append(stroke)
        self.current_stroke = []
        self.last_pixel = None
        self.recognize()

    def recognize(self) -> None:
        if not self.strokes:
            self.status_var.set("画布为空")
            return
        if self.recognizer is None:
            task_arg = "digits" if self.current_task == "digits" else "letters"
            self.status_var.set(f"未找到模型，请先训练: python train.py --task {task_arg}")
            return

        predictions = self.recognizer.predict_strokes(self.strokes, top_k=6)
        self.result_box.delete(0, tk.END)
        for item in predictions:
            label = str(item["label"])
            probability = float(item["probability"])
            self.result_box.insert(tk.END, f"{label:>2}   {probability * 100:6.2f}%")

        best = predictions[0]
        self.prediction_var.set(str(best["label"]))
        self.confidence_var.set(f"{float(best['probability']) * 100:.2f}%")
        self.status_var.set("识别完成")

    def clear(self) -> None:
        self.canvas.delete("all")
        self.strokes.clear()
        self.current_stroke = []
        self.last_pixel = None
        self.prediction_var.set("-")
        self.confidence_var.set("0.0%")
        self.result_box.delete(0, tk.END)
        self.status_var.set(self._initial_status())

    def save_current_sample(self) -> None:
        label = self.label_var.get().strip().upper()
        if not label:
            messagebox.showwarning("缺少标签", "请先从标签下拉框选择真实字符。")
            return
        if label not in self.label_options:
            messagebox.showwarning("标签不在类别中", f"当前类别不包含: {label}")
            return
        if not self.strokes:
            messagebox.showwarning("画布为空", "请先书写一个字符。")
            return

        path = save_sample(label, self.strokes, self.sample_dir)
        self.status_var.set(f"样本已保存: {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the handwriting recognition UI.")
    parser.add_argument("--letter-checkpoint", type=Path, default=DEFAULT_UPPERLETTER_CHECKPOINT)
    parser.add_argument("--digit-checkpoint", type=Path, default=DEFAULT_DIGIT_CHECKPOINT)
    parser.add_argument("--sample-dir", type=Path, default=USER_SAMPLE_DIR)
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = tk.Tk()
    HandwritingApp(
        root,
        letter_checkpoint=args.letter_checkpoint,
        digit_checkpoint=args.digit_checkpoint,
        sample_dir=args.sample_dir,
        device=args.device,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
