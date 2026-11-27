"""Per-style cell classifier inference (ONNX via cv2.dnn — no torch at runtime).

A style may carry `model.onnx` + `model.json` produced by `trainer/train_cnn.py`.
When present, cell classification goes through the CNN instead of raw template
matching; the template path stays as the fallback, so a style without a model
behaves exactly as before.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class PieceCNN:
    """Small 13-class CNN: 12 pieces + empty square."""

    def __init__(self, net, classes: list[str], temperature: float, size: int):
        self.net = net
        self.classes = classes
        self.temperature = max(1e-3, float(temperature))
        self.size = size

    # ------------------------------------------------------------------ loading

    @classmethod
    def load(cls, folder: str | Path) -> "PieceCNN | None":
        folder = Path(folder)
        model_path = folder / "model.onnx"
        meta_path = folder / "model.json"
        if not model_path.is_file() or not meta_path.is_file():
            return None
        try:
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            classes = list(info["classes"])
            if len(classes) < 2:
                return None
            net = cv2.dnn.readNetFromONNX(str(model_path))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        except Exception:                                  # noqa: BLE001
            # A corrupt/unsupported model must never break recognition — the
            # template path still works.
            return None
        return cls(net, classes, float(info.get("temperature", 1.0)),
                   int(info.get("input", 64)))

    # ---------------------------------------------------------------- inference

    def predict(self, cells: list[np.ndarray]) -> tuple[list[str], list[float]]:
        """Classify cells (HxWx3 uint8, RGB). Returns (labels, confidences)."""
        if not cells:
            return [], []
        blob = cv2.dnn.blobFromImages(
            cells, 1.0 / 255.0, (self.size, self.size), swapRB=False, crop=False)
        self.net.setInput(blob)
        logits = np.asarray(self.net.forward(), dtype=np.float32)
        if logits.ndim == 1:
            logits = logits[None, :]
        scaled = logits / self.temperature
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)
        order = probs.argmax(axis=1)
        labels = [self.classes[int(i)] for i in order]
        conf = [float(probs[n, int(i)]) for n, i in enumerate(order)]
        return labels, conf
