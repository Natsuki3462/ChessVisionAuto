"""Template storage and real-time board recognition.

Matching runs in two stages, because the two cases have very different needs:

* **empty squares** are decided by raw pixel comparison — the square is a flat
  patch of the board colour, so this is exact (measured error ~0.2) and cheap;
* **squares with a piece** are decided by a silhouette feature that is cropped to
  the piece's own bounding box before being compared. That normalisation removes
  the two things raw comparison cannot tolerate: the piece sitting at a slightly
  different scale inside its square, and a board frame that is a pixel or two off.
  Piece *type* comes from the silhouette, *side* (white/black) from the piece's
  line/fill colour — keeping them apart is what makes line-art themes work, where
  both sides share a shape and differ only in ink colour.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from cnn import PieceCNN
from common import LABELS, PROFILES_DIR
from geometry import cell_rect

CELL_SIZE = 64
FEAT_SIZE = 48
PROFILE_VERSION = 2      # bump when the stored template layout changes

PIECE_LABELS = [label for label in LABELS if label != "."]
# Combined-score constants (see _score_pieces). Shape dominates; colour only has to
# separate the two sides, so it gets a small weight.
SHAPE_WEIGHT = 120.0
COLOR_WEIGHT = 0.2
SCORE_FULL = 60.0        # score at which absolute confidence reaches zero
INK_MIN = 0.06           # ink coverage above which an "empty" verdict is re-checked
# 快速评分用的格子：四角 + 四边 + 中间，边框格对「框偏大/偏小」最敏感，必须包含。
QUICK_CELLS = (
    (0, 0), (0, 3), (0, 7), (3, 0), (3, 7), (4, 1), (4, 4), (4, 6),
    (7, 0), (7, 3), (7, 7), (1, 4), (2, 2), (2, 5), (5, 2), (5, 5),
)


def _cell_array(img: Image.Image, roi: dict, row: int, col: int) -> np.ndarray:
    x, y, w, h = cell_rect(roi, row, col)
    crop = img.crop((x, y, x + w, y + h)).convert("RGB")
    return np.asarray(crop.resize((CELL_SIZE, CELL_SIZE), Image.Resampling.LANCZOS), dtype=np.float32)


def _corner_color(cell: np.ndarray) -> np.ndarray:
    corners = np.concatenate([
        cell[:8, :8].reshape(-1, 3), cell[:8, -8:].reshape(-1, 3),
        cell[-8:, :8].reshape(-1, 3), cell[-8:, -8:].reshape(-1, 3),
    ], axis=0)
    return np.median(corners, axis=0)


def _foreground_feature(cell: np.ndarray, size: int = FEAT_SIZE):
    """Return ``(rgb, mask)`` of the piece, both ``size`` x ``size``, or ``None``.

    The crop is taken around the piece's own bounding box, so the result no longer
    depends on where inside the square the piece is drawn or how large the app
    renders it — the two things that break raw pixel comparison on thin-line art.
    """
    bg = _corner_color(cell)
    mask = np.linalg.norm(cell - bg, axis=2) > 35
    if mask.sum() < CELL_SIZE * CELL_SIZE * 0.02:
        return None
    ys, xs = np.where(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    # Pad the box by a pixel so the silhouette is not clipped to its extremes.
    y0, x0 = max(0, y0 - 1), max(0, x0 - 1)
    y1, x1 = min(CELL_SIZE, y1 + 1), min(CELL_SIZE, x1 + 1)
    crop = cell[y0:y1, x0:x1]
    cmask = mask[y0:y1, x0:x1].astype(np.uint8) * 255
    rgb = np.asarray(
        Image.fromarray(crop.astype(np.uint8)).resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    m = np.asarray(
        Image.fromarray(cmask).resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float32,
    ) / 255.0
    return rgb, m


def _pack_feature(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.concatenate([rgb, mask[..., None]], axis=2)


def _unpack_feature(feature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return feature[..., :3], feature[..., 3]


def _build_arrays(source_image: Image.Image, roi: dict, labels_grid: list[list[str]]) -> dict:
    buckets: dict[tuple[str, int], list[np.ndarray]] = {}
    feat_buckets: dict[str, list[np.ndarray]] = {}
    for row in range(8):
        for col in range(8):
            label = labels_grid[row][col]
            if label not in LABELS:
                raise ValueError(f"invalid label at {row},{col}: {label}")
            cell = _cell_array(source_image, roi, row, col)
            color = (row + col) % 2
            buckets.setdefault((label, color), []).append(cell)
            if label != ".":
                feature = _foreground_feature(cell)
                if feature is not None:
                    feat_buckets.setdefault(label, []).append(_pack_feature(*feature))
    arrays: dict[str, np.ndarray] = {"version": np.asarray(PROFILE_VERSION, dtype=np.int32)}
    for (label, color), imgs in buckets.items():
        tpl = np.stack(imgs).mean(axis=0)
        arrays[f"raw_{label}_{color}"] = tpl.astype(np.uint8)
        arrays[f"bg_{label}_{color}"] = _corner_color(tpl).astype(np.float32)
    # A king/queen starts on only one square colour, but can move to the other.
    # Synthesize the missing parity template by pasting the piece onto the other
    # square's background colour.
    for label in LABELS:
        if label == ".":
            continue
        for color in (0, 1):
            if f"raw_{label}_{color}" in arrays:
                continue
            other = 1 - color
            src = buckets.get((label, other))
            if not src:
                continue
            tpl = np.stack(src).mean(axis=0)
            src_bg = _corner_color(tpl)
            mask = np.linalg.norm(tpl - src_bg, axis=2) > 35
            empty = buckets.get((".", color))
            if empty:
                bg_to = _corner_color(np.stack(empty).mean(axis=0))
            else:
                cand = [v for (lab, c), v in buckets.items() if c == color]
                bg_to = _corner_color(np.stack(cand[0]).mean(axis=0))
            new_tpl = tpl.copy()
            new_tpl[~mask] = bg_to
            arrays[f"raw_{label}_{color}"] = new_tpl.astype(np.uint8)
            arrays[f"bg_{label}_{color}"] = bg_to.astype(np.float32)

    for label, feats in feat_buckets.items():
        # Take the fullest sample rather than the mean: averaging several cells of
        # a thin-line piece blurs the strokes (each cell lands on a slightly
        # different sub-pixel offset) and the template stops matching any of them.
        arrays[f"feat_{label}"] = max(feats, key=lambda f: float(f[..., 3].sum())).astype(np.float32)
    return arrays


def save_profile(name: str, source_image: Image.Image, roi: dict, labels_grid: list[list[str]], orientation: str) -> Path:
    """Create a self-contained style profile from a confirmed calibration grid."""
    safe = "".join(c for c in name if c.isalnum() or c in "-_") or "default"
    folder = PROFILES_DIR / safe
    folder.mkdir(parents=True, exist_ok=True)

    arrays = _build_arrays(source_image, roi, labels_grid)
    np.savez_compressed(folder / "templates.npz", **arrays)
    meta = {
        "name": safe,
        "orientation": orientation,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "labels_grid": labels_grid,
        "source_roi": roi,
    }
    (folder / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    source_image.save(folder / "source.png")
    return folder


class BoardRecognizer:
    def __init__(self, profile_dir: str | Path, use_cnn: bool = True):
        self.folder = Path(profile_dir)
        if not (self.folder / "meta.json").is_file() or not (self.folder / "templates.npz").is_file():
            raise FileNotFoundError(f"incomplete profile: {self.folder}")
        self.meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        self.orientation = self.meta["orientation"]
        # 样式目录里若有训练好的小模型，就走 CNN 分类；没有就还是模板匹配。
        self.cnn = PieceCNN.load(self.folder) if use_cnn else None

        npz = np.load(self.folder / "templates.npz")
        arrays = {key: npz[key] for key in npz.files}
        npz.close()

        # Rebuild only when the stored layout is out of date. Rebuilding
        # unconditionally used to throw away any template that had been edited or
        # generated offline, which made debugging impossible.
        stored = int(arrays["version"]) if "version" in arrays else 0
        needs_feats = not any(key.startswith("feat_") for key in arrays)
        if stored != PROFILE_VERSION or needs_feats:
            if (self.folder / "source.png").is_file():
                source = Image.open(self.folder / "source.png").convert("RGB")
                arrays = _build_arrays(source, self.meta["source_roi"], self.meta["labels_grid"])
                np.savez_compressed(self.folder / "templates.npz", **arrays)
            elif needs_feats:
                raise FileNotFoundError(f"profile has no usable templates: {self.folder}")

        self.templates: dict[tuple[str, int], np.ndarray] = {}
        self.bgs: dict[tuple[str, int], np.ndarray] = {}
        self.feats: dict[str, np.ndarray] = {}
        for key, arr in arrays.items():
            if key.startswith("raw_"):
                _, label, color = key.split("_")
                self.templates[(label, int(color))] = arr.astype(np.float32)
            elif key.startswith("bg_"):
                _, label, color = key.split("_")
                self.bgs[(label, int(color))] = arr.astype(np.float32)
            elif key.startswith("feat_"):
                self.feats[key[5:]] = arr.astype(np.float32)
        # One stacked array per parity so a cell is matched against every label in a
        # single vectorised operation instead of a Python loop per template.
        self.stack: dict[int, np.ndarray] = {}
        self.stack_bg: dict[int, np.ndarray] = {}
        self.stack_labels: dict[int, list[str]] = {}
        for parity in (0, 1):
            labels = [label for label in LABELS if (label, parity) in self.templates]
            if not labels:
                continue
            self.stack_labels[parity] = labels
            self.stack[parity] = np.stack([self.templates[(label, parity)] for label in labels])
            self.stack_bg[parity] = np.stack(
                [self.bgs.get((label, parity), np.zeros(3, np.float32)) for label in labels]
            )
        # Feature templates for the piece path: (labels, rgb, mask).
        piece_labels = [label for label in PIECE_LABELS if label in self.feats]
        self.piece_labels = piece_labels
        if piece_labels:
            packed = np.stack([self.feats[label] for label in piece_labels])
            self.piece_rgb = packed[..., :3]
            self.piece_mask = packed[..., 3]
        else:
            self.piece_rgb = np.zeros((0, FEAT_SIZE, FEAT_SIZE, 3), np.float32)
            self.piece_mask = np.zeros((0, FEAT_SIZE, FEAT_SIZE), np.float32)

    def _score_pieces(self, rgb: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[str]]:
        """Combined silhouette + colour score for every piece label (lower is better)."""
        if not self.piece_labels:
            return np.zeros(0, np.float32), []
        # Silhouette agreement: 1 - IoU, so shape differences dominate the score.
        inter = np.minimum(mask[None], self.piece_mask).sum(axis=(1, 2))
        union = np.maximum(mask[None], self.piece_mask).sum(axis=(1, 2))
        iou = inter / np.maximum(union, 1e-6)
        shape = (1.0 - iou) * SHAPE_WEIGHT
        # Colour agreement under the union, which is what separates the two sides.
        weight = np.maximum(mask[None], self.piece_mask)[..., None]
        weight_sum = np.maximum(weight.sum(axis=(1, 2, 3)), 1e-6)
        colour = (weight * np.abs(rgb[None] - self.piece_rgb)).sum(axis=(1, 2, 3)) / weight_sum
        return shape + colour * COLOR_WEIGHT, self.piece_labels

    def _raw_scores(self, cell: np.ndarray, color: int) -> tuple[np.ndarray, list[str]]:
        """Raw pixel error against every piece template of this square colour."""
        cell_bg = _corner_color(cell)
        is_bg = np.linalg.norm(cell - cell_bg, axis=2) < 35
        keep = (~is_bg)[..., None].astype(np.float32)
        labels = [label for label in self.stack_labels.get(color, []) if label != "."]
        if not labels:
            return np.zeros(0, np.float32), []
        stack = np.stack([self.templates[(label, color)] for label in labels])
        bgs = np.stack([self.bgs.get((label, color), cell_bg) for label in labels])
        adjusted = cell[None] * keep[None] + bgs[:, None, None, :] * (1.0 - keep)[None]
        return np.abs(adjusted - stack).mean(axis=(1, 2, 3)), labels

    @property
    def engine_name(self) -> str:
        return "CNN 模型" if self.cnn is not None else "模板匹配"

    def _cell_uint8(self, img: Image.Image, roi: dict, row: int, col: int) -> np.ndarray:
        x, y, w, h = cell_rect(roi, row, col)
        crop = img.crop((x, y, x + w, y + h)).convert("RGB")
        return np.asarray(crop.resize((CELL_SIZE, CELL_SIZE), Image.Resampling.LANCZOS),
                          dtype=np.uint8)

    def _recognize_cnn(self, img: Image.Image, local: dict
                       ) -> tuple[list[list[str]], list[list[float]]]:
        cells = [self._cell_uint8(img, local, row, col)
                 for row in range(8) for col in range(8)]
        labels, conf = self.cnn.predict(cells)
        grid = [labels[row * 8:(row + 1) * 8] for row in range(8)]
        scores = [conf[row * 8:(row + 1) * 8] for row in range(8)]
        return grid, [[round(v, 3) for v in row] for row in scores]

    def _cell_confidence(self, cell: np.ndarray, color: int) -> tuple[str, float]:
        """Match one cell against every template of its square colour."""
        cell_bg = _corner_color(cell)
        is_bg = np.linalg.norm(cell - cell_bg, axis=2) < 35
        # Replace the live background with each template's background so
        # check/last-move highlights do not change the piece comparison.
        keep = (~is_bg)[..., None].astype(np.float32)
        adjusted = cell[None] * keep[None] + self.stack_bg[color][:, None, None, :] * (1.0 - keep)[None]
        diffs = np.abs(adjusted - self.stack[color]).mean(axis=(1, 2, 3))
        order = np.argsort(diffs)
        best = float(diffs[order[0]])
        label = self.stack_labels[color][int(order[0])]
        second = float(diffs[order[1]]) if len(order) > 1 else best
        abs_conf = max(0.0, 1.0 - best / 80.0)
        margin = (second - best) / max(second, 1e-6)
        confidence = 0.4 * abs_conf + 0.6 * margin
        # A small piece (a pawn, a thin glyph) covers little ink, and the
        # empty template can win on it — measured: every pawn read as an
        # empty square. When the raw matcher says "empty" but the square
        # clearly has ink, let the silhouette path decide instead.
        if label == "." and float((~is_bg).mean()) > INK_MIN:
            feature = _foreground_feature(cell)
            if feature is not None:
                scores, piece_labels = self._score_pieces(*feature)
                if len(piece_labels):
                    pick = int(np.argmin(scores))
                    label = piece_labels[pick]
                    second_s = float(np.sort(scores)[1]) if len(scores) > 1 else float(scores[pick])
                    abs_conf = max(0.0, 1.0 - float(scores[pick]) / SCORE_FULL)
                    margin = (second_s - float(scores[pick])) / max(second_s, 1e-6)
                    confidence = 0.4 * abs_conf + 0.6 * margin
        return label, confidence

    def quick_score(self, img: Image.Image, threshold: float = 0.62) -> float:
        """Template-based frame quality on 16 cells (used to align the frame).

        Used to search for the frame the style likes: a full 64-cell pass costs
        ~20 ms and a frame search needs hundreds of evaluations.
        """
        local = {"x": 0, "y": 0, "w": img.width, "h": img.height}
        # Deliberately the *template* metric even when a CNN is loaded: the CNN is
        # trained on one rendering and saturates at p=1.0, so it cannot rank frames.
        # Templates always exist (built at calibration), so they stay the referee.
        total = 0.0
        low = 0
        for row, col in QUICK_CELLS:
            _label, confidence = self._cell_confidence(
                _cell_array(img, local, row, col), (row + col) % 2)
            total += confidence
            if confidence < threshold:
                low += 1
        return -10.0 * low + total / len(QUICK_CELLS)

    def recognize(self, img: Image.Image, roi: dict | None = None) -> tuple[list[list[str]], list[list[float]]]:
        """Recognize an image already cropped to the board region; roi is ignored.

        Raw pixel comparison per (label, square parity) is the matcher. Measured on
        styles that match the live rendering it is exact — 0 misreads, and it keeps
        that up to a 3 px frame error. The silhouette path in ``_score_pieces`` is
        kept for diagnostics but is **not** used here: on a style whose piece
        rendering differs it only gets down to ~8 misreads while it costs 10 on a
        style that raw matching handles perfectly, so switching between them is a
        net loss.
        """
        local = {"x": 0, "y": 0, "w": img.width, "h": img.height}
        if self.cnn is not None:
            return self._recognize_cnn(img, local)
        grid: list[list[str]] = []
        conf: list[list[float]] = []
        for row in range(8):
            g_row: list[str] = []
            c_row: list[float] = []
            for col in range(8):
                label, confidence = self._cell_confidence(
                    _cell_array(img, local, row, col), (row + col) % 2)
                g_row.append(label)
                c_row.append(round(confidence, 3))
            grid.append(g_row)
            conf.append(c_row)
        return grid, conf
