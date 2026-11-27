"""Train a per-style 13-class CNN that classifies one board cell.

Runs **outside** the app, in its own venv (see trainer/install.bat), so the app
never depends on torch. Usage:

    trainer/.venv/Scripts/python.exe trainer/train_cnn.py profiles/3

Output on stdout (read by the app):

    PROGRESS 0.35
    VAL 0.99
    DONE
    ... plus human readable lines that start with '#'

What it does, in order:
  1. read `source.png` + `meta.json` (the 64 labels are the ground truth)
  2. cut every piece out with a corner-colour mask, keep the empty cells as
     background plates
  3. synthesise samples: paste each piece onto empty plates of the same square
     colour at random sub-pixel offsets / scales, sometimes on a highlighted plate
  4. train the small CNN with on-the-fly augmentation
  5. hold one real cell per class out of training and measure accuracy on it
  6. fit a temperature so the existing 0.62 confidence threshold keeps its meaning
  7. export `model.onnx` + `model.json` next to the profile
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

CELL = 64
INK_THRESHOLD = 35.0          # same as the app's background mask
HIGHLIGHTS = (
    (1.00, 0.93, 0.55),       # last move / check (yellow)
    (0.72, 1.00, 0.78),       # legal-move dots (green)
    (0.80, 0.88, 1.00),       # selection (blue)
)


def log(msg: str) -> None:
    print(f"# {msg}", flush=True)


def progress(value: float) -> None:
    print(f"PROGRESS {max(0.0, min(1.0, value)):.3f}", flush=True)


# --------------------------------------------------------------------- geometry

def cell_box(roi: dict, row: int, col: int) -> tuple[int, int, int, int]:
    cw, ch = roi["w"] / 8.0, roi["h"] / 8.0
    x = int(round(roi["x"] + col * cw))
    y = int(round(roi["y"] + row * ch))
    w = int(round(roi["x"] + (col + 1) * cw)) - x
    h = int(round(roi["y"] + (row + 1) * ch)) - y
    return x, y, max(1, w), max(1, h)


def crop_cell(img: Image.Image, roi: dict, row: int, col: int) -> Image.Image:
    x, y, w, h = cell_box(roi, row, col)
    return img.crop((x, y, x + w, y + h))


def to_cell64(crop: Image.Image) -> np.ndarray:
    """Must match the app's `_cell_array` (LANCZOS to 64x64)."""
    return np.asarray(crop.resize((CELL, CELL), Image.Resampling.LANCZOS), dtype=np.uint8)


def corner_color(arr: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    k = max(2, min(h, w) // 8)
    patches = [arr[:k, :k], arr[:k, -k:], arr[-k:, :k], arr[-k:, -k:]]
    return np.median(np.concatenate([p.reshape(-1, 3) for p in patches]), axis=0)


# ------------------------------------------------------------------- synthesis

def tint(plate: np.ndarray, rng: random.Random) -> np.ndarray:
    factor = np.asarray(rng.choice(HIGHLIGHTS), dtype=np.float32)
    strength = rng.uniform(0.45, 0.9)
    mixed = plate.astype(np.float32) * (1.0 - strength + strength * factor)
    return np.clip(mixed, 0, 255).astype(np.uint8)


def compose(plate: np.ndarray, sprite: tuple[np.ndarray, np.ndarray],
            rng: random.Random, scale: float, dx: int, dy: int) -> np.ndarray:
    rgb, mask = sprite
    out = plate.astype(np.float32).copy()
    h, w = out.shape[:2]
    if abs(scale - 1.0) > 1e-3:
        nh, nw = max(8, int(round(h * scale))), max(8, int(round(w * scale)))
        rgb = np.asarray(Image.fromarray(rgb).resize((nw, nh), Image.Resampling.LANCZOS))
        mask = np.asarray(
            Image.fromarray((mask * 255).astype(np.uint8)).resize(
                (nw, nh), Image.Resampling.BILINEAR)) > 127
    sh, sw = rgb.shape[:2]
    y0 = (h - sh) // 2 + dy
    x0 = (w - sw) // 2 + dx
    sy0, sx0 = max(0, -y0), max(0, -x0)
    sy1, sx1 = min(sh, h - y0), min(sw, w - x0)
    if sy1 <= sy0 or sx1 <= sx0:
        return out.astype(np.uint8)
    dst = out[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1]
    src = rgb[sy0:sy1, sx0:sx1]
    m = mask[sy0:sy1, sx0:sx1]
    dst[m] = src[m].astype(np.float32)
    out[y0 + sy0:y0 + sy1, x0 + sx0:x0 + sx1] = dst
    return np.clip(out, 0, 255).astype(np.uint8)


def random_affine(cell: np.ndarray, rng: random.Random) -> np.ndarray:
    """Rotate ±1.5°, scale ±3 %, shift ±2 px — the errors a live frame really has."""
    if rng.random() < 0.35:
        return cell
    angle = math.radians(rng.uniform(-1.5, 1.5))
    scale = rng.uniform(0.97, 1.03)
    tx = rng.uniform(-2.0, 2.0)
    ty = rng.uniform(-2.0, 2.0)
    c, s = math.cos(angle) / scale, math.sin(angle) / scale
    half = CELL / 2.0
    # PIL's AFFINE maps output -> input, so invert rotation and translation.
    a, b = c, s
    d, e = -s, c
    cx = half - (a * half + b * half) - (a * tx + b * ty)
    cy = half - (d * half + e * half) - (d * tx + e * ty)
    img = Image.fromarray(cell)
    return np.asarray(img.transform((CELL, CELL), Image.AFFINE, (a, b, cx, d, e, cy),
                                    resample=Image.Resampling.BILINEAR), dtype=np.uint8)


def augment(cell: np.ndarray, rng: random.Random) -> np.ndarray:
    out = random_affine(cell, rng)
    img = Image.fromarray(out)
    if rng.random() < 0.5:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.1))
    if rng.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.9)))
    elif rng.random() < 0.15:
        img = img.filter(ImageFilter.SHARPEN)
    if rng.random() < 0.2:
        img = img.filter(ImageFilter.MaxFilter(3))       # 描边变粗
    elif rng.random() < 0.15:
        img = img.filter(ImageFilter.MinFilter(3))       # 描边变细
    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.25:
        arr += np.random.normal(0.0, rng.uniform(1.5, 4.0), arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def build_pool(img: Image.Image, roi: dict, labels: list[list[str]]):
    sprites: list[tuple[str, int, np.ndarray, np.ndarray]] = []
    plates: dict[int, list[np.ndarray]] = {0: [], 1: []}
    real: list[tuple[np.ndarray, str]] = []
    for row in range(8):
        for col in range(8):
            crop = crop_cell(img, roi, row, col)
            arr = np.asarray(crop, dtype=np.uint8)
            parity = (row + col) % 2
            label = labels[row][col]
            real.append((to_cell64(crop), label))
            if label == ".":
                plates[parity].append(arr)
                continue
            bg = corner_color(arr)
            mask = np.linalg.norm(arr.astype(np.float32) - bg, axis=2) > INK_THRESHOLD
            if mask.sum() < 20:
                plates[parity].append(arr)
                continue
            sprites.append((label, parity, arr, mask))
    return sprites, plates, real


def build_dataset(sprites, plates, real, rng: random.Random, per_sprite: int):
    samples: list[tuple[np.ndarray, str]] = []
    for label, parity, rgb, mask in sprites:
        pool = plates[parity] or plates[1 - parity] or [rgb * 0]
        for _ in range(per_sprite):
            plate = pool[rng.randrange(len(pool))]
            if rng.random() < 0.18:
                plate = tint(plate, rng)
            dx = rng.randint(-3, 3)
            dy = rng.randint(-3, 3)
            composed = compose(plate, (rgb, mask), rng, rng.uniform(0.92, 1.08), dx, dy)
            samples.append((to_cell64(Image.fromarray(composed)), label))
    for parity, plist in plates.items():
        for plate in plist:
            for _ in range(max(4, per_sprite // 3)):
                variant = tint(plate, rng) if rng.random() < 0.18 else plate
                samples.append((to_cell64(Image.fromarray(variant)), "."))
    samples.extend(real)
    return samples


# ----------------------------------------------------------------------- model

def build_model(n_classes: int):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
            )
            self.head = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.25), nn.Linear(64 * 8 * 8, n_classes))

        def forward(self, x):
            return self.head(self.features(x))

    return Net()


def hold_out(real: list[tuple[np.ndarray, str]], rng: random.Random):
    """One real cell per class stays out of training, to measure honestly."""
    by_class: dict[str, list[int]] = {}
    for index, (_cell, label) in enumerate(real):
        by_class.setdefault(label, []).append(index)
    picked: list[int] = []
    for label, indices in by_class.items():
        if len(indices) >= 2:
            picked.append(rng.choice(indices))
    picked_set = set(picked)
    train = [item for i, item in enumerate(real) if i not in picked_set]
    val = [real[i] for i in picked]
    return train, val


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("profile", help="样式目录（含 source.png / meta.json）")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--per-sprite", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20261128)
    args = ap.parse_args()

    profile = Path(args.profile).resolve()
    meta_path = profile / "meta.json"
    source_path = profile / "source.png"
    if not meta_path.is_file() or not source_path.is_file():
        log(f"样式目录不完整：{profile}")
        return 2

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels = meta["labels_grid"]
    roi = meta["source_roi"]
    img = Image.open(source_path).convert("RGB")

    import torch
    from torch import nn

    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed % (2 ** 31))

    log(f"样式：{profile.name}  源图 {img.width}×{img.height}")
    progress(0.05)

    sprites, plates, real = build_pool(img, roi, labels)
    log(f"真实格 {len(real)}（棋子 {len(sprites)} / 空格 {sum(len(v) for v in plates.values())}）")
    if len(sprites) < 8:
        log("棋子太少，无法训练（至少需要 8 个棋子格）")
        return 3

    real_train, real_val = hold_out(real, rng)
    log(f"留出验证格 {len(real_val)} 个（每类 1 个，不参与训练）")
    progress(0.15)

    samples = build_dataset(sprites, plates, real_train, rng, args.per_sprite)
    classes = sorted({label for _cell, label in samples})
    if "." not in classes:
        classes.append(".")
    classes = sorted(classes)
    index_of = {label: i for i, label in enumerate(classes)}
    log(f"训练样本 {len(samples)}  类别 {len(classes)}：{''.join(classes)}")
    progress(0.25)

    x_all = np.stack([cell for cell, _label in samples]).astype(np.float32) / 255.0
    y_all = np.asarray([index_of[label] for _cell, label in samples], dtype=np.int64)

    net = build_model(len(classes))
    optimiser = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    total_steps = max(1, math.ceil(len(x_all) / 64) * args.epochs)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=total_steps)

    step = 0
    started = time.time()
    net.train()
    for epoch in range(args.epochs):
        order = np.random.permutation(len(x_all))
        for start in range(0, len(order), 64):
            idx = order[start:start + 64]
            batch = []
            for i in idx:
                cell = (x_all[i] * 255.0).astype(np.uint8)
                batch.append(augment(cell, rng).astype(np.float32) / 255.0)
            xb = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2)
            yb = torch.from_numpy(y_all[idx])
            optimiser.zero_grad()
            loss = criterion(net(xb), yb)
            loss.backward()
            optimiser.step()
            scheduler.step()
            step += 1
            if step % 5 == 0:
                progress(0.25 + 0.6 * step / total_steps)
    log(f"训练完成，用时 {time.time() - started:.0f} 秒")

    net.eval()
    with torch.no_grad():
        def predict(cells: list[np.ndarray]) -> np.ndarray:
            xb = torch.from_numpy(np.stack(cells).astype(np.float32) / 255.0).permute(0, 3, 1, 2)
            return net(xb).numpy()

        val_x = [cell for cell, _label in real_val]
        val_y = np.asarray([index_of[label] for _cell, label in real_val], dtype=np.int64)
        if len(val_x):
            logits = predict(val_x)
            accuracy = float((logits.argmax(axis=1) == val_y).mean())
        else:
            logits = predict([cell for cell, _ in real])
            accuracy = float((logits.argmax(axis=1) ==
                              np.asarray([index_of[l] for _c, l in real])).mean())
            val_y = np.asarray([index_of[l] for _c, l in real], dtype=np.int64)

    # Temperature scaling: keeps "0.62" meaning what it meant for the old matcher.
    best_t, best_nll = 1.0, 1e9
    # 只允许「变软」：T < 1 会让模型更自信，对低置信判据没有好处。
    for temperature in np.linspace(0.75, 6.0, 32):
        scaled = logits / temperature
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        logp = scaled - np.log(np.exp(scaled).sum(axis=1, keepdims=True))
        nll = float(-logp[np.arange(len(val_y)), val_y].mean())
        if nll < best_nll:
            best_t, best_nll = float(temperature), nll
    log(f"验证准确率 {accuracy * 100:.1f}%（{len(val_y)} 格）  温度 {best_t:.2f}")
    progress(0.92)

    onnx_path = profile / "model.onnx"
    dummy = torch.zeros(1, 3, CELL, CELL)
    torch.onnx.export(
        net, dummy, str(onnx_path),
        input_names=["input"], output_names=["logits"],
        opset_version=17, dynamo=False,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    meta_out = {
        "classes": classes,
        "input": CELL,
        "temperature": best_t,
        "val_accuracy": round(accuracy, 4),
        "val_cells": int(len(val_y)),
        "train_samples": int(len(samples)),
        "epochs": args.epochs,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "size_kb": round(onnx_path.stat().st_size / 1024, 1),
    }
    (profile / "model.json").write_text(
        json.dumps(meta_out, ensure_ascii=False, indent=2), encoding="utf-8")

    log(f"已导出 {onnx_path.name}（{meta_out['size_kb']} KB）")
    print(f"VAL {accuracy:.4f}", flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
