"""独立探针：CNN 训练链路 + 推理 + 回退。

不碰真实样式：把 profiles/3 复制成 profiles/_traintest 再训练，跑完删掉。

1. 训练器可执行、能产出 model.onnx / model.json
2. cv2.dnn 能加载并分类（不依赖 torch）
3. 同一渲染下 CNN 与模板都正确；框偏 2px 时 CNN 仍然正确（模板会崩）
4. 删掉模型文件后自动退回模板匹配
5. 下划线开头的临时样式不出现在样式库里
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import numpy as np
from PIL import Image

from calibration import TRAINER_DIR, list_profiles, model_files, trainer_python
from cnn import PieceCNN
from recognizer import BoardRecognizer

fails: list[str] = []


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {tag}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(tag)


SOURCE = Path(ROOT) / "profiles" / "3"
TEMP = Path(ROOT) / "profiles" / "_traintest"

print("=== 1. 训练器可执行 ===")
python = trainer_python()
check("找到 trainer/.venv python", python is not None, str(python))
script = TRAINER_DIR / "train_cnn.py"
check("训练脚本存在", script.is_file(), str(script))

print("\n=== 2. 训练一个临时样式（极小参数，仅验证链路）===")
shutil.rmtree(TEMP, ignore_errors=True)
shutil.copytree(SOURCE, TEMP)
for leftover in model_files(TEMP):
    leftover.unlink()
env = dict(os.environ)
env.pop("PYTHONPATH", None)
result = subprocess.run(
    [str(python), str(script), str(TEMP), "--epochs", "10", "--per-sprite", "12"],
    capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
tail = [line for line in (result.stdout or "").splitlines() if line.startswith("#")]
print("  " + " | ".join(tail[-3:]) if tail else "  (无输出)")
check("训练退出码 0", result.returncode == 0,
      (result.stderr or "")[-300:] if result.returncode else "")
check("产出 model.onnx", (TEMP / "model.onnx").is_file())
check("产出 model.json", (TEMP / "model.json").is_file())
if (TEMP / "model.json").is_file():
    meta = json.loads((TEMP / "model.json").read_text(encoding="utf-8"))
    check("类别数 = 13", len(meta["classes"]) == 13, str(meta["classes"]))
    print(f"    验证 {meta['val_accuracy'] * 100:.0f}%  T={meta['temperature']:.2f}  "
          f"{meta['size_kb']} KB")
    check("留出验证准确率 ≥ 90%", meta["val_accuracy"] >= 0.9,
          f"{meta['val_accuracy'] * 100:.0f}%")

print("\n=== 3. cv2.dnn 推理（不装 torch 也能跑）===")
cnn = PieceCNN.load(TEMP)
check("模型可加载", cnn is not None)
if cnn is not None:
    board_img = Image.open(TEMP / "source.png").convert("RGB")
    meta = json.loads((TEMP / "meta.json").read_text(encoding="utf-8"))
    roi = meta["source_roi"]
    cells = []
    for row in range(8):
        for col in range(8):
            cw, ch = roi["w"] / 8.0, roi["h"] / 8.0
            x, y = int(round(col * cw)), int(round(row * ch))
            w = int(round((col + 1) * cw)) - x
            h = int(round((row + 1) * ch)) - y
            cells.append(np.asarray(
                board_img.crop((x, y, x + w, y + h)).resize((64, 64), Image.Resampling.LANCZOS),
                dtype=np.uint8))
    labels, conf = cnn.predict(cells)
    expect = [ch for row in meta["labels_grid"] for ch in row]
    wrong = sum(1 for a, b in zip(labels, expect) if a != b)
    check("自标定图 0 错判", wrong == 0, f"{wrong} 错")
    check("置信度在 0~1", all(0.0 <= v <= 1.0 for v in conf), f"最低 {min(conf):.3f}")

print("\n=== 4. 框偏 2px 时 CNN 仍正确，模板会崩 ===")
meta = json.loads((TEMP / "meta.json").read_text(encoding="utf-8"))
board_img = Image.open(TEMP / "source.png").convert("RGB")
side = min(board_img.width, board_img.height)
board_img = board_img.crop((0, 0, side, side))
expect = meta["labels_grid"]
padded = Image.new("RGB", (side + 4, side + 4), (30, 30, 34))
padded.paste(board_img, (2, 2))
shifted = padded.crop((0, 0, side, side))

for use_cnn, name in ((True, "CNN "), (False, "模板")):
    rec = BoardRecognizer(TEMP, use_cnn=use_cnn)
    grid, conf = rec.recognize(shifted)
    wrong = sum(1 for r in range(8) for c in range(8) if grid[r][c] != expect[r][c])
    flat = [v for row in conf for v in row]
    print(f"    {name}: 错判 {wrong:2d}  低置信 {sum(1 for v in flat if v < 0.62):2d}")
    if use_cnn:
        check("CNN 偏 2px 仍 0 错判", wrong == 0, f"{wrong} 错")

print("\n=== 5. 删掉模型后退回模板匹配 ===")
for path in model_files(TEMP):
    path.unlink()
rec = BoardRecognizer(TEMP)
check("cnn 为 None（已回退）", rec.cnn is None)
grid, _conf = rec.recognize(board_img)
wrong = sum(1 for r in range(8) for c in range(8) if grid[r][c] != expect[r][c])
check("模板路径仍可用", wrong == 0, f"{wrong} 错")

print("\n=== 6. 右键菜单接线（训练 / 删模型 / 删样式）===")
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PyQt6.QtWidgets import QApplication, QMenu
import app.calibration as calibration

_app = QApplication.instance() or QApplication(sys.argv)
dialogs: list = []
original_exec = QMenu.exec


def fake_exec(self, *args, **kwargs):
    texts = [action.text() for action in self.actions()]
    dialogs.append(texts)
    for action in self.actions():
        if action.text() == picked["text"]:
            return action
    return None


picked = {"text": "训练此样式…"}
QMenu.exec = fake_exec
try:
    dialog = calibration.CalibrationDialog(None, "")
    dialog.profiles = [{"name": "demo", "path": str(TEMP), "folder": TEMP,
                        "created": "x", "orientation": "white_bottom"}]
    dialog.list_styles.clear()
    from PyQt6.QtWidgets import QListWidgetItem
    dialog.list_styles.addItem(QListWidgetItem("demo"))
    dialog.train_style = lambda info: dialogs.append(["TRAIN_CALLED"])
    dialog.drop_model = lambda info: dialogs.append(["DROP_CALLED"])
    dialog.delete_style = lambda info: dialogs.append(["DELETE_CALLED"])
    dialog.on_style_context_menu(dialog.list_styles.visualItemRect(
        dialog.list_styles.item(0)).center())
    labels = dialogs[0]
    check("菜单含「训练此样式…」", "训练此样式…" in labels, str(labels))
    check("菜单含「删除已训练模型」", "删除已训练模型" in labels, str(labels))
    check("菜单含「删除此样式…」", "删除此样式…" in labels, str(labels))
    check("训练项被派发", dialogs[-1] == ["TRAIN_CALLED"], str(dialogs[-1]))
finally:
    QMenu.exec = original_exec

print("\n=== 7. 临时样式不出现在样式库 ===")
names = [info["name"] for info in list_profiles()]
check("_traintest 不在列表里", "_traintest" not in names, str(names))

shutil.rmtree(TEMP, ignore_errors=True)
print(f"  （已清理 {TEMP.name}）")

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nCNN PROBE FAIL")
    sys.exit(1)
print("CNN PROBE OK")
