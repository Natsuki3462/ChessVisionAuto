"""Calibration wizard: upload a prepared board, label all 64 cells, save style templates."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from PyQt6.QtCore import QProcess, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from common import LABELS, LABEL_NAMES, PROFILES_DIR, get_logger, load_config
from locate import refine_board_rect, snap_to_board_colors
from recognizer import BoardRecognizer, save_profile
from region_select import RegionSelectDialog
from screen import grab


def _size_gap(a: dict, b: dict) -> float:
    """Relative side difference between two rectangles."""
    base = max(a["w"], a["h"], 1)
    return max(abs(a["w"] - b["w"]), abs(a["h"] - b["h"])) / float(base)

THUMB_SIZE = 88
TEMP_PROFILE_NAME = "_current"      # 「应用为当前标定」的固定槽位，不进样式库
TRAINER_DIR = PROFILES_DIR.parent / "trainer"


def trainer_python() -> Path | None:
    """Path to the trainer's own venv python, or None when not installed."""
    for candidate in (TRAINER_DIR / ".venv" / "Scripts" / "python.exe",
                      TRAINER_DIR / ".venv" / "bin" / "python"):
        if candidate.is_file():
            return candidate
    return None


def model_files(folder: Path) -> list[Path]:
    return [p for p in (folder / "model.onnx", folder / "model.json") if p.is_file()]


def to_pixmap(img: Image.Image) -> QPixmap:
    """Convert PIL image to QPixmap without ImageQt (avoids a PyQt6/Pillow crash on Windows)."""
    img = img.convert("RGB")
    w, h = img.size
    data = img.tobytes()
    qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg)


def _placeholder_pixmap(text: str) -> QPixmap:
    img = Image.new("RGB", (THUMB_SIZE, THUMB_SIZE), (58, 58, 58))
    d = ImageDraw.Draw(img)
    d.rectangle((0, 0, THUMB_SIZE - 1, THUMB_SIZE - 1), outline=(110, 110, 110))
    d.text((10, THUMB_SIZE // 2 - 6), text, fill=(180, 180, 180))
    return to_pixmap(img)


def profile_thumbnail(folder: Path, meta: dict | None = None) -> QPixmap:
    """Board-area thumbnail of a saved style: crop by source_roi, then scale down."""
    src = folder / "source.png"
    if not src.is_file():
        return _placeholder_pixmap("无预览")
    try:
        img = Image.open(src).convert("RGB")
        roi = (meta or {}).get("source_roi")
        if roi:
            x, y = int(roi["x"]), int(roi["y"])
            w, h = int(roi["w"]), int(roi["h"])
            x = max(0, min(x, img.width - 1))
            y = max(0, min(y, img.height - 1))
            w = max(1, min(w, img.width - x))
            h = max(1, min(h, img.height - y))
            img = img.crop((x, y, x + w, y + h))
        img = img.resize((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
        return to_pixmap(img)
    except Exception:
        return _placeholder_pixmap("预览失败")


def list_profiles() -> list[dict]:
    """All complete style profiles, newest first."""
    items: list[dict] = []
    if not PROFILES_DIR.is_dir():
        return items
    for folder in PROFILES_DIR.iterdir():
        if not folder.is_dir():
            continue
        if folder.name.startswith("_"):
            continue        # 临时标定槽位，不当作可选样式
        meta_path = folder / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        items.append({
            "path": str(folder),
            "name": meta.get("name") or folder.name,
            "created": meta.get("created", ""),
            "orientation": meta.get("orientation", "white_bottom"),
            "meta": meta,
            "folder": folder,
        })
    items.sort(key=lambda it: it["created"], reverse=True)
    return items


class ImageLabel(QLabel):
    rectSelected = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.source: Image.Image | None = None
        self.display: Image.Image | None = None
        self.scale = 1.0
        self.rubber = None
        self.drag_start = None
        self.overlay_rect = None
        self.show_grid = False
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setStyleSheet("border: 1px solid #555;")

    def set_source(self, image: Image.Image) -> None:
        self.source = image.copy()
        max_side = 620
        scale = min(max_side / image.width, max_side / image.height, 1.0)
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        self.scale = scale
        self.display = image.resize(size, Image.Resampling.LANCZOS)
        self.overlay_rect = None
        self.show_grid = False
        self.rubber = None
        self.setFixedSize(*size)
        self._refresh()

    def set_overlay_rect(self, rect: dict, show_grid: bool = True) -> None:
        x0 = rect["x"] * self.scale
        y0 = rect["y"] * self.scale
        x1 = (rect["x"] + rect["w"]) * self.scale
        y1 = (rect["y"] + rect["h"]) * self.scale
        self.overlay_rect = (int(x0), int(y0), int(x1), int(y1))
        self.show_grid = show_grid
        self.rubber = None
        self._refresh()

    def _refresh(self) -> None:
        if self.display is None:
            return
        img = self.display.copy()
        d = ImageDraw.Draw(img)
        if self.overlay_rect:
            d.rectangle(self.overlay_rect, outline=(0, 220, 120), width=2)
            if self.show_grid:
                x0, y0, x1, y1 = self.overlay_rect
                for i in range(1, 8):
                    x = x0 + (x1 - x0) * i / 8
                    y = y0 + (y1 - y0) * i / 8
                    d.line((x, y0, x, y1), fill=(0, 220, 120), width=1)
                    d.line((x0, y, x1, y), fill=(0, 220, 120), width=1)
        if self.rubber:
            r = self.rubber
            d.rectangle((r.left(), r.top(), r.right(), r.bottom()),
                        outline=(255, 180, 0), width=2)
        self.setPixmap(to_pixmap(img))

    def mousePressEvent(self, event) -> None:
        if self.source is None:
            return
        self.drag_start = event.position().toPoint()
        self.rubber = None

    def mouseMoveEvent(self, event) -> None:
        if self.drag_start is None:
            return
        from PyQt6.QtCore import QRect

        self.rubber = QRect(self.drag_start, event.position().toPoint()).normalized()
        self._refresh()

    def mouseReleaseEvent(self, event) -> None:
        if self.drag_start is None or self.source is None:
            return
        from PyQt6.QtCore import QRect

        rect = QRect(self.drag_start, event.position().toPoint()).normalized()
        self.drag_start = None
        if rect.width() < 20 or rect.height() < 20:
            self.rubber = None
            self._refresh()
            return
        x = int(round(rect.left() / self.scale))
        y = int(round(rect.top() / self.scale))
        w = int(round(rect.width() / self.scale))
        h = int(round(rect.height() / self.scale))
        self.rectSelected.emit({"x": x, "y": y, "w": w, "h": h})


class CellWidget(QWidget):
    def __init__(self, pixmap: QPixmap, idx: int, on_change):
        super().__init__()
        self.idx = idx
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 2, 2, 2)
        lay.setSpacing(2)
        thumb = QLabel()
        thumb.setPixmap(pixmap.scaled(40, 40, Qt.AspectRatioMode.KeepAspectRatio))
        lay.addWidget(thumb)
        self.combo = QComboBox()
        for lab in LABELS:
            self.combo.addItem(LABEL_NAMES[lab], lab)
        self.combo.currentIndexChanged.connect(lambda: on_change(idx))
        lay.addWidget(self.combo)
        self.set_confirmed(False)

    def label(self) -> str:
        return self.combo.currentData()

    def set_label(self, label: str) -> None:
        idx = self.combo.findData(label)
        if idx >= 0:
            self.combo.setCurrentIndex(idx)

    def set_confirmed(self, ok: bool) -> None:
        self.setStyleSheet("background-color: #1d5b3a;" if ok else "")


class CalibrationDialog(QDialog):
    def __init__(self, parent=None, current_profile: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("标定向导 — 选择已有样式 / 上传棋盘并逐格确认")
        self.resize(1480, 800)
        self.source: Image.Image | None = None
        self.roi: dict | None = None
        self.labels_grid: list[list[str]] = [["."] * 8 for _ in range(8)]
        self.confirmed: set[tuple[int, int]] = set()
        self.current = (0, 0)
        self.profile_name: str | None = None
        self.result_mode: str = "saved"          # "saved" = 新保存；"selected" = 直接选用已有样式
        self.loaded_name: str | None = None       # 载入重标定时记住原样式名
        self.current_profile = current_profile or ""
        self.profiles: list[dict] = []
        self.grab_mode = False                   # 是否处于「用当前画面标定」流程
        self.grab_rect: dict | None = None       # 用户在真实屏幕上框出的区域

        self.image_label = ImageLabel()
        self.image_label.rectSelected.connect(self.on_rect_selected)

        self.table = QTableWidget(8, 8)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.table.horizontalHeader().setVisible(False)
        self.table.verticalHeader().setVisible(False)
        self.table.currentCellChanged.connect(self.on_cell_changed)

        right = QWidget()
        rv = QVBoxLayout(right)
        rv.addWidget(QLabel("逐格核对（缩略图 + 标签），点格子后修改标签，再点“确认该格”"))
        rv.addWidget(self.table)

        sidebar = self._build_sidebar()

        top = QHBoxLayout()
        self.btn_load = QPushButton("1. 选择棋盘图片")
        self.btn_load.clicked.connect(self.load_image)
        self.btn_grab = QPushButton("用当前画面标定")
        self.btn_grab.setToolTip(
            "直接抓取主窗口框定的棋盘区域作为标定图。\n"
            "样式与屏幕上的实际渲染完全一致，不会因为窗口尺寸/描边粗细差异导致识别不准。\n\n"
            "注意：抓屏时本向导会自动隐藏，但主窗口仍然在屏幕上——请先把主窗口移开，别挡住棋盘。"
        )
        self.btn_grab.clicked.connect(self.grab_from_screen)
        self.btn_auto = QPushButton("自动检测棋盘框")
        self.btn_auto.clicked.connect(self.auto_detect)
        self.combo_orientation = QComboBox()
        self.combo_orientation.addItem("白方在下方", "white_bottom")
        self.combo_orientation.addItem("黑方在下方", "black_bottom")
        self.combo_orientation.currentIndexChanged.connect(self.on_orientation_changed)
        top.addWidget(self.btn_load)
        top.addWidget(self.btn_grab)
        top.addWidget(self.btn_auto)
        top.addStretch(1)
        top.addWidget(QLabel("棋盘方向："))
        top.addWidget(self.combo_orientation)

        middle = QHBoxLayout()
        middle.addWidget(sidebar, 0)
        middle.addWidget(self.image_label, 1)
        middle.addWidget(right, 1)

        bottom = QHBoxLayout()
        self.lbl_progress = QLabel("已确认 0 / 64")
        self.btn_confirm = QPushButton("确认当前格")
        self.btn_confirm.clicked.connect(self.confirm_current)
        self.btn_quick = QPushButton("快速接受全部推断")
        self.btn_quick.clicked.connect(self.confirm_all)
        self.btn_apply = QPushButton("应用为当前标定（不存样式）")
        self.btn_apply.setToolTip(
            "把当前这块棋盘直接作为「当前标定」使用，立刻生效。\n"
            "不会出现在样式库里，也不会问你要名字；每次应用都会覆盖上一次。"
        )
        self.btn_apply.setEnabled(False)
        self.btn_apply.clicked.connect(self.apply_current)
        self.btn_save = QPushButton("保存样式")
        self.btn_save.clicked.connect(self.save)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.clicked.connect(self.reject)
        bottom.addWidget(self.lbl_progress)
        bottom.addStretch(1)
        bottom.addWidget(self.btn_confirm)
        bottom.addWidget(self.btn_quick)
        bottom.addWidget(self.btn_apply)
        bottom.addWidget(self.btn_save)
        bottom.addWidget(self.btn_cancel)

        root = QVBoxLayout(self)
        root.addLayout(top)
        root.addLayout(middle, 1)
        root.addLayout(bottom)

        self.reload_profiles()

    # ---------- 已保存样式库 ----------

    def _build_sidebar(self) -> QWidget:
        box = QWidget()
        box.setFixedWidth(190)
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        lay.addWidget(QLabel("已保存样式（点选缩略图）"))

        self.list_styles = QListWidget()
        self.list_styles.setViewMode(QListView.ViewMode.IconMode)
        self.list_styles.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.list_styles.setGridSize(QSize(THUMB_SIZE + 14, THUMB_SIZE + 40))
        self.list_styles.setResizeMode(QListView.ResizeMode.Adjust)
        self.list_styles.setMovement(QListView.Movement.Static)
        self.list_styles.setWordWrap(True)
        self.list_styles.setSpacing(2)
        self.list_styles.setUniformItemSizes(True)
        self.list_styles.currentRowChanged.connect(self.on_style_row_changed)
        self.list_styles.itemDoubleClicked.connect(lambda _: self.use_selected_style())
        self.list_styles.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_styles.customContextMenuRequested.connect(self.on_style_context_menu)
        lay.addWidget(self.list_styles, 1)

        self.btn_use_style = QPushButton("直接使用此样式")
        self.btn_use_style.clicked.connect(self.use_selected_style)
        self.btn_load_style = QPushButton("载入并重标定")
        self.btn_load_style.clicked.connect(self.load_selected_style)
        lay.addWidget(self.btn_use_style)
        lay.addWidget(self.btn_load_style)

        self.lbl_style_hint = QLabel("")
        self.lbl_style_hint.setWordWrap(True)
        self.lbl_style_hint.setStyleSheet("color: #888;")
        lay.addWidget(self.lbl_style_hint)
        return box

    def on_style_context_menu(self, pos) -> None:
        """Right-click a saved style: use it, re-label it, or delete it."""
        item = self.list_styles.itemAt(pos)
        if item is None:
            return
        self.list_styles.setCurrentItem(item)
        row = self.list_styles.row(item)
        if not (0 <= row < len(self.profiles)):
            return
        info = self.profiles[row]
        menu = QMenu(self)
        act_use = menu.addAction("直接使用此样式")
        act_reload = menu.addAction("载入并重标定")
        menu.addSeparator()
        has_model = (info["folder"] / "model.onnx").is_file()
        act_train = menu.addAction("训练此样式…")
        act_train.setEnabled(trainer_python() is not None)
        if trainer_python() is None:
            act_train.setToolTip("训练器未安装：先运行 trainer\\install.bat")
        act_drop_model = menu.addAction("删除已训练模型")
        act_drop_model.setEnabled(has_model)
        menu.addSeparator()
        act_delete = menu.addAction("删除此样式…")
        chosen = menu.exec(self.list_styles.mapToGlobal(pos))
        if chosen is act_use:
            self.use_selected_style()
        elif chosen is act_reload:
            self.load_selected_style()
        elif chosen is act_train:
            self.train_style(info)
        elif chosen is act_drop_model:
            self.drop_model(info)
        elif chosen is act_delete:
            self.delete_style(info)

    def train_style(self, info: dict) -> None:
        """Run trainer/train_cnn.py on this style, showing live progress."""
        python = trainer_python()
        if python is None:
            QMessageBox.information(
                self, "训练器未安装",
                "训练样式需要一个独立的小训练器（一次性，约 200MB，装完可整个删掉）：\n\n"
                f"{TRAINER_DIR / 'install.bat'}\n\n"
                "双击运行它，装好后重开本窗口即可。")
            return
        script = TRAINER_DIR / "train_cnn.py"
        if not script.is_file():
            QMessageBox.warning(self, "训练器不完整", f"缺少脚本：\n{script}")
            return

        folder: Path = info["folder"]
        name = info["name"]
        box = QProgressDialog("正在准备训练…", "取消", 0, 100, self)
        box.setWindowTitle(f"训练样式「{name}」")
        box.setWindowModality(Qt.WindowModality.WindowModal)
        box.setMinimumDuration(0)
        box.setAutoClose(False)
        box.setAutoReset(False)
        box.setValue(0)

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        state = {"cancelled": False, "done": False, "tail": []}

        def on_output() -> None:
            while proc.canReadLine():
                raw = bytes(proc.readLine()).decode("utf-8", "replace").strip()
                if not raw:
                    continue
                if raw.startswith("PROGRESS"):
                    try:
                        box.setValue(int(float(raw.split()[1]) * 100))
                    except (IndexError, ValueError):
                        pass
                elif raw == "DONE":
                    state["done"] = True
                elif raw.startswith("#"):
                    box.setLabelText(raw[1:].strip())
                else:
                    state["tail"].append(raw)
                    del state["tail"][:-20]

        def on_finished(code: int, _status) -> None:
            box.setValue(100)
            box.close()
            if state["cancelled"]:
                get_logger().info(f"训练已取消：{folder}")
                self.lbl_style_hint.setText(f"已取消训练「{name}」。")
                return
            if code == 0 and state["done"]:
                try:
                    meta = json.loads((folder / "model.json").read_text(encoding="utf-8"))
                except Exception:                          # noqa: BLE001
                    meta = {}
                accuracy = float(meta.get("val_accuracy", 0.0)) * 100
                size = meta.get("size_kb", 0)
                self.lbl_style_hint.setText(
                    f"「{name}」训练完成：验证准确率 {accuracy:.1f}%"
                    f"（{meta.get('val_cells', 0)} 格留出验证），模型 {size} KB。\n"
                    "下一次开始对弈（或点「识别测试」）时自动生效；"
                    "想退回模板匹配就右键「删除已训练模型」。")
                get_logger().info(
                    f"样式训练完成：{folder} 验证 {accuracy:.1f}% 模型 {size} KB")
                self.reload_profiles()
            else:
                detail = "\n".join(state["tail"][-8:]) or f"退出码 {code}"
                QMessageBox.warning(self, "训练失败", f"训练器返回了错误：\n\n{detail}")
                get_logger().warning(f"样式训练失败：{folder} code={code}")

        def on_cancel() -> None:
            state["cancelled"] = True
            proc.kill()

        proc.readyReadStandardOutput.connect(on_output)
        proc.finished.connect(on_finished)
        box.canceled.connect(on_cancel)

        proc.start(str(python), [str(script), str(folder)])
        if not proc.waitForStarted(5000):
            box.close()
            QMessageBox.warning(self, "无法启动训练器", f"{python}\n\n请检查 trainer/.venv 是否完整。")
            return
        box.exec()

    def drop_model(self, info: dict) -> None:
        """Remove the trained model so the style goes back to template matching."""
        folder: Path = info["folder"]
        files = model_files(folder)
        if not files:
            return
        listing = "\n".join(str(path) for path in files)
        answer = QMessageBox.question(
            self, "删除已训练模型",
            f"删除「{info['name']}」的模型文件？\n\n{listing}\n\n"
            "删除后这套样式会退回模板匹配（仍然可用）。",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for path in files:
            try:
                path.unlink()
            except OSError as exc:
                QMessageBox.warning(self, "删除失败", f"{path}\n\n{exc}")
                return
        get_logger().info(f"删除已训练模型：{folder}")
        self.lbl_style_hint.setText(f"已删除「{info['name']}」的模型，改回模板匹配。")

    def delete_style(self, info: dict) -> None:
        folder: Path = info["folder"]
        name = info["name"]
        is_current = os.path.normcase(info["path"]) == os.path.normcase(self.current_profile or "")
        text = f"确定删除样式「{name}」？\n\n{folder}\n\n"
        if is_current:
            text += "这是主窗口正在使用的样式，删除后需要重新选择一套。\n\n"
        if (folder / "model.onnx").is_file():
            text += "该样式已训练过模型，会一并删除。\n\n"
        text += "整个样式文件夹会被删除，无法恢复。"
        answer = QMessageBox.question(
            self, "删除样式", text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            shutil.rmtree(folder)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.warning(self, "删除失败", f"{folder}\n\n{exc}")
            return
        if self.loaded_name == name:
            self.loaded_name = None
        # Log it: a silent delete leaves no trace when someone later wonders where
        # a style went.
        get_logger().info(f"删除样式（含训练产物）：{folder}")
        self.reload_profiles()
        self.lbl_style_hint.setText(f"已删除样式「{name}」。")

    def reload_profiles(self) -> None:
        self.profiles = list_profiles()
        self.list_styles.clear()
        select_row = -1
        for i, info in enumerate(self.profiles):
            item = QListWidgetItem()
            item.setIcon(QIcon(profile_thumbnail(info["folder"], info["meta"])))
            mark = "  ✓当前" if os.path.normcase(info["path"]) == os.path.normcase(self.current_profile) else ""
            created = info["created"][:16] if info["created"] else ""
            item.setText(f"{info['name']}{mark}\n{created}")
            item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)
            item.setToolTip(f"{info['path']}\n方向：{info['orientation']}\n创建：{info['created']}")
            item.setData(Qt.ItemDataRole.UserRole, info["path"])
            self.list_styles.addItem(item)
            if mark:
                select_row = i
        if not self.profiles:
            self.lbl_style_hint.setText("还没有保存过样式。用上方「1. 选择棋盘图片」新建一套。")
            self.btn_use_style.setEnabled(False)
            self.btn_load_style.setEnabled(False)
            return
        self.lbl_style_hint.setText(f"共 {len(self.profiles)} 套样式，双击可直接使用。")
        self.btn_use_style.setEnabled(True)
        self.btn_load_style.setEnabled(True)
        if select_row < 0:
            select_row = 0
        self.list_styles.setCurrentRow(select_row)

    def on_style_row_changed(self, row: int) -> None:
        if 0 <= row < len(self.profiles):
            info = self.profiles[row]
            self.lbl_style_hint.setText(
                f"{info['name']}\n创建：{info['created'] or '未知'}\n方向：{info['orientation']}"
            )

    def _selected_info(self) -> dict | None:
        row = self.list_styles.currentRow()
        if 0 <= row < len(self.profiles):
            return self.profiles[row]
        QMessageBox.information(self, "提示", "请先在左侧点选一套已保存样式")
        return None

    def use_selected_style(self) -> None:
        info = self._selected_info()
        if info is None:
            return
        self.profile_name = info["path"]
        self.result_mode = "selected"
        self.accept()

    def load_selected_style(self) -> None:
        """Load a saved style back into the wizard so it can be re-labelled."""
        info = self._selected_info()
        if info is None:
            return
        folder: Path = info["folder"]
        src = folder / "source.png"
        if not src.is_file():
            QMessageBox.warning(self, "无法载入", "这套样式缺少 source.png，无法载入重标定。")
            return
        meta = info["meta"]
        roi = meta.get("source_roi")
        if not roi:
            QMessageBox.warning(self, "无法载入", "这套样式缺少棋盘框信息，无法载入重标定。")
            return

        self.source = Image.open(src).convert("RGB")
        self.image_label.set_source(self.source)

        orientation = meta.get("orientation", "white_bottom")
        idx = self.combo_orientation.findData(orientation)
        if idx >= 0:
            self.combo_orientation.blockSignals(True)
            self.combo_orientation.setCurrentIndex(idx)
            self.combo_orientation.blockSignals(False)

        labels = meta.get("labels_grid")
        if isinstance(labels, list) and len(labels) == 8 and all(len(r) == 8 for r in labels):
            self.labels_grid = [list(r) for r in labels]
        else:
            self.labels_grid = self._guessed_labels(orientation)

        self.roi = {
            "x": int(roi["x"]), "y": int(roi["y"]),
            "w": int(roi["w"]), "h": int(roi["h"]),
        }
        self.image_label.set_overlay_rect(self.roi, True)
        self.confirmed.clear()
        self._fill_table()
        self.loaded_name = info["name"]
        self.say_style_loaded(info["name"])

    def say_style_loaded(self, name: str) -> None:
        self.lbl_style_hint.setText(
            f"已载入「{name}」。\n逐格核对后点「保存样式」，可存为新名称（不覆盖原样式）。"
        )


    def load_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "选择已摆好棋子的 8×8 棋盘图", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if not path:
            return
        self.source = Image.open(path).convert("RGB")
        self.image_label.set_source(self.source)
        self.roi = None
        self.labels_grid = [["."] * 8 for _ in range(8)]
        self.confirmed.clear()
        self.table.clearContents()
        self.auto_detect()

    # ---------- 用当前画面标定 ----------

    def grab_from_screen(self) -> None:
        """Let the user drag the board region **on the real screen**, then calibrate
        from exactly those pixels.

        Framing on the live screen (instead of cropping a stale saved frame) is what
        makes the templates match the running rendering. The wizard is hidden while
        the overlay is up so it cannot cover the board.
        """
        self.hide()
        QTimer.singleShot(200, self._pick_region_and_grab)

    def _pick_region_and_grab(self) -> None:
        picker = RegionSelectDialog()
        picked: dict | None = None

        def on_selected(rect: dict) -> None:
            nonlocal picked
            picked = rect

        picker.selected.connect(on_selected)
        picker.exec()
        self.show()
        self.raise_()
        self.activateWindow()
        if not picked:
            return
        error: Exception | None = None
        img: Image.Image | None = None
        try:
            img = grab(picked).convert("RGB")
        except Exception as exc:  # noqa: BLE001
            error = exc
        if error is not None or img is None:
            QMessageBox.warning(self, "抓屏失败", f"{error}")
            return

        self.source = img
        self.image_label.set_source(self.source)
        self.loaded_name = None
        self.grab_mode = True
        self.btn_apply.setEnabled(True)
        self.grab_rect = dict(picked)
        # The whole grabbed image is the board the user just framed.
        self._apply_board_rect({"x": 0, "y": 0, "w": img.width, "h": img.height})
        self._refresh_grab_hint()

    def _refresh_grab_hint(self, low: int | None = None) -> None:
        assert self.source is not None
        parts = [
            f"已从屏幕框选 {self.source.width}×{self.source.height}"
            "（就是你在真实棋盘上拖出来的那块）。",
            "① 若框得不贴，可以在这张图上再拖一次 8×8 区域——长宽比例随意，不必是正方形。",
        ]
        if low is not None:
            parts.append(f"② 已用当前样式预填 64 格，其中 {low} 格置信偏低，请重点核对。")
        else:
            parts.append("② 按方向核对 64 格标签（可点「快速接受全部推断」）。")
        parts.append("③ 点「应用为当前标定」——只对本次生效，不会存进样式库。")
        self.lbl_style_hint.setText("\n".join(parts))

    def _apply_board_rect(self, rect: dict) -> None:
        self.roi = rect
        self.image_label.set_overlay_rect(rect, True)
        self.labels_grid = self._guessed_labels(self.combo_orientation.currentData())
        self.confirmed.clear()
        self._fill_table()

    def _prefill_from_current_style(self) -> int | None:
        """Fill the 64 cells with what the current style reads, so a mid-game board
        does not have to be re-labelled by hand. Returns the low-confidence count,
        or ``None`` when it could not prefill."""
        profile = self.current_profile or load_config().get("profile")
        if not profile or self.source is None or self.roi is None:
            return None
        try:
            rec = BoardRecognizer(profile)
        except Exception:  # noqa: BLE001
            return None
        if rec.orientation != self.combo_orientation.currentData():
            return None
        try:
            crop = self.source.crop((
                self.roi["x"], self.roi["y"],
                self.roi["x"] + self.roi["w"], self.roi["y"] + self.roi["h"],
            ))
            grid, conf = rec.recognize(crop)
        except Exception:  # noqa: BLE001
            return None
        self.labels_grid = [list(row) for row in grid]
        self.confirmed.clear()
        self._fill_table()
        return sum(1 for row in conf for value in row if value < 0.62)

    def auto_detect(self) -> None:
        if self.source is None:
            QMessageBox.information(self, "提示", "请先选择棋盘图片")
            return
        # Same detector the live screen uses: it snaps onto the board's two
        # square colours, so a loosely cropped screenshot still works.
        found, score, _ = refine_board_rect(self.source, None)
        if found is None:
            h, w = self.source.height, self.source.width
            side = int(min(h, w) * 0.86)
            found = {"x": (w - side) // 2, "y": (h - side) // 2, "w": side, "h": side}
            self.lbl_style_hint.setText(
                f"未自动识别到棋盘（棋盘分 {score:.0f}），已给出居中估算框，请手动拖拽校正。"
            )
        else:
            # board_score is tolerant, so the grid it finds can sit a couple of
            # percent inside the board. Snap onto the two square colours to get the
            # real extent — an inset frame would misalign every saved template.
            snapped = snap_to_board_colors(self.source, found)
            if snapped is not None and _size_gap(snapped, found) <= 0.06:
                found = snapped
            self.lbl_style_hint.setText(f"已自动识别棋盘：{found}（棋盘分 {score:.0f}）")
        self.on_rect_selected(found)

    def on_rect_selected(self, rect: dict) -> None:
        if self.source is None:
            return
        if rect["w"] < 40 or rect["h"] < 40:
            return
        self.roi = rect
        self.image_label.set_overlay_rect(rect, True)
        orientation = self.combo_orientation.currentData()
        self.labels_grid = self._guessed_labels(orientation)
        self.confirmed.clear()
        self._fill_table()
        if self.grab_mode:
            # Re-read the newly framed board with the current style so the labels
            # follow the frame instead of falling back to "assume opening".
            self._refresh_grab_hint(self._prefill_from_current_style())

    def on_orientation_changed(self) -> None:
        """Rebuild the guessed labels when the viewing direction changes."""
        if self.source is None or self.roi is None:
            return
        orientation = self.combo_orientation.currentData()
        self.labels_grid = self._guessed_labels(orientation)
        self.confirmed.clear()
        self._fill_table()

    def _guessed_labels(self, orientation: str) -> list[list[str]]:
        grid = [["."] * 8 for _ in range(8)]
        if orientation == "white_bottom":
            grid[0] = list("rnbqkbnr")
            grid[1] = list("p" * 8)
            grid[6] = list("P" * 8)
            grid[7] = list("RNBQKBNR")
        else:
            grid[0] = list("RNBKQBNR")
            grid[1] = list("P" * 8)
            grid[6] = list("p" * 8)
            grid[7] = list("rnbkqbnr")
        return grid

    def _fill_table(self) -> None:
        self.table.clear()
        assert self.source is not None and self.roi is not None
        cw = self.roi["w"] / 8
        ch = self.roi["h"] / 8
        for row in range(8):
            for col in range(8):
                crop = self.source.crop((
                    int(self.roi["x"] + col * cw), int(self.roi["y"] + row * ch),
                    int(self.roi["x"] + (col + 1) * cw), int(self.roi["y"] + (row + 1) * ch),
                ))
                pix = to_pixmap(crop)
                cell = CellWidget(pix, row * 8 + col, self.on_label_changed)
                cell.set_label(self.labels_grid[row][col])
                self.table.setCellWidget(row, col, cell)
                self.table.setRowHeight(row, 52)
                self.table.setColumnWidth(col, 116)
        self._update_progress()

    def on_label_changed(self, idx: int) -> None:
        row, col = divmod(idx, 8)
        widget = self.table.cellWidget(row, col)
        if widget is None:
            return
        self.labels_grid[row][col] = widget.label()
        self.confirmed.discard((row, col))
        widget.set_confirmed(False)
        self._update_progress()

    def on_cell_changed(self, row: int, col: int, prev_row: int, prev_col: int) -> None:
        self.current = (row, col)

    def confirm_current(self) -> None:
        row, col = self.current
        if self.roi is None or self.table.cellWidget(row, col) is None:
            QMessageBox.information(self, "提示", "请先选择图片并框定棋盘")
            return
        self.confirmed.add((row, col))
        self.table.cellWidget(row, col).set_confirmed(True)
        self._update_progress()
        for r in range(8):
            for c in range(8):
                if (r, c) not in self.confirmed:
                    self.table.setCurrentCell(r, c)
                    return

    def confirm_all(self) -> None:
        if self.roi is None:
            QMessageBox.information(self, "提示", "请先框定棋盘")
            return
        for row in range(8):
            for col in range(8):
                self.confirmed.add((row, col))
                w = self.table.cellWidget(row, col)
                if w:
                    w.set_confirmed(True)
        self._update_progress()

    def _update_progress(self) -> None:
        self.lbl_progress.setText(f"已确认 {len(self.confirmed)} / 64")

    def _has_unapplied_grab(self) -> bool:
        """True when a screen frame was drawn but never applied/saved."""
        return bool(self.grab_mode and self.source is not None and len(self.confirmed) == 64)

    def reject(self) -> None:
        # Closing right after framing is the easy way to lose the work and then
        # wonder why the main window still says "no style".
        if self._has_unapplied_grab():
            box = QMessageBox(self)
            box.setWindowTitle("还没应用")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText("你已经框好棋盘并确认了 64 格，但还没点「应用为当前标定」。")
            box.setInformativeText("现在关闭就白框了。要应用并关闭吗？")
            b_apply = box.addButton("应用并关闭", QMessageBox.ButtonRole.AcceptRole)
            b_discard = box.addButton("放弃", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(b_apply)
            box.exec()
            if box.clickedButton() is b_apply:
                self.apply_current()
                return
            if box.clickedButton() is not b_discard:
                return
        super().reject()

    def apply_current(self) -> None:
        """Use this board as the running calibration without touching the library."""
        if self.source is None or self.roi is None:
            QMessageBox.warning(self, "无法应用", "请先点「用当前画面标定」并框定棋盘")
            return
        if len(self.confirmed) < 64:
            QMessageBox.warning(self, "无法应用", f"还有 {64 - len(self.confirmed)} 格未确认")
            return
        folder = save_profile(TEMP_PROFILE_NAME, self.source, self.roi, self.labels_grid,
                              self.combo_orientation.currentData())
        self.profile_name = str(folder)
        self.result_mode = "temporary"
        self.accept()

    def save(self) -> None:
        if self.source is None or self.roi is None:
            QMessageBox.warning(self, "无法保存", "请先选择图片并框定棋盘")
            return
        if len(self.confirmed) < 64:
            QMessageBox.warning(self, "无法保存", f"还有 {64 - len(self.confirmed)} 格未确认")
            return
        default_name = f"{self.loaded_name}_2" if self.loaded_name else "my_board"
        name, ok = QInputDialog.getText(self, "样式名称", "给这套棋子/棋盘样式起个名字：", text=default_name)
        if not ok or not name.strip():
            return
        folder = save_profile(name, self.source, self.roi, self.labels_grid,
                              self.combo_orientation.currentData())
        self.profile_name = str(folder)
        self.result_mode = "saved"
        QMessageBox.information(self, "完成", f"样式已保存：\n{folder}")
        self.accept()
