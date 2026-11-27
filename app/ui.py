"""PyQt6 main window."""
from __future__ import annotations

import chess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt6.QtCore import Qt, QThread, QTimer, pyqtSlot
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from pathlib import Path

from calibration import CalibrationDialog, to_pixmap
from common import is_admin, load_config, restart_as_admin, save_config
from controller import AutoPlayWorker
from geometry import labels_grid_to_board, normalize_roi
from locate import align_frame, recognizer_validator, refine_board_rect, refine_screen_roi
from recognizer import BoardRecognizer
from region_select import RegionSelectDialog
from screen import grab, save_debug, virtual_screen_rect

THUMB = 400


def make_board_pixmap(grid, conf=None, threshold: float = 0.62):
    side = 400
    cell = side // 8
    img = Image.new("RGB", (side, side), (40, 40, 40))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default(size=22)
    except TypeError:
        font = ImageFont.load_default()
    for r in range(8):
        for c in range(8):
            x, y = c * cell, r * cell
            light = (r + c) % 2 == 0
            d.rectangle((x, y, x + cell - 1, y + cell - 1),
                        fill=(238, 238, 210) if light else (118, 150, 86))
            lab = grid[r][c] if grid else "."
            if lab and lab != ".":
                color = (30, 30, 30) if lab.isupper() else (245, 245, 245)
                outline = (245, 245, 245) if lab.isupper() else (30, 30, 30)
                d.text((x + cell // 2 - 6, y + cell // 2 - 10), lab, fill=color,
                       stroke_width=1, stroke_fill=outline, font=font)
            if conf is not None and conf[r][c] < threshold:
                d.rectangle((x + 1, y + 1, x + cell - 2, y + cell - 2), outline=(220, 40, 40), width=2)
    return to_pixmap(img)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.cfg = load_config()
        self.setWindowTitle("ChessVisionAuto — 图像识别 + Stockfish 自动走子")
        self.resize(940, 620)
        self.thread: QThread | None = None
        self.worker: AutoPlayWorker | None = None
        # 低置信模式：只在本次会话内有效，不写进 config，避免永久静音这个警告。
        self.allow_low_confidence = False
        self._last_grab = None
        # 运行中的对弈线程会读这个字典：改设置立刻生效，不必重开一局。
        self.tuning: dict = {
            "think_ms": int(self.cfg.get("think_ms", 500)),
            "move_delay_ms": int(self.cfg.get("move_delay_ms", 500)),
            "select_delay_ms": int(self.cfg.get("select_delay_ms", 500)),
            "opponent_poll_ms": int(self.cfg.get("opponent_poll_ms", 400)),
            "opponent_wait_timeout_ms": int(self.cfg.get("opponent_wait_timeout_ms", 60000)),
        }
        self._restart_after_reframe = False
        self._roi_picked = False

        self.lbl_profile = QLabel("样式：未标定")
        self.lbl_roi = QLabel("棋盘框：未框定")
        self.lbl_status = QLabel("状态：待机")
        self.lbl_admin = QLabel("权限：检测中")
        self.board_label = QLabel()
        self.board_label.setFixedSize(THUMB, THUMB)
        self.board_label.setPixmap(make_board_pixmap(None))
        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)

        btn_calib = QPushButton("1. 样式标定 / 选择样式")
        btn_calib.clicked.connect(self.open_calibration)
        btn_roi = QPushButton("2. 框定屏幕棋盘")
        btn_roi.clicked.connect(self.select_roi)
        btn_refine = QPushButton("精修棋盘框")
        btn_refine.setToolTip("重新把当前棋盘框对齐到 8×8 棋盘（框大了/偏了都能救）")
        btn_refine.clicked.connect(self.refine_roi_clicked)
        self.btn_auto = QPushButton("自动识别")
        self.btn_auto.setToolTip(
            "用当前选中的样式，在屏幕上自动找到棋盘、对齐棋盘框，并识别一次。\n"
            "结果会打印在日志里（FEN + 每格置信度）。"
        )
        self.btn_auto.clicked.connect(self.auto_detect_clicked)
        btn_test = QPushButton("识别测试")
        btn_test.setToolTip("按当前棋盘框直接识别一次（不重新定位棋盘）")
        btn_test.clicked.connect(self.test_recognition)
        btn_start = QPushButton("3. 开始自动对弈")
        btn_start.clicked.connect(self.start_auto)
        btn_stop = QPushButton("停止 / F12")
        btn_stop.clicked.connect(self.stop_auto)

        self.combo_mode = QComboBox()
        self.combo_mode.addItem("光标点击 cursor", "cursor")
        self.combo_mode.addItem("窗口消息 message（不动鼠标）", "message")
        self.combo_mode.addItem("仅内部推演 internal（不碰屏幕）", "internal")
        idx = self.combo_mode.findData(self.cfg.get("control_mode", "message"))
        self.combo_mode.setCurrentIndex(max(0, idx))
        self.combo_mode.currentIndexChanged.connect(self.on_mode_changed)

        self.btn_admin = QPushButton("以管理员身份重启")
        self.btn_admin.clicked.connect(self.restart_admin)

        self.combo_play = QComboBox()
        self.combo_play.addItem("只走我方（等待对手）", "self_only")
        self.combo_play.addItem("双方都走", "both")
        idx = self.combo_play.findData(self.cfg.get("play_mode", "self_only"))
        self.combo_play.setCurrentIndex(max(0, idx))
        self.combo_play.currentIndexChanged.connect(self.on_play_mode_changed)

        self.combo_side = QComboBox()
        self.combo_side.addItem("自动判断", "auto")
        self.combo_side.addItem("执白", "white")
        self.combo_side.addItem("执黑", "black")
        idx = self.combo_side.findData(self.cfg.get("our_side", "auto"))
        self.combo_side.setCurrentIndex(max(0, idx))
        self.combo_side.currentIndexChanged.connect(self.on_side_changed)
        self.combo_side.setEnabled(self.combo_play.currentData() == "self_only")

        self.combo_start = QComboBox()
        self.combo_start.addItem("当前画面开局", "auto")
        self.combo_start.addItem("标准开局", "standard")
        idx = self.combo_start.findData(self.cfg.get("start_mode", "auto"))
        self.combo_start.setCurrentIndex(max(0, idx))
        self.combo_start.currentIndexChanged.connect(self.on_start_changed)

        self.combo_turn = QComboBox()
        self.combo_turn.addItem("轮到我方", "auto")
        self.combo_turn.addItem("白方先走", "white")
        self.combo_turn.addItem("黑方先走", "black")
        idx = self.combo_turn.findData(self.cfg.get("start_turn", "auto"))
        self.combo_turn.setCurrentIndex(max(0, idx))
        self.combo_turn.currentIndexChanged.connect(self.on_turn_changed)

        self.combo_orientation = QComboBox()
        self.combo_orientation.addItem("自动判断", "auto")
        self.combo_orientation.addItem("白方在下", "white_bottom")
        self.combo_orientation.addItem("黑方在下", "black_bottom")
        idx = self.combo_orientation.findData(self.cfg.get("orientation", "auto"))
        self.combo_orientation.setCurrentIndex(max(0, idx))
        self.combo_orientation.currentIndexChanged.connect(self.on_orientation_changed)

        self.combo_wait = QComboBox()
        for seconds in (60, 90, 120, 150, 180, 210):
            self.combo_wait.addItem(f"{seconds} 秒", seconds * 1000)
        idx = self.combo_wait.findData(int(self.cfg.get("opponent_wait_timeout_ms", 60000)))
        self.combo_wait.setCurrentIndex(max(0, idx))
        self.combo_wait.currentIndexChanged.connect(self.on_wait_changed)

        self.spin_think = QSpinBox()
        self.spin_think.setRange(0, 30000)
        self.spin_think.setSingleStep(100)
        self.spin_think.setSuffix(" ms")
        self.spin_think.setValue(max(0, min(30000, int(self.cfg.get("think_ms", 500)))))
        self.spin_think.valueChanged.connect(self.on_think_changed)

        self.spin_poll = QSpinBox()
        self.spin_poll.setRange(0, 2000)
        self.spin_poll.setSingleStep(50)
        self.spin_poll.setSuffix(" ms")
        self.spin_poll.setValue(max(0, min(2000, int(self.cfg.get("opponent_poll_ms", 400)))))
        self.spin_poll.valueChanged.connect(self.on_poll_changed)

        bar = QHBoxLayout()
        for b in (btn_calib, btn_roi, btn_refine, self.btn_auto, btn_test, btn_start, btn_stop):
            bar.addWidget(b)
        bar.addWidget(QLabel("落子方式："))
        bar.addWidget(self.combo_mode)
        bar.addWidget(self.lbl_admin)
        bar.addWidget(self.btn_admin)

        left = QVBoxLayout()
        left.addWidget(QLabel("当前识别 / 推理棋盘"))
        left.addWidget(self.board_label)
        left.addWidget(self.lbl_profile)
        left.addWidget(self.lbl_roi)
        left.addWidget(self.lbl_status)
        left.addStretch(1)

        right = QVBoxLayout()
        right.addWidget(QLabel("运行日志"))
        right.addWidget(self.log_view)

        body = QHBoxLayout()
        body.addLayout(left)
        body.addLayout(right, 1)

        settings = QHBoxLayout()
        settings.addWidget(QLabel("对弈模式："))
        settings.addWidget(self.combo_play)
        settings.addWidget(QLabel("执棋方："))
        settings.addWidget(self.combo_side)
        settings.addWidget(QLabel("起始局面："))
        settings.addWidget(self.combo_start)
        settings.addWidget(QLabel("起始轮到："))
        settings.addWidget(self.combo_turn)
        settings.addWidget(QLabel("棋盘方向："))
        settings.addWidget(self.combo_orientation)
        settings.addStretch(1)

        timings = QHBoxLayout()
        timings.addWidget(QLabel("对手等待超时："))
        timings.addWidget(self.combo_wait)
        timings.addWidget(QLabel("AI 思考时间："))
        timings.addWidget(self.spin_think)
        timings.addWidget(QLabel("识别轮询间隔："))
        timings.addWidget(self.spin_poll)
        timings.addStretch(1)

        root = QVBoxLayout()
        root.addLayout(bar)
        root.addLayout(settings)
        root.addLayout(timings)
        root.addLayout(body, 1)
        container = QWidget()
        container.setLayout(root)
        self.setCentralWidget(container)
        self._drop_missing_profile()      # 界面已就绪，这里才能安全写日志
        self.refresh_status()
        self.update_admin_ui()

    def refresh_status(self) -> None:
        profile = self.cfg.get("profile")
        roi = self.cfg.get("roi")
        self.lbl_profile.setText(f"样式：{profile or '未标定'}")
        self.lbl_roi.setText(f"棋盘框：{tuple(roi.values()) if roi else '未框定'}")

    def update_admin_ui(self) -> None:
        admin = is_admin()
        self.lbl_admin.setText("权限：管理员" if admin else "权限：普通用户")
        self.btn_admin.setEnabled(not admin)
        if admin:
            self.btn_admin.setText("已管理员运行")

    def restart_admin(self) -> None:
        if restart_as_admin():
            self.say("已请求 UAC 提权，正在重启…")
            QApplication.quit()
        else:
            QMessageBox.warning(self, "提权取消", "未获得管理员权限，当前进程保持不变。")

    def say(self, msg: str) -> None:
        self.log_view.append(msg)

    @pyqtSlot(str)
    def on_worker_status(self, text: str) -> None:
        self.lbl_status.setText(f"状态：{text}")

    @pyqtSlot(object, object)
    def on_worker_board(self, grid, conf) -> None:
        self.board_label.setPixmap(
            make_board_pixmap(grid, conf, float(self.cfg.get("confidence_threshold", 0.62)))
        )

    @pyqtSlot(str)
    def on_worker_error(self, text: str) -> None:
        self.say("错误：" + text)
        QMessageBox.warning(self, "自动走子已暂停", text)

    def _low_confidence_box(self, low: int) -> tuple[QMessageBox, QPushButton, QPushButton]:
        """The "识别质量过低" dialog: re-frame, continue anyway, or stop."""
        box = QMessageBox(self)
        box.setWindowTitle("自动走子已暂停")
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(f"当前画面识别质量过低（{low}/64 格低置信），已停止。")
        box.setInformativeText(
            "请重新框定棋盘位置；若棋子样式变了，请重新标定。\n\n"
            "也可以选择「以低置信模式继续」：软件照常走子，但每一步落子后仍会回读校验画面，"
            "一旦发现画面与预期不一致会自动暂停。"
        )
        btn_continue = box.addButton("以低置信模式继续", QMessageBox.ButtonRole.AcceptRole)
        btn_reframe = box.addButton("重新框定棋盘", QMessageBox.ButtonRole.ActionRole)
        btn_stop = box.addButton("停止", QMessageBox.ButtonRole.RejectRole)
        # 回车默认落在「停止」：误按回车不该悄悄降级成低置信模式。
        box.setDefaultButton(btn_stop)
        box.setEscapeButton(btn_stop)
        return box, btn_continue, btn_reframe

    @pyqtSlot(int)
    def on_worker_low_confidence(self, low: int) -> None:
        """开局识别质量过低：停下来让用户选「重框」还是「低置信模式继续」。"""
        self.say(f"开局识别质量过低：{low}/64 格低置信，已暂停")
        box, btn_continue, btn_reframe = self._low_confidence_box(low)
        box.exec()

        clicked = box.clickedButton()
        if clicked is btn_continue:
            self.allow_low_confidence = True
            self.say(f"已切换为低置信模式（{low}/64 格低置信仍继续，落子后会回读校验）")
            QTimer.singleShot(0, self._restart_auto)
        elif clicked is btn_reframe:
            self.allow_low_confidence = False
            self._restart_after_reframe = True
            QTimer.singleShot(0, self.select_roi)

    def on_mode_changed(self) -> None:
        mode = self.combo_mode.currentData()
        self.cfg["control_mode"] = mode
        save_config(self.cfg)
        self.say(f"落子方式已切换为：{mode}")

    def on_play_mode_changed(self) -> None:
        mode = self.combo_play.currentData()
        self.cfg["play_mode"] = mode
        self.combo_side.setEnabled(mode == "self_only")
        save_config(self.cfg)
        self.say(f"对弈模式已切换为：{mode}")

    def on_side_changed(self) -> None:
        side = self.combo_side.currentData()
        self.cfg["our_side"] = side
        save_config(self.cfg)
        self.say(f"执棋方已切换为：{side}")

    def on_start_changed(self) -> None:
        mode = self.combo_start.currentData()
        self.cfg["start_mode"] = mode
        save_config(self.cfg)
        self.say(f"起始局面已切换为：{mode}")

    def on_turn_changed(self) -> None:
        turn = self.combo_turn.currentData()
        self.cfg["start_turn"] = turn
        save_config(self.cfg)
        self.say(f"起始轮到已切换为：{turn}")

    def on_orientation_changed(self) -> None:
        value = self.combo_orientation.currentData()
        self.cfg["orientation"] = value
        save_config(self.cfg)
        self.say(f"棋盘方向已切换为：{value}")

    def on_wait_changed(self) -> None:
        value = int(self.combo_wait.currentData())
        self.cfg["opponent_wait_timeout_ms"] = value
        self.tuning["opponent_wait_timeout_ms"] = value
        save_config(self.cfg)
        self.say(f"对手等待超时：{value // 1000} 秒" + self._live_hint())

    def on_think_changed(self, value: int) -> None:
        self.cfg["think_ms"] = int(value)
        self.tuning["think_ms"] = int(value)
        save_config(self.cfg)
        self.say(f"AI 思考时间：{value} ms" + self._live_hint())

    def on_poll_changed(self, value: int) -> None:
        self.cfg["opponent_poll_ms"] = int(value)
        self.tuning["opponent_poll_ms"] = int(value)
        save_config(self.cfg)
        self.say(f"识别轮询间隔：{value} ms" + self._live_hint())

    def _live_hint(self) -> str:
        if self.thread is not None and self.thread.isRunning():
            return "（对弈进行中，下一手起生效）"
        return ""

    def _drop_missing_profile(self) -> bool:
        """Clear a style path that no longer exists (e.g. deleted from the library)."""
        profile = self.cfg.get("profile")
        if not profile:
            return False
        if (Path(profile) / "meta.json").is_file():
            return False
        self.cfg["profile"] = ""
        save_config(self.cfg)
        self.say(f"样式已不存在：{profile}；请重新标定或选择一套样式")
        return True

    def open_calibration(self) -> None:
        dlg = CalibrationDialog(self, self.cfg.get("profile"))
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.profile_name:
            self.cfg["profile"] = dlg.profile_name
            save_config(self.cfg)
            self.refresh_status()
            mode = getattr(dlg, "result_mode", "saved")
            if mode == "selected":
                self.say(f"已切换样式：{dlg.profile_name}")
            elif mode == "temporary":
                self.say("已应用当前画面的标定（临时，未存入样式库）；"
                         "窗口大小不变就一直有效，变了请再抓一次")
            else:
                self.say(f"样式已保存：{dlg.profile_name}")
        else:
            # 向导里可能用右键菜单删掉了当前样式
            self._drop_missing_profile()

    # ------------------------------------------------------------------ 自动体检

    def auto_detect_clicked(self) -> None:
        """「自动识别」按钮：用当前样式在屏幕上找棋盘并识别一次。"""
        profile = self.cfg.get("profile")
        if not profile:
            QMessageBox.warning(self, "缺少样式",
                                "还没有可用的样式。请先点「1. 样式标定 / 选择样式」"
                                "选一套，或用「用当前画面标定」。")
            return
        if not (Path(profile) / "meta.json").is_file():
            self._drop_missing_profile()
            QMessageBox.warning(self, "样式不存在",
                                f"当前样式已经不在磁盘上：{profile}\n请重新选择一套样式。")
            return
        self.auto_check_board("自动识别", prefix="自动识别")

    def auto_check_board(self, reason: str = "", prefix: str = "自检") -> None:
        """Locate the board on screen and self-test the current style.

        Runs after calibration (or on demand): the main window is hidden for a
        moment so it cannot cover the board, the screen is searched, and the
        recognition result is reported — including how many squares are uncertain.
        """
        profile = self.cfg.get("profile")
        if not profile:
            return
        if self.thread is not None and self.thread.isRunning():
            self.say(f"{reason}（自动对弈进行中，跳过自动体检）")
            return
        if not (Path(profile) / "meta.json").is_file():
            self._drop_missing_profile()
            return
        self.say(f"{reason}：正在从屏幕上定位棋盘并识别…")
        # 主窗口自己会挡住棋盘，抓屏前必须让开；用定时器等合成器重绘完。
        self.hide()
        QTimer.singleShot(280, lambda: self._auto_check_grab(prefix))

    def _auto_check_grab(self, prefix: str = "自检") -> None:
        try:
            self._auto_check_impl(prefix)
        finally:
            self.show()
            self.raise_()
            self.activateWindow()

    def _auto_check_impl(self, prefix: str = "自检") -> None:
        profile = self.cfg.get("profile")
        rec, validator = self._make_recognizer()
        min_score = float(self.cfg.get("refine_min_score", 25))
        roi = normalize_roi(self.cfg.get("roi"))

        # 两路都搜，最后按「真实识别质量」选优。
        # 只信旧框附近的结果是错的：棋盘被拖动后，旧框周边仍可能精修出某个
        # 似是而非的区域，一旦采纳就再也不会去全屏找真正的那块。
        candidates: list[tuple[dict, float, str]] = []
        if roi:
            # 当前框本身就是候选：它可能已经是对的，此时任何"重新定位"都只会
            # 把好的框换成差的（用户实测过：框准的反而被自动识别改坏）。
            candidates.append((dict(roi), 0.0, "当前框"))
        if roi:
            try:
                got, score, _ = refine_screen_roi(
                    roi, float(self.cfg.get("refine_pad", 0.30)), min_score, validator)
            except Exception:                          # noqa: BLE001
                got = None
            if got:
                candidates.append((got, score, "原框附近"))
        full, fscore = self._search_board_on_screen(validator, min_score)
        if full:
            candidates.append((full, fscore, "全屏搜索"))

        if not candidates:
            # 失败时把这次抓到的画面存下来：用户打开看一眼就能判断是不是
            # 被别的窗口挡住了（十有八九是这个原因），比反复试快得多。
            snapshot = getattr(self, "_last_grab", None)
            if snapshot is not None:
                try:
                    path = save_debug(snapshot, "auto_check_fail.png")
                    self.say(f"已保存本次抓屏：{path}（打开看看当时屏幕上是什么，"
                             "多半是棋盘被别的窗口挡住了）")
                except Exception:                      # noqa: BLE001
                    pass
            if fscore <= -1e8:
                self.say("自动定位失败：屏幕上没有找到像棋盘的区域。"
                         "请确认棋盘完整露在屏幕上（别被其它窗口挡住、别超出屏幕边缘），"
                         "再点「2. 框定屏幕棋盘」手动框一次。")
            else:
                self.say(f"自动定位失败：屏幕上没找到棋盘（棋盘分 {fscore:.0f}）。"
                         "请确认棋盘完整露在屏幕上，再点「2. 框定屏幕棋盘」手动框一次。")
            return

        style_side = self._style_side(rec)
        best, score, source, best_val = None, -1e9, "", -1e9
        pending: list[tuple[dict, float, str]] = []
        for rect, sc, tag in candidates[:3]:
            val = self._value_of(rec, rect)
            if val > best_val + 1e-6:
                best, score, source, best_val = rect, sc, tag, val
            pending.append((rect, sc, tag))
        # 已经读得干净就别再动它：微调要 2 秒，而且有把好框挪坏的风险。
        if best_val < 0.5:
            for rect, sc, tag in pending[:3]:
                seeded = self._seed_with_style_size(rect, style_side)
                aligned = self._align_to_style(rec, seeded)
                val = self._value_of(rec, aligned)
                if val > best_val + 1e-6:
                    best, score, source, best_val = aligned, sc, tag, val
            if best_val < 0.5 and roi:
                # 几何定位器在低对比棋盘上会偏出上百像素；对「用户给的框」再做一次
                # 更大范围的样式对齐（步长 2，先粗后细），比全屏搜索可靠得多。
                wide = self._align_to_style(rec, roi, reach=40, step=8)
                val = self._value_of(rec, wide)
                if val > best_val + 1e-6:
                    best, score, source, best_val = wide, 0.0, "当前框（扩大对齐）", val
        assert best is not None
        found = best
        if len(candidates) > 1:
            detail = f"识别分 {best_val:.2f}"
            if score > 0:
                detail += f"，棋盘分 {score:.0f}"
            self.say(f"候选 {len(candidates)} 个，采用「{source}」：{found}（{detail}）")

        if roi and max(abs(roi[k] - found[k]) for k in ("x", "y", "w", "h")) <= 2:
            # 一两个像素的差别不值得改配置，也不值得让日志看起来像出过问题。
            found = roi
            self.say(f"棋盘框已确认：{found}（棋盘分 {score:.0f}）")
        elif roi != found:
            self.cfg["roi"] = found
            save_config(self.cfg)
            self.refresh_status()
            if roi:
                self.say(f"棋盘框已自动对齐：{roi} → {found}（棋盘分 {score:.0f}）")
            else:
                self.say(f"已自动找到棋盘：{found}（棋盘分 {score:.0f}）")
        else:
            self.say(f"棋盘框已确认：{found}（棋盘分 {score:.0f}）")

        found = self._align_to_style(rec, found)
        if roi and max(abs(roi[k] - found[k]) for k in ("x", "y", "w", "h")) > 2:
            self.cfg["roi"] = found
            save_config(self.cfg)
            self.refresh_status()
        self._warn_scale_mismatch(rec, found)
        self._report_recognition(profile, found, prefix=prefix)

    @staticmethod
    def _style_side(rec) -> int:
        """样式标定时的棋盘边长（像素）；未知时返回 0。"""
        try:
            roi = rec.meta.get("source_roi") or {}
            return int(min(roi.get("w", 0), roi.get("h", 0)))
        except Exception:                                  # noqa: BLE001
            return 0

    def _seed_with_style_size(self, rect: dict, style_side: int) -> dict:
        """用「样式标定时的边长」重建候选框（中心不变）。

        棋盘窗口大小通常没变，而定位器的边长误差可以到 1%——直接把它当种子，
        后面的 ±4 微调就够不着了。尺寸接近时以样式为准更可靠。
        """
        if style_side < 64:
            return rect
        current = min(rect["w"], rect["h"])
        if not (0.85 <= current / style_side <= 1.15):
            return rect
        cx = rect["x"] + rect["w"] / 2.0
        cy = rect["y"] + rect["h"] / 2.0
        return {"x": int(round(cx - style_side / 2.0)),
                "y": int(round(cy - style_side / 2.0)),
                "w": style_side, "h": style_side}

    def _align_to_style(self, rec, rect: dict, reach: int = 3, step: int = 1) -> dict:
        """Grab around ``rect`` and nudge it to the frame this style matches best.

        The locator is only good to ~2 px, while a fine-stroked style can need 1 px.
        This is the step that turns "框差不多对" into "框正好对" — without it the
        recognition reports a dozen low-confidence squares on a perfectly framed
        board.
        """
        if rec is None:
            return rect
        vr = virtual_screen_rect()
        pad = int(max(rect["w"], rect["h"]) * 0.12) + 8
        x = max(vr["x"], int(rect["x"]) - pad)
        y = max(vr["y"], int(rect["y"]) - pad)
        x2 = min(vr["x"] + vr["w"], int(rect["x"] + rect["w"]) + pad)
        y2 = min(vr["y"] + vr["h"], int(rect["y"] + rect["h"]) + pad)
        if x2 - x < 64 or y2 - y < 64:
            return rect
        try:
            img = grab({"x": x, "y": y, "w": x2 - x, "h": y2 - y}).convert("RGB")
        except Exception:                              # noqa: BLE001
            return rect
        arr = np.asarray(img, np.float32)
        local = {"x": int(rect["x"]) - x, "y": int(rect["y"]) - y,
                 "w": int(rect["w"]), "h": int(rect["h"])}
        threshold = float(self.cfg.get("confidence_threshold", 0.62))
        try:
            aligned, value = align_frame(
                arr, local, lambda crop: rec.quick_score(crop, threshold),
                reach=reach, step=step)
        except Exception:                              # noqa: BLE001
            return rect
        if value is None:
            return rect
        out = {"x": aligned["x"] + x, "y": aligned["y"] + y,
               "w": aligned["w"], "h": aligned["h"]}
        if out != rect:
            self.say(f"棋盘框微调：{rect} → {out}（按识别结果对齐，评分 {value:.2f}）")
        return out

    def _warn_scale_mismatch(self, rec, rect: dict) -> None:
        """样式标定时的棋盘尺寸与当前画面差太多时提醒重标。

        已训练模型（CNN）的样式跨尺寸本来就稳，这时不再劝用户重标，免得误导。
        """
        if getattr(rec, "cnn", None) is not None:
            return
        try:
            source = rec.meta.get("source_roi") or {}
            base = float(min(source.get("w", 0), source.get("h", 0)))
        except Exception:                                  # noqa: BLE001
            return
        current = float(min(rect["w"], rect["h"]))
        if base <= 0 or current <= 0:
            return
        gap = abs(current - base) / base
        if gap > 0.05:
            self.say(f"提示：样式是在 {base:.0f}px 时标的，当前棋盘 {current:.0f}px"
                     f"（差 {gap * 100:.0f}%）。这套棋子对尺寸敏感，"
                     "若下面低置信格偏多，请用「用当前画面标定」重标一次。")

    def _value_of(self, rec, rect: dict) -> float:
        """候选框质量：低置信格越少、平均置信越高，值越大。

        走 `quick_score`（模板口径）而不是 `recognize`：CNN 样式下概率饱和，
        用它打分会让所有候选同分。
        """
        threshold = float(self.cfg.get("confidence_threshold", 0.62))
        try:
            return float(rec.quick_score(grab(rect), threshold))
        except Exception:                                  # noqa: BLE001
            return -1e9

    def _search_board_on_screen(self, validator, min_score: float):
        """Full-screen board search. Returns ``(screen_rect | None, score)``."""
        vr = virtual_screen_rect()
        try:
            img = grab(vr).convert("RGB")
        except Exception as exc:                       # noqa: BLE001
            self.say(f"全屏抓取失败：{exc}")
            return None, -1e9
        self._last_grab = img
        # No validator here: on a fine-stroked style its ±1 snapping pulls the
        # search onto a wrong region. Geometry first, the style decides afterwards
        # in ``_align_to_style``.
        found, score, _ = refine_board_rect(img, None, min_score, None)
        if not found:
            return None, score
        return {
            "x": found["x"] + vr["x"], "y": found["y"] + vr["y"],
            "w": found["w"], "h": found["h"],
        }, score

    def _report_recognition(self, profile: str, roi: dict, prefix: str = "识别") -> int:
        """Recognise ``roi`` and report it. Returns the low-confidence count (-1 on error)."""
        threshold = float(self.cfg.get("confidence_threshold", 0.62))
        try:
            rec = BoardRecognizer(profile)
            grid, conf = rec.recognize(grab(roi), roi)
        except Exception as exc:                       # noqa: BLE001
            self.say(f"{prefix}失败：{exc}")
            return -1
        self.board_label.setPixmap(make_board_pixmap(grid, conf, threshold))
        self.say(f"{prefix}引擎：{rec.engine_name}")
        board = labels_grid_to_board(grid, rec.orientation)
        low = [f"{chr(65 + c)}{8 - r}" for r in range(8) for c in range(8)
               if conf[r][c] < threshold]
        self.say(f"{prefix} FEN：{board.board_fen()}")
        self.say(f"{prefix}低置信格：{', '.join(low) if low else '无'}（{len(low)}/64）")
        if len(low) == 0:
            self.say(f"{prefix}结论：识别正常，0 格低置信，可以直接开始对弈。")
        elif len(low) <= 6:
            # 擦线格在任何一套样式上都会有几个（模板边缘、抗锯齿），只要没读错
            # 棋子就不算问题，报出来让用户自己核对即可。
            self.say(f"{prefix}结论：基本正常（{len(low)} 格擦线），可以开始；"
                     "若这几格恰好有子，请核对棋盘预览。")
        else:
            self.say(f"{prefix}结论：有 {len(low)} 格低置信——样式与当前画面可能不匹配。"
                     "请用「1. 样式标定 / 选择样式 → 用当前画面标定」重标一次。")
        return len(low)

    def select_roi(self) -> None:
        self._roi_picked = False
        dlg = RegionSelectDialog()
        dlg.selected.connect(self.on_roi_selected)
        dlg.exec()
        if not self._roi_picked:
            # 用户取消了框选：别让「框完自动重开」的意图留到下一次。
            self._restart_after_reframe = False
            self.allow_low_confidence = False

    def on_roi_selected(self, rect: dict) -> None:
        self._roi_picked = True
        roi = normalize_roi(rect)
        if not roi:
            QMessageBox.warning(self, "框选无效", "棋盘区域太小，请重新框选")
            return
        self.cfg["roi"] = self.apply_refine(roi)
        save_config(self.cfg)
        self.refresh_status()
        # 重新框定后要重新体检，别让上一轮的低置信模式继续压着。
        self.allow_low_confidence = False
        if self._restart_after_reframe:
            self._restart_after_reframe = False
            self.say("棋盘框已更新，重新开始自动对弈")
            QTimer.singleShot(0, self._restart_auto)

    def _own_window_rect(self) -> dict:
        """本窗口在屏幕上的范围；精修时不许吸附到这块区域里。"""
        g = self.frameGeometry()
        return {"x": g.x(), "y": g.y(), "w": g.width(), "h": g.height()}

    def apply_refine(self, roi: dict) -> dict:
        """Snap a rough frame onto the real board; keep the old one if that fails."""
        if not bool(self.cfg.get("auto_refine", True)):
            self.say(f"棋盘框已设置：{roi}（自动精修已关闭）")
            return roi
        # 先用样式自己判定：框本来就对的话，绝不能让几何定位器把它挪走。
        # （米色/低对比棋盘上定位器会偏一百多像素，而这里只差几像素。）
        rec, _validator = self._make_recognizer()
        if rec is not None:
            aligned = self._align_to_style(rec, roi, reach=6, step=2)
            value = self._value_of(rec, aligned)
            if value >= 0.5:
                if aligned == roi:
                    self.say(f"棋盘框已确认：{roi}（识别分 {value:.2f}，无需调整）")
                else:
                    self.say(f"棋盘框已精修：{roi} → {aligned}"
                             f"（按识别结果对齐，识别分 {value:.2f}）")
                return aligned
        validator = self._make_validator()
        try:
            found, score, rough = refine_screen_roi(
                roi, float(self.cfg.get("refine_pad", 0.30)),
                float(self.cfg.get("refine_min_score", 25)),
                validator,
                exclude=self._own_window_rect(),
            )
        except Exception as exc:                      # screen grab or OpenCV failure
            self.say(f"棋盘框已设置：{roi}（自动精修失败：{exc}）")
            return roi
        if not found:
            if score >= float(self.cfg.get("refine_min_score", 25)):
                # A board was found, just not one that sits where the user framed —
                # moving the frame there would point recognition at the wrong thing.
                self.say(f"棋盘框已设置：{roi}（检测到的棋盘不可用：不在框定范围内，"
                         f"或落在本软件窗口里；保持原框，棋盘分 {score:.0f}）")
            else:
                self.say(f"棋盘框已设置：{roi}（未检测到棋盘，保持原框；棋盘分 {score:.0f}）")
            return roi
        if found == roi:
            self.say(f"棋盘框已确认：{roi}（棋盘分 {score:.0f}，识别已足够清晰，无需调整）")
        else:
            self.say(f"棋盘框已精修：{roi} → {found}（棋盘分 {score:.0f}，原框 {rough:.0f}）")
        rec, _validator = self._make_recognizer()
        return self._align_to_style(rec, self._seed_with_style_size(found, self._style_side(rec)))

    def _make_recognizer(self):
        """当前样式的识别器 + 校验器；样式不可用时返回 ``(None, None)``。"""
        profile = self.cfg.get("profile")
        if not profile:
            return None, None
        try:
            rec = BoardRecognizer(profile)
        except Exception:
            return None, None
        thr = float(self.cfg.get("confidence_threshold", 0.62))
        # The validator ranks *frames*, so it must not use the CNN: a per-style
        # classifier saturates at p=1.0 and every frame would score the same.
        judge = rec if rec.cnn is None else BoardRecognizer(profile, use_cnn=False)
        return rec, recognizer_validator(judge, thr)

    def _make_validator(self):
        """Score a candidate frame by how well the current style recognises it."""
        return self._make_recognizer()[1]

    def refine_roi_clicked(self) -> None:
        roi = normalize_roi(self.cfg.get("roi"))
        if not roi:
            # 没有框也能救：直接全屏找一次，找到就写回。
            self.auto_check_board("没有棋盘框，尝试自动定位")
            return
        self.cfg["roi"] = self.apply_refine(roi)
        save_config(self.cfg)
        self.refresh_status()

    def _engine_ready(self) -> bool:
        """Stockfish 是外部文件，第一次用之前得先跑 download.bat。"""
        raw = self.cfg.get("engine_path") or "engine/stockfish.exe"
        path = Path(raw)
        if not path.is_absolute():
            path = Path(__file__).resolve().parent.parent / path
        if path.is_file():
            return True
        QMessageBox.warning(
            self, "缺少 Stockfish",
            f"没找到引擎文件：\n{path}\n\n"
            "请先运行项目根目录的 download.bat（会自动下载并校验 Stockfish）。")
        return False

    def _require_setup(self) -> tuple[str, dict] | None:
        if not self.cfg.get("profile"):
            QMessageBox.warning(self, "缺少样式", "请先上传棋盘图并完成标定")
            return None
        roi = normalize_roi(self.cfg.get("roi"))
        if not roi:
            QMessageBox.warning(self, "缺少棋盘框", "请先框定屏幕上的棋盘")
            return None
        return self.cfg["profile"], roi

    def test_recognition(self) -> None:
        setup = self._require_setup()
        if not setup:
            return
        profile, roi = setup
        self._report_recognition(profile, roi)

    def start_auto(self) -> None:
        if self.thread is not None and self.thread.isRunning():
            QMessageBox.information(self, "提示", "自动对弈已在运行")
            return
        if not self._engine_ready():
            return
        setup = self._require_setup()
        if not setup:
            return
        profile, roi = setup
        # 传副本：低置信开关只在本次运行生效，不能顺着 save_config 落到 config.json。
        cfg = dict(self.cfg)
        cfg["allow_low_confidence"] = self.allow_low_confidence
        cfg["own_window_rect"] = self._own_window_rect()
        self.thread = QThread(self)
        self.worker = AutoPlayWorker(cfg, profile, roi, self.tuning)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.say)
        self.worker.status.connect(self.on_worker_status)
        self.worker.board_view.connect(self.on_worker_board)
        self.worker.error.connect(self.on_worker_error)
        self.worker.low_confidence.connect(self.on_worker_low_confidence)
        self.worker.finished.connect(self.thread.quit)
        self.thread.start()
        self.say("自动对弈已启动（F12 或 Esc 紧急停止）")

    def _restart_auto(self) -> None:
        """Tear down the finished worker, then start a fresh run."""
        if self.thread is not None:
            if self.thread.isRunning():
                self.thread.quit()
                self.thread.wait(2000)
            self.thread = None
            self.worker = None
        self.start_auto()

    def stop_auto(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.say("已发送停止指令")

    def closeEvent(self, event):
        self.stop_auto()
        if self.thread is not None and self.thread.isRunning():
            self.thread.quit()
            self.thread.wait(3000)
        self.worker = None
        self.thread = None
        super().closeEvent(event)
