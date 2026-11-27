"""独立探针：开局「识别质量过低」弹窗与低置信模式。

验证三件事：
  1. 弹窗有三个按钮（以低置信模式继续 / 重新框定棋盘 / 停止），文案与角色正确。
  2. 未开低置信模式时，worker 发出 low_confidence 信号（而不是 error），然后结束。
  3. 开了低置信模式时，worker 不再发 low_confidence，而是继续往下走。
"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))

from PIL import Image
from PyQt6.QtWidgets import QApplication, QMessageBox

import controller
from controller import AutoPlayWorker
from app.ui import MainWindow

app = QApplication(sys.argv)
win = MainWindow()

# ---------- 1. 弹窗结构 ----------
box, btn_continue, btn_reframe = win._low_confidence_box(15)
texts = [b.text() for b in box.buttons()]
roles = {b.text(): box.buttonRole(b) for b in box.buttons()}
print("=== 1. 弹窗 ===")
print(f"  标题: {box.windowTitle()}")
print(f"  正文: {box.text()}")
print(f"  按钮: {texts}")
assert box.windowTitle() == "自动走子已暂停"
# 按钮的排布顺序由 Qt 样式决定，这里只校验集合、文案与角色。
assert set(texts) == {"以低置信模式继续", "重新框定棋盘", "停止"}, texts
assert roles["以低置信模式继续"] == QMessageBox.ButtonRole.AcceptRole
assert roles["重新框定棋盘"] == QMessageBox.ButtonRole.ActionRole
assert roles["停止"] == QMessageBox.ButtonRole.RejectRole
assert box.defaultButton().text() == "停止", "回车应落在「停止」"
assert "低置信模式" in box.informativeText()
print("  ✓ 三个按钮 / 角色 / 文案正确，回车默认「停止」")

# ---------- 2/3. worker 分支 ----------
class StubRecognizer:
    orientation = "white_bottom"

    def __init__(self, _path):
        pass

    def recognize(self, _img, _roi=None):
        grid = [["." for _ in range(8)] for _ in range(8)]
        conf = [[0.20 for _ in range(8)] for _ in range(8)]   # 64 格全部低置信
        return grid, conf


class StubEngine:
    def __init__(self, _path):
        pass

    def quit(self):
        pass


def run_worker(allow_low: bool):
    controller.BoardRecognizer = StubRecognizer
    controller.Stockfish = StubEngine
    controller.grab = lambda _roi: Image.new("RGB", (96, 96), (30, 30, 30))
    controller.save_debug = lambda _img, _name: None
    cfg = {
        "engine_path": "x", "control_mode": "message", "play_mode": "self_only",
        "our_side": "auto", "start_mode": "auto", "start_turn": "auto",
        "orientation": "auto", "confidence_threshold": 0.62,
        "auto_refine_on_start": False, "think_ms": 1, "move_delay_ms": 1,
        "select_delay_ms": 1, "verification": False, "max_failures": 2,
        "opponent_poll_ms": 50, "opponent_wait_timeout_ms": 1000,
        "allow_low_confidence": allow_low,
    }
    events = []
    worker = AutoPlayWorker(cfg, os.path.join(ROOT, "profiles", "1"),
                            {"x": 0, "y": 0, "w": 96, "h": 96})
    worker.low_confidence.connect(lambda n: events.append(("low", n)))
    worker.error.connect(lambda t: events.append(("error", t)))
    worker.log.connect(lambda t: events.append(("log", t)))
    worker.finished.connect(lambda: events.append(("finished",)))
    worker.run()
    return events


print("=== 2. 未开低置信模式 ===")
events = run_worker(False)
kinds = [e[0] for e in events]
low = [e[1] for e in events if e[0] == "low"]
print(f"  信号序列: {kinds}")
print(f"  low_confidence 载荷: {low}")
assert low == [64], f"应发出 64，实际 {low}"
assert "error" not in kinds, "不应该再走旧的 error 弹窗"
assert kinds[-1] == "finished"
print("  ✓ 发出 low_confidence(64) 并结束，未触发 error")

print("=== 3. 开了低置信模式 ===")
events = run_worker(True)
kinds = [e[0] for e in events]
logs = [e[1] for e in events if e[0] == "log"]
print(f"  信号序列: {kinds}")
print(f"  相关日志: {[t for t in logs if '低置信' in t]}")
assert "low" not in kinds, "开了低置信模式后不应再弹窗"
assert any("低置信模式" in t for t in logs), "应记录低置信模式已启用"
print("  ✓ 不再弹窗，改为记录日志后继续")

# ---------- 4. 开关不落盘 ----------
import json
saved = json.loads(open(os.path.join(ROOT, "config.json"), encoding="utf-8").read())
print("=== 4. 开关不写进 config.json ===")
print(f"  config.json 是否含 allow_low_confidence: {'allow_low_confidence' in saved}")
assert "allow_low_confidence" not in saved
print("  ✓ 低置信模式只是会话内开关，没有污染配置文件")

# ---------- 5. 点按钮之后的行为 ----------
print("=== 5. 点按钮之后的走向 ===")


class FakeBox:
    """替身弹窗：不真的显示，直接给出「用户点了哪个按钮」。"""

    def __init__(self, choice):
        self.choice = choice

    def exec(self):
        pass

    def clickedButton(self):
        return self.choice


def click(choice_name: str):
    win._restart_after_reframe = False
    win.allow_low_confidence = False
    box, bc, br = win._low_confidence_box(15)
    choice = {"继续": bc, "重框": br, "停止": None}[choice_name]
    win._low_confidence_box = lambda _low: (FakeBox(choice), bc, br)
    called = []
    win._restart_auto = lambda: called.append("restart")
    win.select_roi = lambda: called.append("reframe")
    win.on_worker_low_confidence(15)
    app.processEvents()          # 让 QTimer.singleShot(0, ...) 真正执行
    return win.allow_low_confidence, win._restart_after_reframe, called


allow, _, called = click("继续")
print(f"  「以低置信模式继续」→ allow_low_confidence={allow} 动作={called}")
assert allow is True and called == ["restart"]

allow, reframe, called = click("重框")
print(f"  「重新框定棋盘」→ allow_low_confidence={allow} 待重开={reframe} 动作={called}")
assert allow is False and reframe is True and called == ["reframe"]

allow, reframe, called = click("停止")
print(f"  「停止」→ allow_low_confidence={allow} 待重开={reframe} 动作={called}")
assert allow is False and reframe is False and called == []
print("  ✓ 三个按钮各自走向正确")

print()
print("LOWCONF PROBE OK")
