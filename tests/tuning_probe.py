"""独立探针：AI 思考时间等参数是否真的生效。

三部分：
  1. 引擎层：`Stockfish.best_move(board, ms)` 的实际耗时是否跟着 ms 走
  2. 线程层：`AutoPlayWorker._tune()` 是否优先读界面实时值、缺省回落到启动快照
  3. 界面层：改 spinbox 是否同时写进 cfg / tuning，且 worker 拿到的是同一个字典
"""
import json
import os
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

import chess
from PyQt6.QtWidgets import QApplication

import ui
from controller import AutoPlayWorker
from engine import Stockfish

fails: list[str] = []


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {tag}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(tag)


print("=== 1. 引擎：思考时间是否跟着设置走 ===")
cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf-8"))
engine = Stockfish(cfg["engine_path"])
board = chess.Board()
try:
    for ms, low, high in ((0, 0.0, 0.15), (600, 0.45, 0.95), (1500, 1.3, 1.9)):
        t0 = time.perf_counter()
        engine.best_move(board, ms)
        elapsed = time.perf_counter() - t0
        check(f"{ms} ms -> {elapsed * 1000:.0f} ms", low <= elapsed <= high,
              f"期望 {low * 1000:.0f}~{high * 1000:.0f} ms")
finally:
    engine.quit()

print("\n=== 2. worker：实时值优先，缺省回落启动快照 ===")
snap = {"think_ms": 100, "opponent_poll_ms": 400}
worker = AutoPlayWorker(snap, "x", {}, {"think_ms": 2000})
check("实时值生效", worker._tune("think_ms", 0) == 2000, str(worker._tune("think_ms", 0)))
check("未覆盖的键回落快照", worker._tune("opponent_poll_ms", 0) == 400)
check("都没有时用默认值", worker._tune("nope", 7) == 7)
worker2 = AutoPlayWorker(snap, "x", {})
check("不传 tuning 时用快照", worker2._tune("think_ms", 0) == 100)

print("\n=== 3. 界面：改 spinbox 立即写进 cfg 与 tuning ===")
BASE = json.loads(json.dumps(cfg))
ui.save_config = lambda c: None
ui.load_config = lambda: json.loads(json.dumps(BASE))
app = QApplication(sys.argv)
win = ui.MainWindow()

win.spin_think.setValue(1500)
check("cfg.think_ms", win.cfg["think_ms"] == 1500, str(win.cfg["think_ms"]))
check("tuning.think_ms", win.tuning["think_ms"] == 1500, str(win.tuning["think_ms"]))

win.spin_poll.setValue(250)
check("tuning.opponent_poll_ms", win.tuning["opponent_poll_ms"] == 250)

win.combo_wait.setCurrentIndex(win.combo_wait.count() - 1)
check("tuning.opponent_wait_timeout_ms",
      win.tuning["opponent_wait_timeout_ms"] == int(win.combo_wait.currentData()),
      str(win.tuning["opponent_wait_timeout_ms"]))

log = win.log_view.toPlainText()
check("日志提示已生效", "AI 思考时间：1500 ms" in log, log.strip().splitlines()[-1] if log.strip() else "")

# start_auto 传的是同一个字典对象（不是拷贝），否则运行中改了也没用
win.cfg["profile"] = os.path.join(ROOT, "profiles", "my_board")
win.cfg["roi"] = {"x": 65, "y": 325, "w": 664, "h": 664}
# 只验证"传参链路"，绝不能让探针真的去点屏幕：
win.cfg["control_mode"] = "internal"      # 内部推演，不操作外部程序
win.cfg["verification"] = False
win.cfg["play_mode"] = "self_only"
win.cfg["allow_low_confidence"] = True
win._require_setup = lambda: (win.cfg["profile"], win.cfg["roi"])
win.say = lambda *a, **k: None
win.thread = None
try:
    win.start_auto()
    same = win.worker is not None and win.worker.tuning is win.tuning
    check("worker 共享同一个 tuning 字典", same)
    if win.worker is not None:
        check("worker 看到的是最新值", win.worker._tune("think_ms", 0) == 1500)
    win.stop_auto()
    if win.thread is not None:
        win.thread.quit()
        win.thread.wait(3000)
except Exception as exc:                                   # noqa: BLE001
    check("start_auto 未抛异常", False, f"{type(exc).__name__}: {exc}")

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nTUNING PROBE FAIL")
    sys.exit(1)
print("TUNING PROBE OK")
