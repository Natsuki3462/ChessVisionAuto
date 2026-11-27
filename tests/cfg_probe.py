"""独立配置探针：改三个时间控件，验证 config.json 是否落盘。"""
import os, sys, json
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtWidgets import QApplication
from app.ui import MainWindow
import common

app = QApplication(sys.argv)
win = MainWindow()
cfg_path = os.path.join(ROOT, "config.json")
before = json.load(open(cfg_path, encoding="utf-8"))
print("before:", before["opponent_wait_timeout_ms"], before["think_ms"], before["opponent_poll_ms"])

win.combo_wait.setCurrentIndex(3)   # 150 秒
win.spin_think.setValue(0)
win.spin_poll.setValue(0)
app.processEvents()

after = json.load(open(cfg_path, encoding="utf-8"))
print("after :", after["opponent_wait_timeout_ms"], after["think_ms"], after["opponent_poll_ms"])
assert after["opponent_wait_timeout_ms"] == 150000, after["opponent_wait_timeout_ms"]
assert after["think_ms"] == 0
assert after["opponent_poll_ms"] == 0

# 还原
win.combo_wait.setCurrentIndex(0)
win.spin_think.setValue(before["think_ms"])
win.spin_poll.setValue(before["opponent_poll_ms"])
app.processEvents()
restored = json.load(open(cfg_path, encoding="utf-8"))
print("restore:", restored["opponent_wait_timeout_ms"], restored["think_ms"], restored["opponent_poll_ms"])
win.close()
print("CFG PROBE OK")
