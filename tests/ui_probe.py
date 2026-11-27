"""独立界面探针：无显示环境下实例化主窗口，列出控件与当前取值。"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from PyQt6.QtWidgets import QApplication, QComboBox, QSpinBox, QPushButton, QLabel
from app.ui import MainWindow

app = QApplication(sys.argv)
win = MainWindow()

print("=== 下拉框 ===")
for c in win.findChildren(QComboBox):
    items = [c.itemText(i) for i in range(c.count())]
    print(f"  [{c.currentText()}]  ->  {items}")

print("=== 数值框 ===")
for s in win.findChildren(QSpinBox):
    print(f"  [{s.value()}{s.suffix()}]  range=({s.minimum()}..{s.maximum()})")

print("=== 按钮 ===")
for b in win.findChildren(QPushButton):
    print(f"  {b.text()}")

print("=== 标签(非空) ===")
print("  " + " | ".join(l.text() for l in win.findChildren(QLabel) if l.text().strip())[:400])

win.close()
print("PROBE OK")
