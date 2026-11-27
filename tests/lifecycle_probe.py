"""独立生命周期探针：真实显示窗口，启动->停止->关闭，验证退出码。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from app.ui import MainWindow

app = QApplication(sys.argv)
win = MainWindow()
win.show()
QTimer.singleShot(800, win.start_auto)      # 点“开始自动对弈”
QTimer.singleShot(2000, win.stop_auto)      # 点“停止”
QTimer.singleShot(2800, win.close)          # 关窗 -> closeEvent
code = app.exec()
print("EXIT CODE:", code)
sys.exit(code)
