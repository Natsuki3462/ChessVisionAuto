"""真实显示下渲染标定向导（检查中文字体与真实布局），2 秒后自动关闭。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import QApplication
from app.calibration import CalibrationDialog
from common import load_config

app = QApplication(sys.argv)
dlg = CalibrationDialog(None, load_config().get("profile"))
dlg.load_selected_style()
dlg.show()

def shoot():
    out = os.path.join(ROOT, "captures", "calib_styles_real.png")
    dlg.grab().save(out)
    print("saved:", out, dlg.width(), "x", dlg.height())
    dlg.close()

QTimer.singleShot(1200, shoot)
QTimer.singleShot(2000, app.quit)
app.exec()
print("REAL RENDER DONE")
