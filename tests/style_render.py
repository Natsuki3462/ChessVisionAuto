"""离屏渲染标定向导，导出截图用于目视检查布局。"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtWidgets import QApplication
from app.calibration import CalibrationDialog
from common import load_config

app = QApplication(sys.argv)
cfg = load_config()
dlg = CalibrationDialog(None, cfg.get("profile"))
dlg.load_selected_style()      # 载入一个样式，让三栏都有内容
dlg.show()
app.processEvents()
out = os.path.join(ROOT, "captures", "calib_styles.png")
dlg.grab().save(out)
print("saved:", out)
dlg.close()
