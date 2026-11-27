"""真实屏幕端到端：显示一张 600px 棋盘窗口，用「大框」去精修，比对真值。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication, QLabel
from locate import refine_screen_roi

BOARD = os.path.join(ROOT, "profiles", "2", "source.png")

app = QApplication(sys.argv)
lbl = QLabel()
pm = QPixmap(BOARD).scaled(600, 600)
lbl.setPixmap(pm)
lbl.setWindowFlags(lbl.windowFlags() | lbl.windowFlags().__class__.WindowStaysOnTopHint)
lbl.move(420, 260)
lbl.show()

def iou(a, b):
    ix = max(0, min(a["x"]+a["w"], b["x"]+b["w"]) - max(a["x"], b["x"]))
    iy = max(0, min(a["y"]+a["h"], b["y"]+b["h"]) - max(a["y"], b["y"]))
    inter = ix * iy
    return inter / (a["w"]*a["h"] + b["w"]*b["h"] - inter)

def run():
    g = lbl.geometry()
    truth = {"x": g.x(), "y": g.y(), "w": g.width(), "h": g.height()}
    loose = {"x": truth["x"]-260, "y": truth["y"]-200,
             "w": truth["w"]+520, "h": truth["h"]+400}
    print("真值:", truth)
    print("大框:", loose)
    found, score, rough = refine_screen_roi(loose)
    if not found:
        print("未找到，分数", score)
    else:
        print(f"精修: {found}  IoU={iou(truth, found):.3f}  棋盘分={score:.1f} 原框分={rough:.1f}")
    # 再用精确框测一次，确认不会劣化
    found2, score2, rough2 = refine_screen_roi(truth)
    print(f"精确框精修: {found2}  IoU={iou(truth, found2):.3f}  分数={score2:.1f}")
    lbl.close()
    app.quit()

QTimer.singleShot(900, run)
QTimer.singleShot(4000, app.quit)
app.exec()
