"""调试：显示棋盘窗口，抓大框画面，打印粗候选与分数。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import QApplication, QLabel
import numpy as np
from screen import grab
import locate

BOARD = os.path.join(ROOT, "profiles", "2", "source.png")
app = QApplication(sys.argv)
lbl = QLabel(); lbl.setPixmap(QPixmap(BOARD).scaled(600, 600))
lbl.setWindowFlags(lbl.windowFlags().__class__.WindowStaysOnTopHint)
lbl.move(420, 260); lbl.show()

def run():
    g = lbl.geometry()
    truth = {"x": g.x(), "y": g.y(), "w": g.width(), "h": g.height()}
    loose = {"x": truth["x"]-260, "y": truth["y"]-200, "w": truth["w"]+520, "h": truth["h"]+400}
    img = grab(loose)
    img.save(os.path.join(ROOT, "captures", "debug_loose.png"))
    arr = np.asarray(img, np.float32)
    print("crop", arr.shape, "truth in crop:",
          {"x": truth["x"]-loose["x"], "y": truth["y"]-loose["y"], "w": truth["w"], "h": truth["h"]})
    rel = {"x": truth["x"]-loose["x"], "y": truth["y"]-loose["y"], "w": truth["w"], "h": truth["h"]}
    print("score(truth-in-crop) =", round(locate.board_score(arr, rel), 1))
    cands = locate._coarse_candidates(arr)
    print("候选数:", len(cands))
    for c in cands:
        print("   ", c, "score", round(locate.board_score(arr, c), 1))
    print("refine ->", locate.refine_board_rect(img, rel))
    lbl.close(); app.quit()

QTimer.singleShot(900, run)
QTimer.singleShot(6000, app.quit)
app.exec()
