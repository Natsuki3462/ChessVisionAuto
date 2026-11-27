"""独立 ROI 体检：截取当前框定区域做识别，只输出数值，不导出图片。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from common import load_config
from screen import grab
from recognizer import BoardRecognizer

cfg = load_config()
roi = cfg["roi"]
print("ROI:", roi)
img = grab(roi)
rec = BoardRecognizer(cfg["profile"])
grid, conf = rec.recognize(img)
thr = float(cfg.get("confidence_threshold", 0.62))
low = [(r, c, round(conf[r][c], 2), grid[r][c]) for r in range(8) for c in range(8) if conf[r][c] < thr]
print("低置信格数:", len(low))
for item in low[:10]:
    print("   ", item)
print("识别到的棋子总数:", sum(1 for row in grid for v in row if v != "."))
