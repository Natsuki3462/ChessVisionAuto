"""验证：用「当前画面」标定后，识别当前画面是否能 0 错（新模板生成策略）。"""
import os, sys, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
import numpy as np
from PIL import Image
from recognizer import BoardRecognizer, save_profile

START = [list("rnbqkbnr"), list("p" * 8)] + [list("." * 8)] * 4 + \
        [list("P" * 8), list("RNBQKBNR")]

live = Image.open(os.path.join(ROOT, "captures", "diag_exact_696.png")).convert("RGB")
roi = {"x": 0, "y": 0, "w": live.width, "h": live.height}
folder = save_profile("selfcal", live, roi, START, "white_bottom")
rec = BoardRecognizer(folder)


def check(tag, img):
    g, conf = rec.recognize(img)
    flat = [v for row in conf for v in row]
    wrong = [(f"{chr(65+c)}{8-r}", START[r][c], g[r][c])
             for r in range(8) for c in range(8) if g[r][c] != START[r][c]]
    print(f"  {tag:14s} 错判 {len(wrong):2d}/64  低置信 {sum(1 for v in flat if v<0.62):2d}/64")
    for w in wrong[:6]:
        print(f"      {w[0]}: 应 {w[1]} 得 {w[2]}")
    return len(wrong)


w0 = check("原样", live)
pad = 4
a = np.asarray(live, np.float32)
p = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
for d in (1, 2, 3):
    check(f"偏移{d}px", Image.fromarray(p[pad-d:pad-d+live.height, pad-d:pad-d+live.width].astype(np.uint8)))
for f in (0.97, 1.03):
    s = int(live.width * f)
    check(f"缩放{f:.2f}", live.resize((s, s), Image.Resampling.LANCZOS))
print()
print("SELFCAL OK" if w0 == 0 else f"SELFCAL FAIL ({w0})")
