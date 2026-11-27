"""实验：对比「无校验器」与「有校验器」两条精修路径在精确框/大框上的表现。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
import numpy as np
from PIL import Image, ImageDraw
from locate import refine_board_rect, recognizer_validator
from recognizer import BoardRecognizer

CANVAS = (1900, 1400)


def build(pid, side, pos=(380, 140)):
    src = Image.open(f"profiles/{pid}/source.png").convert("RGB")
    e = min(src.width, src.height)
    src = src.crop((0, 0, e, e))
    canvas = Image.new("RGB", CANVAS, (48, 48, 54))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, CANVAS[0], 70), fill=(232, 232, 236))
    d.rectangle((CANVAS[0] - 240, 70, CANVAS[0], CANVAS[1]), fill=(245, 245, 248))
    d.rectangle((0, 70, 60, CANVAS[1]), fill=(120, 120, 128))
    canvas.paste(src.resize((side, side), Image.Resampling.LANCZOS), pos)
    return canvas, {"x": pos[0], "y": pos[1], "w": side, "h": side}


def iou(a, b):
    ax1, ay1 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"] + b["w"], b["y"] + b["h"]
    ix = max(0, min(ax1, bx1) - max(a["x"], b["x"]))
    iy = max(0, min(ay1, by1) - max(a["y"], b["y"]))
    inter = ix * iy
    return inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter)


def stats(rec, canvas, rect):
    crop = canvas.crop((rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]))
    g, conf = rec.recognize(crop)
    flat = [v for row in conf for v in row]
    expect = rec.meta["labels_grid"]
    wrong = sum(1 for r in range(8) for c in range(8) if g[r][c] != expect[r][c])
    return sum(1 for v in flat if v < 0.62), wrong


for pid in ("1", "2"):
    rec = BoardRecognizer(f"profiles/{pid}")
    validator = recognizer_validator(rec, 0.62)
    print(f"\n===== 样式 {pid} =====")
    for side in (1099, 900, 720, 600):
        canvas, truth = build(pid, side)
        big = {"x": max(0, truth["x"] - 300), "y": max(0, truth["y"] - 100),
               "w": min(CANVAS[0] - max(0, truth["x"] - 300), side + 560),
               "h": min(CANVAS[1] - max(0, truth["y"] - 100), side + 340)}
        for tag, v in (("无校验器", None), ("有校验器", validator)):
            got, score, _ = refine_board_rect(canvas, dict(truth), validator=v)
            g1 = got or truth
            a_low, a_wrong = stats(rec, canvas, g1)
            got2, score2, _ = refine_board_rect(canvas, big, validator=v)
            if got2 is None:
                print(f"  {side}px {tag}: 大框未找到")
                continue
            b_low, b_wrong = stats(rec, canvas, got2)
            print(f"  {side}px {tag}: 精确框IoU={iou(g1, truth):.3f} 低置信={a_low} 错判={a_wrong} | "
                  f"大框IoU={iou(got2, truth):.3f} 低置信={b_low} 错判={b_wrong}")
