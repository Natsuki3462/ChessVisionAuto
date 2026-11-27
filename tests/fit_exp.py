"""实验：_fit_grid 从不同初始误差恢复到真值边界的能力。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
import numpy as np
from PIL import Image, ImageDraw
from locate import _fit_grid, rank_score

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
    return np.asarray(canvas, np.float32), {"x": pos[0], "y": pos[1], "w": side, "h": side}


for pid in ("2",):
    for side in (1099, 900, 720):
        arr, truth = build(pid, side)
        print(f"\n=== {pid}@{side} 真值 {truth} rank={rank_score(arr, truth):.1f} ===")
        cases = [("原样", 0, 0, 0), ("缩4px", 2, 2, -4), ("缩8px", 4, 4, -8),
                 ("移3px", 3, 3, 0), ("移5px", 5, 5, 0), ("缩2%", 0, 0, -int(side * 0.02))]
        for tag, dx, dy, dw in cases:
            start = {"x": truth["x"] + dx, "y": truth["y"] + dy,
                     "w": truth["w"] + dw, "h": truth["h"] + dw}
            fit = _fit_grid(arr, start)
            if fit is None:
                print(f"  {tag}: 拟合失败")
                continue
            err = max(abs(fit["x"] - truth["x"]), abs(fit["y"] - truth["y"]),
                      abs(fit["w"] - truth["w"]))
            print(f"  {tag}: 拟合={ {k: round(v,1) for k,v in fit.items()} } "
                  f"最大误差={err:.1f}px rank={rank_score(arr, fit):.1f}")
