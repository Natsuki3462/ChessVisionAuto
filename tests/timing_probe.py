"""独立探针：精修耗时（精确框 / 大框 / 无校验器）。"""
import os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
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


for pid in ("1", "2"):
    rec = BoardRecognizer(f"profiles/{pid}")
    val = recognizer_validator(rec, 0.62)
    for side in (1099, 900, 720, 600):
        canvas, truth = build(pid, side)
        big = {"x": 80, "y": 40, "w": side + 560, "h": side + 340}
        for tag, rough, v in (("精确", dict(truth), val), ("大框", big, val),
                              ("大框(无校验)", big, None)):
            t0 = time.perf_counter()
            refine_board_rect(canvas, rough, validator=v)
            dt = (time.perf_counter() - t0) * 1000
            print(f"  {pid}@{side}px {tag}: {dt:.0f} ms")
