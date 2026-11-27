"""独立探针：棋盘框自动精修（合成桌面 + 真实棋盘图）。"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
import numpy as np
from PIL import Image
from locate import refine_board_rect, board_score

PROFILE = os.path.join(ROOT, "profiles", "2", "source.png")
board = Image.open(PROFILE).convert("RGB")

def make_desktop(board_side=720, pos=(500, 150), size=(1600, 1000), with_board=True):
    canvas = Image.new("RGB", size, (48, 48, 54))
    from PIL import ImageDraw
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, size[0], 70), fill=(232, 232, 236))          # 顶部工具条
    d.rectangle((size[0] - 210, 70, size[0], size[1]), fill=(245, 245, 248))  # 右侧栏
    d.rectangle((0, 70, 60, size[1]), fill=(120, 120, 128))         # 左侧栏
    if with_board:
        b = board.resize((board_side, board_side), Image.Resampling.LANCZOS)
        canvas.paste(b, pos)
    return canvas

def iou(a, b):
    ax1, ay1 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"] + b["w"], b["y"] + b["h"]
    ix = max(0, min(ax1, bx1) - max(a["x"], b["x"]))
    iy = max(0, min(ay1, by1) - max(a["y"], b["y"]))
    inter = ix * iy
    return inter / (a["w"]*a["h"] + b["w"]*b["h"] - inter)

def show(tag, truth, got, score, rscore):
    if got is None:
        print(f"{tag}: 未找到棋盘 (best={score:.1f}, rough={rscore:.1f})")
        return 0.0
    v = iou(truth, got)
    err = max(abs(got["x"]-truth["x"]), abs(got["y"]-truth["y"]),
              abs(got["w"]-truth["w"]), abs(got["h"]-truth["h"]))
    print(f"{tag}: got={got} 真值={truth} IoU={v:.3f} 最大边误差={err}px score={score:.1f} (原框 {rscore:.1f})")
    return v

truth = {"x": 500, "y": 150, "w": 720, "h": 720}
img = make_desktop()

print("=== 1. 大框（含工具条/侧栏） ===")
v1 = show("大框", truth, *refine_board_rect(img, {"x": 90, "y": 20, "w": 1420, "h": 950}))

print("=== 2. 精确框 ===")
v2 = show("精确框", truth, *refine_board_rect(img, dict(truth)))

print("=== 3. 偏小 12% ===")
small = {"x": truth["x"]+43, "y": truth["y"]+43, "w": truth["w"]-86, "h": truth["h"]-86}
v3 = show("偏小", truth, *refine_board_rect(img, small))

print("=== 4. 偏移 40px（半格错位） ===")
shift = {"x": truth["x"]+40, "y": truth["y"]+40, "w": truth["w"], "h": truth["h"]}
v4 = show("偏移", truth, *refine_board_rect(img, shift))

print("=== 5. 无棋盘画面 ===")
blank = make_desktop(with_board=False)
r5 = refine_board_rect(blank, {"x": 90, "y": 20, "w": 1420, "h": 950})
print("无棋盘:", r5)

print("=== 6. 小棋盘 400px ===")
img6 = make_desktop(board_side=400, pos=(700, 400))
truth6 = {"x": 700, "y": 400, "w": 400, "h": 400}
v6 = show("小棋盘", truth6, *refine_board_rect(img6, {"x": 200, "y": 100, "w": 1200, "h": 800}))

print()
print(f"结论: 大框 IoU={v1:.3f} 精确 IoU={v2:.3f} 偏小 IoU={v3:.3f} 偏移 IoU={v4:.3f} 小棋盘 IoU={v6:.3f}")
ok = v1 > 0.90 and v2 > 0.95 and v3 > 0.90 and v4 > 0.90 and v6 > 0.85 and r5[0] is None
print("LOCATE PROBE", "OK" if ok else "FAIL")
