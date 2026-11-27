"""独立探针：「精修不许吸附到软件自身窗口」。

场景：屏幕上只有软件自己的棋盘预览（没有真棋盘）。用户框了一块把预览中心盖住的区域，
精修会把它当成目标棋盘。exclude 参数（本窗口范围）必须让这种情况返回 None，
从而保留用户原框。

用假屏幕替代真实抓屏，不依赖当前桌面内容。
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))

from PIL import Image, ImageDraw

import screen
from locate import refine_screen_roi

CANVAS = (1600, 1000)
PREVIEW = {"x": 900, "y": 200, "w": 400, "h": 400}      # 软件自己的预览（像棋盘）
APP_WINDOW = {"x": 880, "y": 60, "w": 700, "h": 700}    # 本软件窗口范围

src = Image.open(os.path.join(ROOT, "profiles", "2", "source.png")).convert("RGB")
edge = min(src.width, src.height)
src = src.crop((0, 0, edge, edge))
fake = Image.new("RGB", CANVAS, (52, 52, 58))
d = ImageDraw.Draw(fake)
d.rectangle((0, 0, CANVAS[0], 40), fill=(228, 228, 232))
fake.paste(src.resize((PREVIEW["w"], PREVIEW["h"]), Image.Resampling.LANCZOS),
           (PREVIEW["x"], PREVIEW["y"]))

screen.virtual_screen_rect = lambda: {"x": 0, "y": 0, "w": CANVAS[0], "h": CANVAS[1]}
screen.grab = lambda rect: fake.crop(
    (int(rect["x"]), int(rect["y"]),
     int(rect["x"]) + int(rect["w"]), int(rect["y"]) + int(rect["h"]))
)

# 用户框住的区域把预览中心盖住了 —— 老逻辑会认为「板子就在框里」。
roi = {"x": 700, "y": 100, "w": 700, "h": 700}
center = (roi["x"] + roi["w"] // 2, roi["y"] + roi["h"] // 2)
print(f"用户框: {roi}  中心 {center}  预览 {PREVIEW}")

print("\n=== 1. 不传 exclude（旧行为） ===")
found, score, _ = refine_screen_roi(roi, 0.30, 25.0, None)
print(f"  结果: {found}  棋盘分 {score:.0f}")
assert found is not None, "这个场景本来就该吸附到预览上（用于证明问题存在）"
inside = (PREVIEW["x"] <= found["x"] + found["w"] / 2 <= PREVIEW["x"] + PREVIEW["w"])
assert inside, f"应吸附到预览范围内，实际 {found}"
print("  ✓ 确实会吸附到软件自己的预览上（问题复现）")

print("\n=== 2. 传 exclude=本窗口（新行为） ===")
found2, score2, _ = refine_screen_roi(roi, 0.30, 25.0, None, exclude=APP_WINDOW)
print(f"  结果: {found2}  棋盘分 {score2:.0f}")
assert found2 is None, f"应该拒绝并保留原框，实际 {found2}"
print("  ✓ 返回 None，界面保留用户原框")

print("\n=== 3. 真棋盘在窗口外时不受影响 ===")
real = {"x": 120, "y": 300, "w": 600, "h": 600}
fake2 = fake.copy()
fake2.paste(src.resize((real["w"], real["h"]), Image.Resampling.LANCZOS),
            (real["x"], real["y"]))
screen.grab = lambda rect: fake2.crop(
    (int(rect["x"]), int(rect["y"]),
     int(rect["x"]) + int(rect["w"]), int(rect["y"]) + int(rect["h"]))
)
roi2 = {"x": 80, "y": 260, "w": 700, "h": 700}
found3, score3, _ = refine_screen_roi(roi2, 0.30, 25.0, None, exclude=APP_WINDOW)
print(f"  结果: {found3}  棋盘分 {score3:.0f}")
assert found3 is not None, "窗口外的真棋盘必须仍能吸附"
err = max(abs(found3[k] - real[k]) for k in ("x", "y", "w", "h"))
print(f"  最大边误差 {err}px")
assert err <= 3, f"误差过大 {err}px"
print("  ✓ 正常吸附，排除规则没有误伤")

print("\nEXCLUDE PROBE OK")
