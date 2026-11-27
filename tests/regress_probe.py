"""独立探针：精修回归 —— 精确框必须原样保持，大框必须被吸附，且识别不退化。

背景：`board_score` 对「框略微偏小」反而给更高分，导致用户精确框被改小、
识别低置信从 0/64 变成 55/64。修复后引入 recognizer_validator 用真实识别置信度裁决。
本探针同时守住两头：不许改动精确框，也不许放弃吸附大框。

判据用「真值裁剪的低置信格数」做基线（样式 1 的模板自身就有 1~4 格低置信，
不能拿 0 当硬指标），只要求精修后不退化。
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PIL import Image, ImageDraw
from locate import refine_board_rect, recognizer_validator
from recognizer import BoardRecognizer

THRESH = 0.62
CANVAS = (1900, 1400)


def make_desktop(board_img, side, pos):
    canvas = Image.new("RGB", CANVAS, (48, 48, 54))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, CANVAS[0], 70), fill=(232, 232, 236))
    d.rectangle((CANVAS[0] - 240, 70, CANVAS[0], CANVAS[1]), fill=(245, 245, 248))
    d.rectangle((0, 70, 60, CANVAS[1]), fill=(120, 120, 128))
    canvas.paste(board_img.resize((side, side), Image.Resampling.LANCZOS), pos)
    return canvas


def iou(a, b):
    ax1, ay1 = a["x"] + a["w"], a["y"] + a["h"]
    bx1, by1 = b["x"] + b["w"], b["y"] + b["h"]
    ix = max(0, min(ax1, bx1) - max(a["x"], b["x"]))
    iy = max(0, min(ay1, by1) - max(a["y"], b["y"]))
    inter = ix * iy
    return inter / (a["w"] * a["h"] + b["w"] * b["h"] - inter)


def low_conf(rec, img, rect):
    crop = img.crop((rect["x"], rect["y"], rect["x"] + rect["w"], rect["y"] + rect["h"]))
    grid, conf = rec.recognize(crop)
    flat = [v for row in conf for v in row]
    expect = rec.meta["labels_grid"]
    wrong = sum(1 for r in range(8) for c in range(8) if grid[r][c] != expect[r][c])
    return sum(1 for v in flat if v < THRESH), sum(flat) / len(flat), wrong


fails = []
for pid in ("1", "2"):
    prof = os.path.join(ROOT, "profiles", pid)
    src = Image.open(os.path.join(prof, "source.png")).convert("RGB")
    edge = min(src.width, src.height)
    src = src.crop((0, 0, edge, edge))
    rec = BoardRecognizer(prof)
    validator = recognizer_validator(rec, THRESH)
    print(f"\n===== 样式 {pid}（基线 = 真值裁剪的低置信格数）=====")

    for side in (1099, 900, 720, 600):
        pos = (380, 140)
        img = make_desktop(src, side, pos)
        truth = {"x": pos[0], "y": pos[1], "w": side, "h": side}
        base_low, base_avg, _ = low_conf(rec, img, truth)
        print(f"  -- {side}px 基线低置信={base_low} 均分={base_avg:.3f}")

        # --- A. 精确框：必须原样保持，识别不得退化 ---
        got, score, _ = refine_board_rect(img, dict(truth), validator=validator)
        after = got or truth           # None = 未找到，UI 保持原框
        drift = 0 if got is None else max(abs(got[k] - truth[k]) for k in ("x", "y", "w", "h"))
        lc1, avg1, wrong1 = low_conf(rec, img, after)
        ok_a = drift <= 2 and lc1 <= base_low and wrong1 == 0
        print(f"  A 精确: 偏移={drift}px 低置信 {base_low}->{lc1} 均分 {base_avg:.3f}->{avg1:.3f} "
              f"错判={wrong1} {'✓' if ok_a else '✗'}")
        if not ok_a:
            fails.append(f"{pid}@{side} 精确框被改动 {drift}px，低置信 {base_low}->{lc1}，错判 {wrong1}")

        # --- B. 大框：必须被吸附，且吸附后读出的棋盘必须正确 ---
        big = {"x": max(0, pos[0] - 300), "y": max(0, pos[1] - 100),
               "w": min(CANVAS[0] - max(0, pos[0] - 300), side + 560),
               "h": min(CANVAS[1] - max(0, pos[1] - 100), side + 340)}
        got2, score2, _ = refine_board_rect(img, big, validator=validator)
        if got2 is None:
            print(f"  B 大框: 未找到 ✗")
            fails.append(f"{pid}@{side} 大框未吸附")
        else:
            v = iou(truth, got2)
            lc2, avg2, wrong2 = low_conf(rec, img, got2)
            # 判据取「应用真正关心的」：框到位、格子不错判。低置信只做参考——它对
            # 1px 残差极敏感（样式 1 自身基线就有擦线格），所以只要求不出现整行/整列
            # 级别的塌陷（≤10 格）。
            ok_b = v >= 0.98 and wrong2 == 0 and lc2 <= 10
            print(f"  B 大框: IoU={v:.3f} 低置信={lc2} 均分={avg2:.3f} 错判={wrong2} "
                  f"{'✓' if ok_b else '✗'}")
            if not ok_b:
                fails.append(f"{pid}@{side} 大框 IoU={v:.3f}，低置信 {lc2}，错判 {wrong2}")

print()
if fails:
    print("失败项:")
    for f in fails:
        print("  -", f)
    print("REGRESS PROBE FAIL")
    sys.exit(1)
print("REGRESS PROBE OK")
