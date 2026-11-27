"""独立探针：样式保存/应用后，自动从屏幕找棋盘并自测置信度。

不依赖真实屏幕：把 `ui.grab` 与 `ui.virtual_screen_rect` 换成一块合成桌面，
棋盘用 profiles/2 的原图渲染，验证四种情形：
  1. 没有棋盘框 → 全屏搜到棋盘、写回配置、输出低置信统计
  2. 已有正确棋盘框 → 保持不动、输出统计
  3. 画面上没有棋盘 → 明确失败、不乱改框
  4. 自动对弈进行中 → 跳过体检
"""
import json
import os
import sys
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))

from PIL import Image, ImageDraw

from PyQt6.QtWidgets import QApplication

import ui
from ui import MainWindow

CANVAS = (1700, 1050)
BOARD_SIDE = 720
BOARD_POS = (240, 160)


def build_desktop(with_board: bool) -> Image.Image:
    canvas = Image.new("RGB", CANVAS, (46, 47, 52))
    d = ImageDraw.Draw(canvas)
    d.rectangle((0, 0, CANVAS[0], 64), fill=(230, 231, 235))
    d.rectangle((CANVAS[0] - 260, 64, CANVAS[0], CANVAS[1]), fill=(243, 244, 247))
    if not with_board:
        return canvas
    src = Image.open(os.path.join(ROOT, "profiles", "2", "source.png")).convert("RGB")
    edge = min(src.width, src.height)
    src = src.crop((0, 0, edge, edge)).resize((BOARD_SIDE, BOARD_SIDE), Image.Resampling.LANCZOS)
    canvas.paste(src, BOARD_POS)
    return canvas


def install_screen(canvas: Image.Image) -> None:
    def fake_grab(rect: dict) -> Image.Image:
        x, y = int(rect["x"]), int(rect["y"])
        w, h = int(rect["w"]), int(rect["h"])
        return canvas.crop((x, y, x + w, y + h))

    ui.grab = fake_grab
    ui.virtual_screen_rect = lambda: {"x": 0, "y": 0, "w": CANVAS[0], "h": CANVAS[1]}


def wait(ms: int) -> None:
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def make_window(profile: str, roi: dict | None) -> MainWindow:
    win = MainWindow()
    win.cfg["profile"] = profile
    win.cfg["roi"] = dict(roi) if roi else {}
    win.cfg["auto_refine_on_start"] = False
    win.log_view.clear()
    return win


app = QApplication(sys.argv)

# 绝不能碰真实配置：探针会把 roi/profile 写回去，那是用户的设置。
BASE_CFG = {
    "engine_path": "", "roi": {}, "profile": "",
    "control_mode": "internal", "play_mode": "self_only", "our_side": "auto",
    "start_mode": "auto", "start_turn": "auto", "orientation": "auto",
    "confidence_threshold": 0.62, "auto_refine": True,
    "auto_refine_on_start": False, "refine_pad": 0.3, "refine_min_score": 25,
}
ui.save_config = lambda cfg: None
ui.load_config = lambda: json.loads(json.dumps(BASE_CFG))

profile = os.path.join(ROOT, "profiles", "2")
truth = {"x": BOARD_POS[0], "y": BOARD_POS[1], "w": BOARD_SIDE, "h": BOARD_SIDE}
fails: list[str] = []


def log_of(win: MainWindow) -> str:
    return win.log_view.toPlainText()


print("=== 1. 没有棋盘框 → 全屏搜索 + 自检 ===")
install_screen(build_desktop(True))
win = make_window(profile, None)
win.auto_check_board("样式已就绪")
wait(1200)
text = log_of(win)
print(text)
assert "正在从屏幕上定位棋盘并识别" in text, text
assert "已自动找到棋盘" in text, text
assert "自检低置信格" in text, text
got = win.cfg.get("roi") or {}
drift = max(abs(got.get(k, 0) - truth[k]) for k in ("x", "y", "w", "h")) if got else 999
print(f"  写回的棋盘框: {got}  最大偏差 {drift}px")
assert drift <= 6, f"自动找到的棋盘框偏差 {drift}px"
if "自检结论：识别正常" not in text:
    fails.append(f"自检结论不是「识别正常」：\n{text}")
win.close()

print("\n=== 2. 已有正确棋盘框 → 保持不动 ===")
win = make_window(profile, truth)
win.auto_check_board("样式已就绪")
wait(1200)
text = log_of(win)
print(text)
assert "棋盘框已确认" in text, text
assert win.cfg["roi"] == truth, f"不该改动正确框：{win.cfg['roi']}"
assert "自检结论：识别正常" in text or "自检结论：基本正常" in text, text
win.close()

print("\n=== 3. 画面上没有棋盘 → 明确失败、不改框 ===")
install_screen(build_desktop(False))
win = make_window(profile, None)
win.auto_check_board("样式已就绪")
wait(1200)
text = log_of(win)
print(text)
assert "自动定位失败" in text, text
assert not win.cfg.get("roi"), f"失败时不该写框：{win.cfg.get('roi')}"
win.close()

print("\n=== 4. 自动对弈进行中 → 跳过体检 ===")
install_screen(build_desktop(True))
win = make_window(profile, truth)


class FakeThread:
    def isRunning(self) -> bool:
        return True


win.thread = FakeThread()
win.auto_check_board("样式已就绪")
wait(200)
text = log_of(win)
print(text)
assert "跳过自动体检" in text, text
win.thread = None
win.close()

print("\n=== 5. 「自动识别」按钮 ===")
install_screen(build_desktop(True))
win = make_window("", None)
assert win.btn_auto.text() == "自动识别", win.btn_auto.text()
warned = {}


def fake_warning(parent, title, text, *a, **kw):
    warned["title"] = title
    warned["text"] = text
    return None


ui.QMessageBox.warning = fake_warning
win.log_view.clear()
win.btn_auto.click()
wait(300)
print(f"  无样式时提示: {warned.get('title')}")
assert warned.get("title") == "缺少样式", warned
assert "自动识别" not in log_of(win), "无样式时不该开始抓屏"
win.close()

win = make_window(profile, None)
win.log_view.clear()
win.btn_auto.click()
wait(1400)
text = log_of(win)
print(text)
assert "自动识别：正在从屏幕上定位棋盘并识别" in text, text
assert "自动识别 FEN" in text, text
assert "自动识别低置信格" in text, text
assert "自动识别结论" in text, text
got = win.cfg.get("roi") or {}
drift = max(abs(got.get(k, 0) - truth[k]) for k in ("x", "y", "w", "h")) if got else 999
print(f"  写回的棋盘框: {got}  最大偏差 {drift}px")
assert drift <= 2, f"按钮定位偏差 {drift}px"
win.close()

print("\n=== 6. 棋盘被挪走（旧框指向空白区域）仍能找到 ===")
install_screen(build_desktop(True))
stale = {"x": 1180, "y": 640, "w": 720, "h": 720}     # 棋盘早就不在这里了
win = make_window(profile, stale)
win.log_view.clear()
win.btn_auto.click()
wait(1600)
text = log_of(win)
print(text)
got = win.cfg.get("roi") or {}
drift = max(abs(got.get(k, 0) - truth[k]) for k in ("x", "y", "w", "h")) if got else 999
print(f"  旧框 {stale} -> 新框 {got}  最大偏差 {drift}px")
assert drift <= 2, f"棋盘挪动后没找回来：{got}"
assert "自动识别结论" in text, text
win.close()

print("\n=== 7. 框偏 3px 时按识别结果自动对齐 ===")
install_screen(build_desktop(True))
off = {"x": truth["x"] + 3, "y": truth["y"] + 3, "w": truth["w"] + 3, "h": truth["h"] + 3}
win = make_window(profile, off)
win.log_view.clear()
win.btn_auto.click()
wait(4000)
text = log_of(win)
print(text)
got = win.cfg.get("roi") or {}
drift = max(abs(got.get(k, 0) - truth[k]) for k in ("x", "y", "w", "h")) if got else 999
print(f"  偏 {off} -> {got}  最大偏差 {drift}px")
assert drift <= 2, f"偏 3px 的框没对齐回来：{got}"
assert "自检结论：识别正常" in text or "自动识别结论：识别正常" in text, text
win.close()

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nAUTOCHECK PROBE FAIL")
    sys.exit(1)
print("AUTOCHECK PROBE OK")
