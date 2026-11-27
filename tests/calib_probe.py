"""独立探针：标定向导的新流程。

1. 「用当前画面标定」：**在真实屏幕上用鼠标框选**棋盘，抓下来后按 8×8 切分
   （长宽比例随意），不做自动收紧。
2. 框完用当前样式预填 64 格，并提示低置信格。
3. 「应用为当前标定」：不存进样式库（固定槽位 `_current`），立刻生效。
4. 样式列表右键「删除此样式」：确认后删除并刷新；取消则不删。
"""
import os, sys, shutil, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))

from PIL import Image, ImageDraw, ImageFont
from PyQt6.QtWidgets import QApplication, QMessageBox, QDialog

import calibration
from calibration import CalibrationDialog, list_profiles, profile_thumbnail, TEMP_PROFILE_NAME
from app.ui import MainWindow
from common import PROFILES_DIR
from recognizer import save_profile

app = QApplication(sys.argv)
# 上一轮可能留下临时槽位，先清掉，保证断言干净
shutil.rmtree(PROFILES_DIR / TEMP_PROFILE_NAME, ignore_errors=True)

START = [list("rnbqkbnr"), list("p" * 8)] + [list("." * 8)] * 4 + \
        [list("P" * 8), list("RNBQKBNR")]


def make_board(side=520):
    """画一块合成棋盘（棋子用不同字形，保证可区分），用来当“当前画面”。"""
    img = Image.new("RGB", (side, side), (30, 30, 34))
    d = ImageDraw.Draw(img)
    c = side // 8
    try:
        font = ImageFont.load_default(size=int(c * 0.7))
    except TypeError:
        font = ImageFont.load_default()
    for r in range(8):
        for col in range(8):
            light = (r + col) % 2 == 0
            d.rectangle((col * c, r * c, (col + 1) * c - 1, (r + 1) * c - 1),
                        fill=(214, 214, 186) if light else (120, 150, 92))
            lab = START[r][col]
            if lab != ".":
                color = (25, 25, 25) if lab.isupper() else (245, 245, 245)
                d.text((col * c + c * 0.3, r * c + c * 0.18), lab, fill=color, font=font)
    return img


def wait(ms: int) -> None:
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


messages = []
QMessageBox.information = staticmethod(
    lambda *a, **k: messages.append(("info", a[2] if len(a) > 2 else "")))
QMessageBox.warning = staticmethod(
    lambda *a, **k: messages.append(("warn", a[2] if len(a) > 2 else "")))

board = make_board(520)
calls = {}


def fake_grab(rect):
    calls["rect"] = dict(rect)
    w, h = int(rect["w"]), int(rect["h"])
    return board.resize((w, h), Image.Resampling.LANCZOS)


class FakeSignal:
    def __init__(self):
        self.callbacks = []

    def connect(self, cb):
        self.callbacks.append(cb)

    def emit(self, *args):
        for cb in self.callbacks:
            cb(*args)


class FakePicker:
    """替身全屏框选：模拟「用户在真实棋盘上拖出一块」。"""
    region: dict | None = {"x": 100, "y": 200, "w": 500, "h": 480}
    opened = 0

    def __init__(self):
        FakePicker.opened += 1
        self.selected = FakeSignal()

    def exec(self):
        if FakePicker.region:
            self.selected.emit(FakePicker.region)
        return 1


calibration.grab = fake_grab
calibration.RegionSelectDialog = FakePicker

print("=== 1. 在真实屏幕上用鼠标框选 ===")
dlg = CalibrationDialog()
print(f"  按钮: {dlg.btn_grab.text()!r} / {dlg.btn_apply.text()!r}")
assert dlg.btn_apply.isEnabled() is False, "抓屏前不该能应用"
dlg.grab_from_screen()
wait(600)
print(f"  全屏框选被打开 {FakePicker.opened} 次")
print(f"  grab 收到的屏幕区域: {calls.get('rect')}")
assert FakePicker.opened == 1, "应弹出全屏框选让用户拖"
assert calls.get("rect") == {"x": 100, "y": 200, "w": 500, "h": 480}, calls.get("rect")
assert dlg.source is not None and dlg.source.size == (500, 480), dlg.source.size
assert dlg.roi == {"x": 0, "y": 0, "w": 500, "h": 480}, f"应整幅预选，实际 {dlg.roi}"
assert dlg.btn_apply.isEnabled() is True, "框完应可应用"
hint = dlg.lbl_style_hint.text()
print("  提示行:")
for line in hint.splitlines():
    print("    " + line)
assert "从屏幕框选" in hint and "拖出来" in hint
assert "比例随意" in hint and "不会存进样式库" in hint
print("  ✓ 用真实屏幕框选、整幅预选、按钮启用、提示正确")

print("\n=== 1b. 框选被取消时不动原图 ===")
FakePicker.region = None
dlg_cancel = CalibrationDialog()
dlg_cancel.grab_from_screen()
wait(600)
assert dlg_cancel.source is None, "取消时不该有图"
assert dlg_cancel.btn_apply.isEnabled() is False
FakePicker.region = {"x": 100, "y": 200, "w": 500, "h": 480}
print("  ✓ 取消后不加载任何图")

print("\n=== 2. 手动框出非正方形棋盘（自由比例）===")
rect = {"x": 30, "y": 60, "w": 440, "h": 400}      # 故意不是正方形
dlg.on_rect_selected(rect)
assert dlg.roi == rect, dlg.roi
assert dlg.table.cellWidget(7, 7) is not None
cw = rect["w"] / 8
ch = rect["h"] / 8
print(f"  框: {rect}  单格 {cw:.1f}×{ch:.1f}（宽高不等 → 自由比例生效）")
assert abs(cw - ch) > 1, "这个用例本来就不是正方形"
print("  ✓ 8×8 网格按框等比切分，没有强制正方形")

print("\n=== 3. 应用为当前标定（不存样式）===")
tmp_style = save_profile("tmp_style", board, {"x": 0, "y": 0, "w": 520, "h": 520},
                         START, "white_bottom")
dlg_pre = CalibrationDialog(current_profile=str(tmp_style))
dlg_pre.grab_from_screen()
wait(600)
dlg_pre.on_rect_selected({"x": 0, "y": 0, "w": 500, "h": 480})
print(f"  预填第0行: {''.join(dlg_pre.labels_grid[0])}")
assert dlg_pre.labels_grid == START, "预填应等于当前样式读出的局面"
hint2 = dlg_pre.lbl_style_hint.text()
print("  提示: " + hint2.splitlines()[2])
assert "预填" in hint2 and "置信偏低" in hint2

messages.clear()
dlg_pre.apply_current()
assert messages and "未确认" in messages[-1][1], messages
assert not (PROFILES_DIR / TEMP_PROFILE_NAME).is_dir(), "未确认时不该写入"
print("  ✓ 未确认完 64 格时拒绝应用")

dlg_pre.confirm_all()
assert len(dlg_pre.confirmed) == 64
dlg_pre.apply_current()
temp_dir = PROFILES_DIR / TEMP_PROFILE_NAME
assert temp_dir.is_dir(), "应用后应写入临时槽位"
assert dlg_pre.result_mode == "temporary", dlg_pre.result_mode
assert dlg_pre.profile_name == str(temp_dir)
print(f"  写入: {temp_dir}  result_mode={dlg_pre.result_mode}")
assert TEMP_PROFILE_NAME not in [p["name"] for p in list_profiles()], "临时槽位不该出现在样式库"
print("  ✓ 已应用且未出现在样式库")

print("\n=== 4. 右键删除样式 ===")
tmp_del = save_profile("tmp_del", board, {"x": 0, "y": 0, "w": 520, "h": 520},
                       START, "white_bottom")
dlg3 = CalibrationDialog()
dlg3.reload_profiles()
names = [p["name"] for p in dlg3.profiles]
print(f"  列表: {names}")
assert "tmp_del" in names and TEMP_PROFILE_NAME not in names

QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.No)
dlg3.delete_style(next(p for p in dlg3.profiles if p["name"] == "tmp_del"))
assert tmp_del.is_dir(), "点了取消却删掉了"
print("  ✓ 选「否」时保留")

QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes)
dlg3.delete_style(next(p for p in dlg3.profiles if p["name"] == "tmp_del"))
assert not tmp_del.is_dir(), "确认后没删掉"
assert "tmp_del" not in [p["name"] for p in list_profiles()]
assert "tmp_del" not in [p["name"] for p in dlg3.profiles]
print("  ✓ 确认后删除并刷新列表")

print("\n=== 5. 剩余样式缩略图正常 ===")
for info in dlg3.profiles[:3]:
    pm = profile_thumbnail(info["folder"], info["meta"])
    assert not pm.isNull() and pm.width() == 88
    print(f"  {info['name']}: {pm.width()}x{pm.height()}")

print("\n=== 6. 全屏框选画出 8×8 网格 ===")
from region_select import RegionSelectDialog
from PyQt6.QtCore import QPoint, QRect
from PyQt6.QtGui import QPixmap

picker = RegionSelectDialog()
picker.start = QPoint(100, 100)
picker.end = QPoint(420, 340)
pm = QPixmap(600, 480)
pm.fill()
picker.render(pm)
shot = pm.toImage()
rect = QRect(100, 100, 320, 240)
hits = 0
for i in range(1, 8):
    x = int(rect.left() + rect.width() * i / 8)
    y = int(rect.top() + rect.height() * i / 8)
    c = shot.pixelColor(x, rect.center().y())
    if c.green() > 60 and c.green() > c.red() + 30:
        hits += 1
print(f"  竖向网格线命中 {hits}/7")
assert hits >= 6, f"8×8 网格没画出来（{hits}/7）"
print("  ✓ 框选时能看到 8×8 格子")

print("\n=== 7. 框完没应用就关闭会被拦住 ===")
calibration.grab = fake_grab
calibration.RegionSelectDialog = FakePicker
FakePicker.region = {"x": 100, "y": 200, "w": 500, "h": 480}
dlg_guard = CalibrationDialog()
dlg_guard._pick_region_and_grab()
dlg_guard.confirm_all()
assert dlg_guard._has_unapplied_grab() is True

_pick = {"role": QMessageBox.ButtonRole.AcceptRole}


def fake_exec(self):
    for b in self.buttons():
        if self.buttonRole(b) == _pick["role"]:
            self._fake_clicked = b
            return 0
    self._fake_clicked = None
    return 0


QMessageBox.exec = fake_exec
QMessageBox.clickedButton = lambda self: getattr(self, "_fake_clicked", None)

_pick["role"] = QMessageBox.ButtonRole.RejectRole          # 选「放弃」
dlg_guard.reject()
assert dlg_guard.result() != QDialog.DialogCode.Accepted, "放弃时不该 accept"
print("  ✓ 选「放弃」直接关闭")

_pick["role"] = QMessageBox.ButtonRole.AcceptRole          # 选「应用并关闭」
dlg_guard.reject()
assert dlg_guard.result() == QDialog.DialogCode.Accepted, "应用后应 accept"
assert dlg_guard.result_mode == "temporary"
assert (PROFILES_DIR / TEMP_PROFILE_NAME).is_dir()
print(f"  ✓ 选「应用并关闭」→ result_mode={dlg_guard.result_mode}")

print("\n=== 8. 样式路径失效时启动不崩 ===")
import json
cfg_path = os.path.join(ROOT, "config.json")
backup = open(cfg_path, encoding="utf-8").read()
try:
    cfg = json.loads(backup)
    cfg["profile"] = os.path.join(ROOT, "profiles", "__not_exist__")
    open(cfg_path, "w", encoding="utf-8").write(json.dumps(cfg, ensure_ascii=False, indent=2))
    w2 = MainWindow()
    assert w2.cfg.get("profile") == "", "失效路径应被清空"
    print(f"  启动日志含提示: {'样式已不存在' in w2.log_view.toPlainText()}")
    assert "样式已不存在" in w2.log_view.toPlainText()
    print("  ✓ 自动清空并提示，不崩")
finally:
    open(cfg_path, "w", encoding="utf-8").write(backup)

shutil.rmtree(tmp_style, ignore_errors=True)
shutil.rmtree(PROFILES_DIR / TEMP_PROFILE_NAME, ignore_errors=True)
print("\nCALIB PROBE OK")
