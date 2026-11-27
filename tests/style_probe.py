"""独立样式库探针：验证标定向导左侧样式列表（缩略图/选择/载入重标定）。"""
import os, sys, json
os.environ["QT_QPA_PLATFORM"] = "offscreen"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "app"))
from PyQt6.QtWidgets import QApplication
from app.calibration import CalibrationDialog, list_profiles, profile_thumbnail
from common import load_config

app = QApplication(sys.argv)
cfg = load_config()
print("当前 config.profile =", cfg.get("profile"))

infos = list_profiles()
print("扫描到样式数:", len(infos))
for i in infos:
    print("  -", i["name"], "|", i["created"], "|", i["orientation"], "|", i["path"])

dlg = CalibrationDialog(None, cfg.get("profile"))
print("列表项数:", dlg.list_styles.count())
assert dlg.list_styles.count() == len(infos)

for row in range(dlg.list_styles.count()):
    item = dlg.list_styles.item(row)
    icon = item.icon()
    pm = icon.pixmap(76, 76)
    print(f"  row{row} text={item.text()!r} icon={pm.width()}x{pm.height()} null={pm.isNull()}")
    assert not pm.isNull() and pm.width() == 76

cur = dlg.list_styles.currentRow()
print("默认选中行:", cur, "->", dlg.profiles[cur]["name"])

# 1) 载入重标定
dlg.load_selected_style()
print("载入后 source:", None if dlg.source is None else dlg.source.size,
      "roi:", dlg.roi, "方向:", dlg.combo_orientation.currentData(),
      "表内格子:", sum(1 for r in range(8) for c in range(8) if dlg.table.cellWidget(r, c)))
print("已确认数(应为0):", len(dlg.confirmed))
print("第0行标签:", "".join(dlg.labels_grid[0]))
print("第7行标签:", "".join(dlg.labels_grid[7]))
assert dlg.source is not None and dlg.roi is not None
assert len(dlg.confirmed) == 0
assert sum(1 for r in range(8) for c in range(8) if dlg.table.cellWidget(r, c)) == 64

# 2) 直接使用此样式
dlg.use_selected_style()
print("use_selected_style -> profile_name:", dlg.profile_name, "result_mode:", dlg.result_mode)
assert dlg.result_mode == "selected"
assert os.path.normcase(dlg.profile_name) == os.path.normcase(dlg.profiles[cur]["path"])

dlg.close()
print("STYLE PROBE OK")
