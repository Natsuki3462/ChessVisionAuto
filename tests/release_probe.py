"""独立探针：发布前自检（不碰屏幕、不联网）。

1. 仓库里没有个人路径 / 用户名 / 用户数据
2. .gitignore 覆盖运行环境与用户数据
3. 安装器清单完整（SHA256 格式、URL、大小）
4. 安装器脚本可导入且接口齐全
5. 首次运行能只靠默认值启动（config 缺失时的默认引擎路径）
"""
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

fails: list[str] = []


def check(tag: str, ok: bool, detail: str = "") -> None:
    print(f"  {'✓' if ok else '✗'} {tag}" + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(tag)


print("=== 1. 不含个人路径 / 用户数据 ===")
banned = re.compile(r"Natsuki|ChessFloat|AAAbulid|C:\\\\Users\\\\[A-Za-z]", re.IGNORECASE)
hits = []
for path in ROOT.rglob("*"):
    if not path.is_file():
        continue
    if any(part in (".venv", ".cache", "engine", "__pycache__", "captures", "profiles")
           for part in path.parts):
        continue
    if path.suffix.lower() not in {".py", ".md", ".bat", ".json", ".txt", ".html"}:
        continue
    if path.name == "release_probe.py":      # 本文件里的检测词表会自我命中
        continue
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        continue
    for match in banned.finditer(text):
        hits.append(f"{path.relative_to(ROOT)}: {match.group(0)}")
check("源码与文档无个人路径", not hits, "; ".join(hits[:3]))

check("没有遗留 config.json", not (ROOT / "config.json").is_file())
check("profiles 目录为空（仅占位）",
      not [p for p in (ROOT / "profiles").glob("*") if p.name != ".gitkeep"])
check("captures 目录为空（仅占位）",
      not [p for p in (ROOT / "captures").glob("*") if p.name != ".gitkeep"])
check("没有 debug.log", not (ROOT / "debug.log").is_file())

print("\n=== 2. .gitignore 覆盖运行环境与用户数据 ===")
ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
for pattern in (".venv/", "trainer/.venv/", ".cache/", "engine/", "config.json",
                "profiles/*", "captures/*", "__pycache__/"):
    check(f"忽略 {pattern}", pattern in ignore)

print("\n=== 3. 安装器清单 ===")
manifest = json.loads((ROOT / "tools" / "setup" / "manifest.json").read_text(encoding="utf-8"))
engine = manifest["engine"]
check("engine.sha256 是 64 位十六进制", bool(re.fullmatch(r"[0-9a-f]{64}", engine["sha256"])),
      engine["sha256"][:16] + "…")
check("engine.size 合理（>10MB）", engine["size"] > 10 * 1024 * 1024, f"{engine['size']}")
check("engine.urls 非空", len(engine["urls"]) >= 1, f"{len(engine['urls'])} 个源")
check("engine.member 是 .exe", engine["member"].lower().endswith(".exe"), engine["member"])
check("pip 镜像至少 2 个", len(manifest["pip_mirrors"]) >= 2, str(len(manifest["pip_mirrors"])))
check("镜像都是 https", all(u.startswith("https://") for u in manifest["pip_mirrors"]))
check("python 安装包地址存在", bool(manifest["python"]["urls"]))

print("\n=== 4. 安装器脚本接口 ===")
sys.path.insert(0, str(ROOT / "tools" / "setup"))
import setup as installer                                          # noqa: E402

check("有 run_all", callable(getattr(installer, "run_all", None)))
check("有 HTTP Handler", hasattr(installer, "Handler"))
check("有 STATE 结构", isinstance(getattr(installer, "STATE", None), dict)
      and "steps" in installer.STATE)
check("步骤覆盖 环境/依赖/引擎/自检",
      {"env", "deps", "engine", "selftest"} <= {s["id"] for s in installer.STATE["steps"]})
check("能分配端口", isinstance(installer.free_port(8790), int))
check("网页界面存在", (ROOT / "tools" / "setup" / "index.html").is_file())

print("\n=== 5. 首次运行默认值 ===")
from common import DEFAULT_CONFIG                                   # noqa: E402

check("默认引擎路径是相对路径", not Path(DEFAULT_CONFIG["engine_path"]).is_absolute(),
      DEFAULT_CONFIG["engine_path"])
check("默认没有样式", DEFAULT_CONFIG["profile"] == "")
check("默认没有棋盘框", DEFAULT_CONFIG["roi"] == {})
check("默认值含全部必要键",
      {"think_ms", "confidence_threshold", "start_turn", "play_mode"} <= set(DEFAULT_CONFIG))

print()
if fails:
    for item in fails:
        print("FAIL:", item)
    print("\nRELEASE PROBE FAIL")
    sys.exit(1)
print("RELEASE PROBE OK")
