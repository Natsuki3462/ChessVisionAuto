"""ChessVisionAuto 可视化安装器。

职责：环境检查 → 建虚拟环境 → 装 Python 依赖 → 下载并校验 Stockfish → 自检。

由 `download.bat` 启动，默认开一个本地网页（127.0.0.1）显示进度；也可以
`python tools/setup/setup.py --cli` 纯命令行安装（用于 CI 或排错）。

设计要点：
  * 只依赖标准库 —— 这时虚拟环境还没建好，不能假设任何第三方包存在。
  * 下载支持**断点续传**（HTTP Range + .part 文件）、**镜像回退**、**SHA256 校验**。
  * pip 也做镜像回退（清华 → 阿里 → 中科大 → 官方）。
  * 每一步都可重复执行：已完成的步骤会跳过，不会重复下载。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MANIFEST = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))

VENV = ROOT / ".venv"
VENV_PY = VENV / "Scripts" / "python.exe"
TRAINER_VENV = ROOT / "trainer" / ".venv"
TRAINER_PY = TRAINER_VENV / "Scripts" / "python.exe"
CACHE = ROOT / ".cache"
DL_DIR = CACHE / "dl"

STEPS = [
    ("env", "检查运行环境"),
    ("venv", "创建虚拟环境"),
    ("deps", "安装 Python 依赖"),
    ("engine", "下载并校验 Stockfish"),
    ("config", "生成首次运行配置"),
    ("trainer", "安装训练器（可选）"),
    ("selftest", "自检"),
]

_lock = threading.Lock()
STATE: dict = {
    "steps": [{"id": sid, "title": title, "status": "pending", "detail": ""} for sid, title in STEPS],
    "progress": 0.0,
    "log": [],
    "running": False,
    "done": False,
    "error": None,
    "cancelled": False,
    "started_at": None,
    "finished_at": None,
}
CANCEL = threading.Event()


# --------------------------------------------------------------------- helpers

def log(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    with _lock:
        STATE["log"].append(line)
        del STATE["log"][:-600]
    print(line, flush=True)


def set_step(step_id: str, status: str, detail: str = "") -> None:
    with _lock:
        for step in STATE["steps"]:
            if step["id"] == step_id:
                step["status"] = status
                if detail:
                    step["detail"] = detail
                break
        done = sum(1 for s in STATE["steps"] if s["status"] in ("done", "skipped"))
        STATE["progress"] = round(done / len(STATE["steps"]), 3)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def child_env() -> dict:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PIP_CACHE_DIR"] = str(CACHE / "pip")
    env["TMP"] = str(CACHE / "tmp")
    env["TEMP"] = str(CACHE / "tmp")
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


# ------------------------------------------------------------------- downloads

def download_with_resume(urls: list[str], dest: Path, size: int, digest: str,
                         label: str) -> bool:
    """下载到 dest，支持断点续传、镜像回退与 SHA256 校验。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size == size:
        if sha256_of(dest) == digest:
            log(f"{label} 已存在且校验通过，跳过下载")
            return True
        log(f"{label} 校验不匹配，重新下载")

    part = dest.with_suffix(dest.suffix + ".part")
    for index, url in enumerate(urls, 1):
        for attempt in range(1, 4):
            if CANCEL.is_set():
                return False
            have = part.stat().st_size if part.is_file() else 0
            if have > size:                      # 上次中断留下的坏片段
                part.unlink(missing_ok=True)
                have = 0
            if have == size:
                break
            headers = {"User-Agent": "ChessVisionAuto-Setup/1.0"}
            if have:
                headers["Range"] = f"bytes={have}-"
            log(f"下载 {label}（源 {index}/{len(urls)}，第 {attempt} 次"
                + (f"，从 {human(have)} 续传" if have else "") + "）")
            try:
                request = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(request, timeout=30) as response:
                    mode = "ab" if have and response.status == 206 else "wb"
                    if mode == "wb":
                        have = 0
                    total = int(response.headers.get("Content-Length") or 0) + have
                    with open(part, mode) as handle:
                        while True:
                            if CANCEL.is_set():
                                return False
                            chunk = response.read(1 << 18)
                            if not chunk:
                                break
                            handle.write(chunk)
                            have += len(chunk)
                            if total:
                                pct = min(1.0, have / total)
                                set_step("engine", "running",
                                         f"{label} {pct * 100:.0f}%（{human(have)} / {human(total)}）")
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                log(f"下载中断：{type(exc).__name__}: {exc}")
                time.sleep(1.5 * attempt)
                continue
            if part.is_file() and part.stat().st_size == size:
                break

    if not part.is_file() or part.stat().st_size != size:
        log(f"{label} 下载未完成（{human(part.stat().st_size) if part.is_file() else '0 B'} / {human(size)}）")
        return False

    actual = sha256_of(part)
    if actual != digest:
        log(f"{label} 校验失败：期望 {digest[:16]}…，实际 {actual[:16]}…（文件已删除，请重试）")
        part.unlink(missing_ok=True)
        return False
    part.replace(dest)
    log(f"{label} 下载完成，SHA256 校验通过")
    return True


def pip_install(python: Path, args: list[str], label: str) -> bool:
    """按镜像顺序尝试 pip install，失败自动换源。"""
    for mirror in MANIFEST["pip_mirrors"]:
        if CANCEL.is_set():
            return False
        log(f"{label}：使用源 {mirror}")
        command = [str(python), "-m", "pip", "install",
                   "--disable-pip-version-check", "--no-input",
                   "--retries", "3", "--timeout", "30",
                   "-i", mirror] + args
        try:
            process = subprocess.Popen(
                command, cwd=str(ROOT), env=child_env(),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace", bufsize=1)
        except OSError as exc:
            log(f"{label}：无法启动 pip（{exc}）")
            continue
        tail: list[str] = []
        for line in process.stdout or []:
            line = line.rstrip()
            if not line:
                continue
            tail.append(line)
            del tail[:-40]
            if line.startswith(("Collecting", "Downloading", "Installing", "Successfully")):
                log(f"  {line}")
        process.wait()
        if process.returncode == 0:
            log(f"{label}：完成")
            return True
        log(f"{label}：该源失败（退出码 {process.returncode}）")
        for line in tail[-6:]:
            log(f"  {line}")
    return False


# ----------------------------------------------------------------------- steps

def step_env() -> bool:
    set_step("env", "running", "检查中…")
    log(f"系统：{platform.system()} {platform.release()} {platform.machine()}")
    if platform.system() != "Windows":
        log("本项目依赖 Windows 的窗口/屏幕接口，只能在 Windows 上运行。")
        return False
    if platform.machine().lower() not in ("amd64", "x86_64"):
        log(f"当前架构 {platform.machine()} 不受支持（需要 64 位 Windows）。")
        return False
    if sys.version_info < (3, 10):
        log(f"Python {platform.python_version()} 太旧，需要 3.10 及以上。")
        return False
    log(f"Python {platform.python_version()} ✓")
    free = shutil.disk_usage(ROOT).free
    log(f"剩余磁盘：{human(free)}")
    if free < 2 * 1024 ** 3:
        log("剩余空间不足 2GB，可能装不下。")
        return False
    set_step("env", "done", f"{platform.system()} {platform.release()} / Python {platform.python_version()}")
    return True


def step_venv() -> bool:
    set_step("venv", "running", "创建 .venv …")
    if VENV_PY.is_file():
        log(".venv 已存在，跳过创建")
        set_step("venv", "done", "已存在")
        return True
    log("正在创建虚拟环境（约 10 秒）…")
    result = subprocess.run([sys.executable, "-m", "venv", str(VENV)],
                            cwd=str(ROOT), env=child_env(),
                            capture_output=True, text=True)
    if result.returncode != 0 or not VENV_PY.is_file():
        log(f"创建失败：{(result.stderr or result.stdout or '')[-400:]}")
        return False
    set_step("venv", "done", ".venv")
    return True


def step_deps() -> bool:
    set_step("deps", "running", "安装依赖…")
    ok = pip_install(VENV_PY, ["-r", str(ROOT / "requirements.txt")], "运行依赖")
    if not ok:
        return False
    check = subprocess.run(
        [str(VENV_PY), "-c", "import PyQt6, chess, mss, numpy, PIL, cv2, pyautogui"],
        cwd=str(ROOT), env=child_env(), capture_output=True, text=True)
    if check.returncode != 0:
        log(f"依赖自检失败：{(check.stderr or '')[-300:]}")
        return False
    log("依赖自检通过")
    set_step("deps", "done", "PyQt6 / python-chess / mss / numpy / Pillow / opencv / pyautogui")
    return True


def step_engine() -> bool:
    info = MANIFEST["engine"]
    dest = ROOT / info["dest"]
    if dest.is_file() and dest.stat().st_size > 50 * 1024 * 1024:
        log(f"引擎已存在：{dest.name}（{human(dest.stat().st_size)}），跳过")
        set_step("engine", "done", "已存在")
        return True
    set_step("engine", "running", "下载 Stockfish…")
    archive = DL_DIR / info["archive"]
    if not download_with_resume(info["urls"], archive, info["size"], info["sha256"],
                                info["title"]):
        return False
    log("解压引擎…")
    try:
        with zipfile.ZipFile(archive) as bundle:
            member = info["member"]
            if member not in bundle.namelist():
                member = next(n for n in bundle.namelist() if n.lower().endswith(".exe"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            with bundle.open(member) as src, open(dest, "wb") as out:
                shutil.copyfileobj(src, out)
    except (OSError, zipfile.BadZipFile, StopIteration) as exc:
        log(f"解压失败：{exc}")
        return False
    log(f"引擎就绪：{dest}（{human(dest.stat().st_size)}）")
    set_step("engine", "done", f"{info['title']}，{human(dest.stat().st_size)}")
    return True


def step_config() -> bool:
    set_step("config", "running", "写入默认配置…")
    config_path = ROOT / "config.json"
    if config_path.is_file():
        log("config.json 已存在，保留用户设置")
        set_step("config", "skipped", "已存在")
        return True
    sys.path.insert(0, str(ROOT / "app"))
    try:
        from common import DEFAULT_CONFIG  # 只依赖标准库，可直接导入
        defaults = json.loads(json.dumps(DEFAULT_CONFIG))
    except Exception as exc:                                  # noqa: BLE001
        log(f"读取默认配置失败（{exc}），使用内置副本")
        defaults = {"engine_path": "engine/stockfish.exe", "roi": {}, "profile": ""}
    config_path.write_text(json.dumps(defaults, ensure_ascii=False, indent=2), encoding="utf-8")
    log("已生成 config.json（首次运行状态）")
    set_step("config", "done", "config.json")
    return True


def step_trainer() -> bool:
    if not STATE.get("want_trainer"):
        set_step("trainer", "skipped", "未选择")
        return True
    set_step("trainer", "running", "创建 trainer/.venv …")
    if not TRAINER_PY.is_file():
        result = subprocess.run([sys.executable, "-m", "venv", str(TRAINER_VENV)],
                                cwd=str(ROOT), env=child_env(),
                                capture_output=True, text=True)
        if result.returncode != 0 or not TRAINER_PY.is_file():
            log(f"训练器虚拟环境创建失败：{(result.stderr or '')[-300:]}")
            return False
    ok = pip_install(TRAINER_PY, ["torch", "numpy", "pillow", "onnx"], "训练器依赖")
    if not ok:
        return False
    check = subprocess.run([str(TRAINER_PY), "-c", "import torch, numpy, PIL, onnx"],
                           cwd=str(ROOT), env=child_env(), capture_output=True, text=True)
    if check.returncode != 0:
        log(f"训练器自检失败：{(check.stderr or '')[-300:]}")
        return False
    log("训练器就绪")
    set_step("trainer", "done", "torch (CPU) / numpy / pillow / onnx")
    return True


def step_selftest() -> bool:
    set_step("selftest", "running", "启动 Stockfish 握手…")
    engine = ROOT / "engine" / "stockfish.exe"
    try:
        process = subprocess.Popen([str(engine)], stdin=subprocess.PIPE,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, encoding="utf-8", errors="replace")
        out, _ = process.communicate("uci\nquit\n", timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"引擎启动失败：{exc}")
        return False
    if "uciok" not in (out or ""):
        log("引擎没有正常回应 uciok")
        return False
    version = next((line for line in (out or "").splitlines() if line.startswith("id name")), "Stockfish")
    log(f"引擎握手成功：{version}")
    check = subprocess.run([str(VENV_PY), "-c",
                            "import PyQt6, chess, mss, numpy, PIL, cv2, pyautogui; print('OK')"],
                           cwd=str(ROOT), env=child_env(), capture_output=True, text=True)
    if "OK" not in (check.stdout or ""):
        log("运行依赖导入失败")
        return False
    log("运行依赖导入通过")
    set_step("selftest", "done", version.replace("id name ", ""))
    return True


def run_all(want_trainer: bool) -> None:
    with _lock:
        STATE.update({"running": True, "done": False, "error": None,
                      "cancelled": False, "started_at": time.time(),
                      "want_trainer": want_trainer})
        STATE["log"] = []
        for step in STATE["steps"]:
            step["status"] = "pending"
            step["detail"] = ""
        STATE["progress"] = 0.0
    CANCEL.clear()
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    DL_DIR.mkdir(parents=True, exist_ok=True)

    try:
        for step_id, function in (("env", step_env), ("venv", step_venv),
                                  ("deps", step_deps), ("engine", step_engine),
                                  ("config", step_config), ("trainer", step_trainer),
                                  ("selftest", step_selftest)):
            if CANCEL.is_set():
                log("已取消")
                break
            log(f"—— {dict(STEPS)[step_id]} ——")
            if not function():
                if CANCEL.is_set():
                    log("已取消")
                    break
                set_step(step_id, "error")
                with _lock:
                    STATE["error"] = f"步骤失败：{dict(STEPS)[step_id]}"
                return
        else:
            with _lock:
                STATE["done"] = True
            log("全部完成。双击 run.bat 即可启动。")
    except Exception as exc:                                  # noqa: BLE001
        log(f"安装异常：{type(exc).__name__}: {exc}")
        with _lock:
            STATE["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        with _lock:
            STATE["running"] = False
            STATE["cancelled"] = CANCEL.is_set()
            STATE["finished_at"] = time.time()
            STATE["progress"] = 1.0 if STATE["done"] else STATE["progress"]


# ---------------------------------------------------------------------- web ui

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):        # 静音默认访问日志
        pass

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:            # noqa: N802
        if self.path in ("/", "/index.html"):
            self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            with _lock:
                payload = json.dumps(STATE, ensure_ascii=False).encode("utf-8")
            self._send(200, payload, "application/json; charset=utf-8")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self) -> None:           # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/start":
            if STATE["running"]:
                self._send(409, b'{"error":"running"}', "application/json")
                return
            thread = threading.Thread(target=run_all, args=(bool(body.get("trainer")),),
                                      daemon=True)
            thread.start()
            self._send(200, b'{"ok":true}', "application/json")
        elif self.path == "/api/cancel":
            CANCEL.set()
            log("收到取消请求…")
            self._send(200, b'{"ok":true}', "application/json")
        else:
            self._send(404, b"not found", "text/plain; charset=utf-8")


def free_port(start: int = 8765) -> int:
    for port in range(start, start + 40):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start


def serve() -> int:
    port = free_port()
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}/"
    print(f"安装器已启动：{url}\n（关闭本窗口即退出）", flush=True)
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--webui", action="store_true", help="启动本地网页安装界面（默认）")
    parser.add_argument("--cli", action="store_true", help="纯命令行安装")
    parser.add_argument("--trainer", action="store_true", help="同时安装训练器")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    (CACHE / "tmp").mkdir(parents=True, exist_ok=True)
    if args.cli:
        run_all(args.trainer)
        return 0 if STATE["done"] else 1
    return serve()


if __name__ == "__main__":
    sys.exit(main())
