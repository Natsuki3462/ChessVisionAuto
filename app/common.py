"""Shared paths, config and logging for ChessVisionAuto."""
from __future__ import annotations

import ctypes
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"
PROFILES_DIR = ROOT / "profiles"
CAPTURES_DIR = ROOT / "captures"
CACHE_DIR = ROOT / ".cache"

# python-chess piece symbols; "." means empty square
# 首次运行的默认设置。缺字段的老配置也会被补齐，避免 KeyError。
DEFAULT_CONFIG = {
    "engine_path": "engine/stockfish.exe",
    "roi": {},
    "profile": "",
    "control_mode": "message",
    "play_mode": "self_only",
    "our_side": "auto",
    "start_mode": "auto",
    "start_turn": "auto",
    "orientation": "auto",
    "opponent_poll_ms": 400,
    "opponent_wait_timeout_ms": 90000,
    "think_ms": 800,
    "move_delay_ms": 500,
    "select_delay_ms": 500,
    "confidence_threshold": 0.62,
    "promotion": "q",
    "verification": True,
    "max_failures": 2,
    "last_move_log": True,
    "auto_refine": True,
    "auto_refine_on_start": True,
    "refine_pad": 0.3,
    "refine_min_score": 25,
}

LABELS = [".", "P", "N", "B", "R", "Q", "K", "p", "n", "b", "r", "q", "k"]
LABEL_NAMES = {
    ".": "空格",
    "P": "白兵", "N": "白马", "B": "白象", "R": "白车", "Q": "白后", "K": "白王",
    "p": "黑兵", "n": "黑马", "b": "黑象", "r": "黑车", "q": "黑后", "k": "黑王",
}


def ensure_dirs() -> None:
    for p in (PROFILES_DIR, CAPTURES_DIR, CACHE_DIR / "pip", CACHE_DIR / "tmp"):
        p.mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    """默认值 + 磁盘上的配置。文件不存在时顺手写一份默认的。"""
    ensure_dirs()
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if not CONFIG_PATH.exists():
        save_config(cfg)
        return cfg
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError):
        pass
    return cfg


def save_config(cfg: dict) -> None:
    ensure_dirs()
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False


def restart_as_admin() -> bool:
    """Trigger UAC and relaunch this script elevated. Returns False if cancelled/failed."""
    script = Path(sys.argv[0]).resolve()
    ret = ctypes.windll.shell32.ShellExecuteW(
        None, "runas", sys.executable, f'"{script}"', str(ROOT), 1
    )
    return int(ret) > 32


def get_logger(name: str = "cva") -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%H:%M:%S")
    fh = logging.FileHandler(CAPTURES_DIR / "session.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    return logger
