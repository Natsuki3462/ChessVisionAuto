"""Screen capture helpers (mss) with Windows virtual-desktop bounds."""
from __future__ import annotations

import ctypes
from pathlib import Path

import mss
from PIL import Image

from common import CAPTURES_DIR


def virtual_screen_rect() -> dict:
    """Return full virtual desktop bounds: {x, y, w, h}."""
    u = ctypes.windll.user32
    x = u.GetSystemMetrics(76)  # SM_XVIRTUALSCREEN
    y = u.GetSystemMetrics(77)  # SM_YVIRTUALSCREEN
    w = u.GetSystemMetrics(78)  # SM_CXVIRTUALSCREEN
    h = u.GetSystemMetrics(79)  # SM_CYVIRTUALSCREEN
    return {"x": x, "y": y, "w": w, "h": h}


def grab(rect: dict) -> Image.Image:
    """Grab screen region to PIL RGB image."""
    monitor = {
        "left": int(rect["x"]),
        "top": int(rect["y"]),
        "width": int(rect["w"]),
        "height": int(rect["h"]),
    }
    with mss.mss() as sct:
        raw = sct.grab(monitor)
        return Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")


def save_debug(img: Image.Image, name: str) -> Path:
    path = CAPTURES_DIR / name
    img.save(path)
    return path
