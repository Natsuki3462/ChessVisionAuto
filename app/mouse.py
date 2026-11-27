"""Three click modes: real cursor, window messages (cursor stays put), internal only."""
from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

import pyautogui

from geometry import square_to_screen

pyautogui.FAILSAFE = False
pyautogui.PAUSE = 0.0

user32 = ctypes.windll.user32


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


WM_MOUSEMOVE = 0x0200
WM_LBUTTONDOWN = 0x0201
WM_LBUTTONUP = 0x0202
GA_ROOT = 2

user32.WindowFromPoint.argtypes = [POINT]
user32.WindowFromPoint.restype = wintypes.HWND
user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetAncestor.restype = wintypes.HWND
user32.ScreenToClient.argtypes = [wintypes.HWND, ctypes.POINTER(POINT)]
user32.ScreenToClient.restype = wintypes.BOOL
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.PostMessageW.restype = wintypes.BOOL


def click_at(x: int, y: int, pause: float = 0.12) -> None:
    pyautogui.moveTo(x, y, duration=0.08)
    pyautogui.click()
    time.sleep(pause)


def click_square(sq, roi: dict, orientation: str, pause: float = 0.12) -> tuple[int, int]:
    """cursor mode: physically move the mouse and click."""
    x, y = square_to_screen(sq, roi, orientation)
    click_at(x, y, pause)
    return x, y


def post_click_at(x: int, y: int, pause: float = 0.08) -> bool:
    """message mode: send click messages to the window under (x, y); cursor does not move."""
    hwnd = user32.WindowFromPoint(POINT(int(x), int(y)))
    if not hwnd:
        return False
    hwnd = user32.GetAncestor(hwnd, GA_ROOT) or hwnd
    client = POINT(int(x), int(y))
    user32.ScreenToClient(hwnd, ctypes.byref(client))
    lparam = ((client.y & 0xFFFF) << 16) | (client.x & 0xFFFF)
    user32.PostMessageW(hwnd, WM_MOUSEMOVE, 0, lparam)
    user32.PostMessageW(hwnd, WM_LBUTTONDOWN, 1, lparam)
    user32.PostMessageW(hwnd, WM_LBUTTONUP, 0, lparam)
    time.sleep(pause)
    return True


def click_square_msg(sq, roi: dict, orientation: str, pause: float = 0.08) -> tuple[int, int]:
    """message mode entry point, same signature as click_square."""
    x, y = square_to_screen(sq, roi, orientation)
    post_click_at(x, y, pause)
    return x, y


def stop_pressed() -> bool:
    """F12 or ESC pressed (checked by polling, no global hook needed)."""
    return bool(user32.GetAsyncKeyState(0x7B) & 0x8000) or bool(user32.GetAsyncKeyState(0x1B) & 0x8000)
