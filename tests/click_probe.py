"""Independent diagnostic: compare cursor vs window-message clicks.

Creates a temporary always-on-top Qt window, clicks its center with both
methods, and reports whether the window actually received each click.
Not part of the application UI.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QMainWindow

from mouse import click_at, post_click_at


class ProbeWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("click probe (closes automatically)")
        self.setWindowFlags(self.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        self.setGeometry(200, 150, 400, 300)
        self.presses = 0

    def mousePressEvent(self, event):
        self.presses += 1
        super().mousePressEvent(event)


def pump(app: QApplication, ms: int) -> None:
    end = time.time() + ms / 1000.0
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def main() -> None:
    app = QApplication([])
    w = ProbeWindow()
    w.show()
    pump(app, 300)

    x = w.x() + w.width() // 2
    y = w.y() + w.height() // 2
    print(f"probe window at ({w.x()},{w.y()}) {w.width()}x{w.height()}, target ({x},{y})", flush=True)

    before = w.presses
    click_at(x, y, pause=0.2)
    pump(app, 500)
    cursor_hits = w.presses - before
    print(f"cursor mode: {cursor_hits} click event(s) received", flush=True)

    before = w.presses
    found = post_click_at(x, y, pause=0.2)
    pump(app, 500)
    message_hits = w.presses - before
    print(f"message mode: target_window_found={found}, {message_hits} click event(s) received", flush=True)

    print("RESULT:", flush=True)
    print(f"  cursor works   : {'YES' if cursor_hits > 0 else 'NO'}", flush=True)
    print(f"  message works  : {'YES' if message_hits > 0 else 'NO'}", flush=True)

    w.close()
    app.quit()


if __name__ == "__main__":
    main()
