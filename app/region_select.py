"""Full-screen dimmed overlay the user drags to select a screen region."""
from __future__ import annotations

from PyQt6.QtCore import Qt, QRect, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QDialog

from screen import virtual_screen_rect


class RegionSelectDialog(QDialog):
    """Dim the whole desktop and let the user drag a rectangle with the mouse.

    Emits ``selected`` with a rectangle in *screen* coordinates. Escape or a
    rectangle smaller than 40 px cancels.
    """

    selected = pyqtSignal(dict)

    def __init__(self):
        super().__init__(None)
        self.vr = virtual_screen_rect()
        self.setGeometry(self.vr["x"], self.vr["y"], self.vr["w"], self.vr["h"])
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowOpacity(0.35)
        self.setStyleSheet("background-color: #000000;")
        self.start = None
        self.end = None
        self.setCursor(Qt.CursorShape.CrossCursor)

    def mousePressEvent(self, event):
        self.start = event.position().toPoint()
        self.end = self.start
        self.update()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event):
        if self.start is None:
            return
        end = event.position().toPoint()
        rect = QRect(self.start, end).normalized()
        self.start = None
        if rect.width() >= 40 and rect.height() >= 40:
            self.selected.emit({
                "x": self.vr["x"] + rect.left(),
                "y": self.vr["y"] + rect.top(),
                "w": rect.width(),
                "h": rect.height(),
            })
        self.accept()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.reject()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self.start is None or self.end is None:
            return
        p = QPainter(self)
        rect = QRect(self.start, self.end).normalized()
        # 8x8 grid inside the selection: the thing being framed is a chessboard, so
        # lining the cells up is far easier than eyeballing the outer border.
        p.setPen(QPen(QColor(0, 255, 140, 150), 1))
        for i in range(1, 8):
            x = rect.left() + rect.width() * i / 8
            y = rect.top() + rect.height() * i / 8
            p.drawLine(int(x), rect.top(), int(x), rect.bottom())
            p.drawLine(rect.left(), int(y), rect.right(), int(y))
        p.setPen(QPen(QColor(0, 255, 140), 2))
        p.drawRect(rect)
        # Size readout so the user can tell a 400 px board from a 700 px one.
        p.setPen(QPen(QColor(0, 255, 140), 1))
        p.drawText(rect.left() + 6, max(14, rect.top() - 6),
                   f"{rect.width()} × {rect.height()}")
