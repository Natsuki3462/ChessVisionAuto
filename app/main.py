"""Entry point."""
from __future__ import annotations

import sys

from PyQt6.QtWidgets import QApplication

from common import ensure_dirs, get_logger
from ui import MainWindow


def main() -> None:
    ensure_dirs()
    get_logger()
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
