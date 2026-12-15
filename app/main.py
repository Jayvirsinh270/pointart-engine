"""Entry point for the PointArt Engine desktop application."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from app.main_window import MainWindow


def main() -> int:
    """Launch the PointArt Engine PySide6 desktop application."""
    qt_app = QApplication(sys.argv)
    qt_app.setApplicationName("PointArt Engine")
    window = MainWindow()
    window.show()
    return qt_app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
