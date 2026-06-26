from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from editor_window import EditorWindow


def main() -> int:
    app = QApplication(sys.argv)
    window = EditorWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
