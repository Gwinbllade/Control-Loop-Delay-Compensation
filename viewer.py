"""Переглядач прогонів: дерево runs/, підсумок, графіки, таблиці, порівняння, серія, експорт в Excel.

  python viewer.py               папка runs/ поруч із проєктом
  python viewer.py runs/matrix   інша папка (серія або кілька серій)

Опис -- docs/VIEWER.md. Потрібні PySide6, pandas, matplotlib, openpyxl.
"""

import argparse
import os
import sys

from PySide6.QtWidgets import QApplication

from viewer.style import apply_theme
from viewer.window import MainWindow


def main(argv=None):
    parser = argparse.ArgumentParser(description="Перегляд прогонів і експорт в Excel")
    parser.add_argument("runs_dir", nargs="?", default=None, help="Папка з прогонами (за замовчуванням runs/)")
    args = parser.parse_args(argv)
    runs_dir = args.runs_dir
    if runs_dir is None:
        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
        runs_dir = "runs" if os.path.isdir("runs") else here
    app = QApplication(sys.argv[:1])
    apply_theme(app)
    win = MainWindow(runs_dir)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
