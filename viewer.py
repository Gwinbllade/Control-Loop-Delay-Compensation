"""Run viewer: runs/ tree, summary, plots, tables, comparison, series, export to Excel.

  python viewer.py               the runs/ folder next to the project
  python viewer.py runs/matrix   another folder (a series or several series)

Description -- docs/VIEWER.md. Requires PySide6, pandas, matplotlib, openpyxl.
"""

import argparse
import os
import sys

from PySide6.QtWidgets import QApplication

from viewer.style import apply_theme
from viewer.window import MainWindow


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run viewer and export to Excel")
    parser.add_argument("runs_dir", nargs="?", default=None, help="Folder with runs (default runs/)")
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
