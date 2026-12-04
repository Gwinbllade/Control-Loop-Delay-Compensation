"""Dark theme of the viewer (as in gui.py) and plot colors for the screen and for the report."""

from PySide6.QtGui import QColor, QFont, QPalette

STYLE = """
QWidget { background: #1c2027; color: #d6dbe3; font-size: 13px; }
QLabel { background: transparent; }
QLabel#title { font-size: 16px; font-weight: 600; color: #eef2f7; padding: 2px; }
QLabel#caption { color: #9aa5b4; font-size: 12px; padding: 2px; }
QLabel#error { color: #ff8a80; font-size: 12px; padding: 2px; }
QWidget#panel { background: #232831; }
QGroupBox { background: #232831; border: 1px solid #353c48; border-radius: 8px;
            margin-top: 14px; padding: 10px 6px 6px 6px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #8fb4ff; }
QComboBox, QLineEdit, QDateEdit { background: #2c323d; border: 1px solid #3c4452;
            border-radius: 5px; padding: 3px 6px; min-height: 20px; }
QComboBox:disabled, QLineEdit:disabled, QDateEdit:disabled { color: #5d6573; background: #262b33; }
QComboBox QAbstractItemView { background: #2c323d; selection-background-color: #2f6fe4; }
QPushButton, QToolButton { background: #2f3642; border: 1px solid #424a59; border-radius: 6px;
            padding: 5px 10px; }
QPushButton:hover, QToolButton:hover { background: #38404e; }
QPushButton:disabled { color: #5d6573; background: #262b33; border-color: #323844; }
QPushButton#accent { background: #2563eb; border-color: #3b82f6; color: white; font-weight: 600; }
QPushButton#accent:disabled { background: #22304a; color: #6b7a96; }
QCheckBox { background: transparent; spacing: 7px; }
QCheckBox::indicator { width: 13px; height: 13px; border: 1px solid #5c6678; background: #2c323d;
            border-radius: 3px; }
QCheckBox::indicator:checked { background: #3b82f6; border-color: #3b82f6; }
QTabWidget::pane { border: 1px solid #353c48; border-radius: 6px; top: -1px; }
QTabBar::tab { background: #232831; border: 1px solid #353c48; border-bottom: none; padding: 6px 14px;
            border-top-left-radius: 6px; border-top-right-radius: 6px; margin-right: 2px; color: #9aa5b4; }
QTabBar::tab:selected { background: #2c323d; color: #eef2f7; border-color: #3b82f6; }
QTreeView, QTableView, QListWidget, QTextBrowser { background: #20252d; alternate-background-color: #252b34;
            border: 1px solid #353c48; border-radius: 6px; gridline-color: #333a45;
            selection-background-color: #2f6fe4; selection-color: white; }
QHeaderView::section { background: #2c323d; color: #c7cfdb; border: none; border-right: 1px solid #3c4452;
            border-bottom: 1px solid #3c4452; padding: 4px 6px; }
QSplitter::handle { background: #2a2f38; }
QStatusBar { background: #232831; color: #9aa5b4; }
QToolTip { background: #2c323d; color: #e8edf5; border: 1px solid #4a5262; }
"""


def apply_theme(app):
    """Fusion + dark palette + style sheet (as in gui.py)."""
    app.setStyle("Fusion")
    font = QFont("Segoe UI")  # as in Windows; on other OSes Qt picks a similar one
    font.setStyleHint(QFont.StyleHint.SansSerif)
    app.setFont(font)
    pal = app.palette()
    for role, color in ((QPalette.ColorRole.Window, "#1c2027"), (QPalette.ColorRole.Base, "#20252d"),
                        (QPalette.ColorRole.AlternateBase, "#252b34"),
                        (QPalette.ColorRole.Text, "#d6dbe3"), (QPalette.ColorRole.WindowText, "#d6dbe3"),
                        (QPalette.ColorRole.Button, "#2f3642"), (QPalette.ColorRole.ButtonText, "#d6dbe3"),
                        (QPalette.ColorRole.Highlight, "#2f6fe4"), (QPalette.ColorRole.ToolTipBase, "#2c323d"),
                        (QPalette.ColorRole.ToolTipText, "#e8edf5")):
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)


# Plot colors. DARK -- on screen, LIGHT -- for saving PNG/SVG for the report.
DARK = {
    "bg": "#1c2027", "ax": "#20252d", "fg": "#d6dbe3", "muted": "#9aa5b4", "grid": "#3a414d",
    "ref": "#f2f4f8", "theta": "#4c9aff", "phi": "#ffa94d", "pred": "#69db7c", "cmd": "#c792ea",
    "e": "#ff6b6b", "e_p": "#ffa94d", "e_t": "#4c9aff", "e_img": "#b197fc", "lost": "#ff6b6b",
    "span": "#8fb4ff", "stop": "#ffd43b", "hist": "#4c9aff",
    "cycle": ["#4c9aff", "#ff6b6b", "#69db7c", "#ffa94d", "#b197fc", "#3bc9db", "#f783ac", "#ffd43b",
              "#a9e34b", "#e599f7"],
}
LIGHT = {
    "bg": "white", "ax": "white", "fg": "black", "muted": "#555555", "grid": "#d0d0d0",
    "ref": "black", "theta": "#1f77b4", "phi": "#ff7f0e", "pred": "#2ca02c", "cmd": "#9467bd",
    "e": "#d62728", "e_p": "#ff7f0e", "e_t": "#1f77b4", "e_img": "#9467bd", "lost": "#d62728",
    "span": "#1f77b4", "stop": "#bcbd22", "hist": "#1f77b4",
    "cycle": ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#17becf", "#e377c2", "#bcbd22",
              "#8c564b", "#7f7f7f"],
}
# Colors of the vertical event markers from events.csv.
EVENT_COLORS = {"target_lost": "#ff6b6b", "target_reacquired": "#69db7c", "home": "#9aa5b4",
                "frame_drop": "#ffa94d", "serial_timeout": "#f783ac", "mode_switch": "#8fb4ff"}
