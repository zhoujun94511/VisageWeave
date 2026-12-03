"""One-shot desktop window grab. Not part of the product."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from apps.desktop.main import MainWindow

app = QApplication(sys.argv)
app.setStyleSheet(
    """
    QWidget { background: #16130f; color: #f4efe6; font-size: 13px; }
    QLabel#brand { font-family: Palatino, "Songti SC"; font-size: 22px; }
    QLabel#stage { background: #0e0c0a; color: #b7aa98; border: 0; }
    QLabel#chip { color: #b7aa98; padding: 4px 8px; border: 1px solid #4a4136; }
    QLineEdit, QComboBox { background: #221e18; border: 1px solid #4a4136; padding: 6px; }
    QPushButton { background: #2c261f; border: 0; padding: 8px 12px; }
    QPushButton#mode:checked, QPushButton#go { background: #d4894a; color: #1a140e; }
    QPushButton:focus { border: 1px solid #d4894a; }
    """
)
win = MainWindow()
win.show()


def shot() -> None:
    win.grab().save(r"D:\projectx\VisageWeave\docs\ui-desktop-after.png")
    app.quit()


QTimer.singleShot(800, shot)
sys.exit(app.exec())
