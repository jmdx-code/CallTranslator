"""Unified PySide6 dark studio theme and Myanmar+Chinese typography helpers."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtGui import QFont, QIcon
from PySide6.QtWidgets import QApplication

from ..core.config import get_app_root

# Font stack ordered so Myanmar script shapes cleanly via HarfBuzz/DirectWrite
# alongside Simplified Chinese and Latin UI labels.
BILINGUAL_FONT_FAMILIES: tuple[str, ...] = (
    "Myanmar Text",
    "Microsoft YaHei UI",
    "Segoe UI",
    "Noto Sans Myanmar",
    "Noto Sans CJK SC",
)

UI_FONT_FAMILY = "Microsoft YaHei UI"
MONO_FONT_FAMILY = "Consolas"


def make_bilingual_font(point_size: int = 11, bold: bool = False) -> QFont:
    """Create a QFont supporting Myanmar + Simplified Chinese + Latin."""
    font = QFont()
    font.setFamilies(list(BILINGUAL_FONT_FAMILIES))
    font.setPointSize(point_size)
    font.setBold(bold)
    return font


def get_app_icon() -> QIcon:
    """Resolve the bundled multi-resolution CallTranslator application icon."""
    candidates: list[Path] = []
    app_root = get_app_root()
    candidates.extend([
        app_root / "assets" / "icon.ico",
        app_root / "assets" / "icon.png",
    ])
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        candidates.extend([mp / "assets" / "icon.ico", mp / "assets" / "icon.png"])
    for cand in candidates:
        if cand.is_file():
            ico = QIcon(str(cand))
            if not ico.isNull():
                return ico
    return QIcon()


def apply_studio_theme(app: QApplication) -> None:
    """Apply cohesive dark studio palette, app icon, and QSS stylesheet to the QApplication."""
    app.setStyle("Fusion")
    base_font = make_bilingual_font(10, bold=False)
    app.setFont(base_font)
    ico = get_app_icon()
    if not ico.isNull():
        app.setWindowIcon(ico)
    app.setStyleSheet(STUDIO_QSS)


STUDIO_QSS = """
QMainWindow, QDialog {
    background-color: #0F141B;
    color: #E6EDF3;
}

QWidget {
    color: #E6EDF3;
    font-family: "Microsoft YaHei UI", "Myanmar Text", "Segoe UI", sans-serif;
}

QFrame#header_bar, QFrame#controls_bar, QFrame#privacy_bar, QFrame#confirm_panel {
    background-color: #161D26;
    border: 1px solid #263140;
    border-radius: 10px;
}

QFrame#audio_quick_bar {
    background-color: #13202E;
    border: 1px solid #2A4563;
    border-radius: 10px;
}

QFrame#plan_info_bar {
    background-color: #111A24;
    border: 1px solid #24364B;
    border-radius: 9px;
}

QPushButton#btn_quick_auto_audio {
    background-color: #1D4ED8;
    border-color: #3B82F6;
    color: #FFFFFF;
}

QPushButton#btn_quick_auto_audio:hover {
    background-color: #2563EB;
}

QFrame#card_caller {
    background-color: #142232;
    border: 1px solid #254A70;
    border-left: 4px solid #3B82F6;
    border-radius: 10px;
}

QFrame#card_you {
    background-color: #142722;
    border: 1px solid #215947;
    border-left: 4px solid #10B981;
    border-radius: 10px;
}

QFrame#card_pending {
    background-color: #241F14;
    border: 1px solid #7C581A;
    border-left: 4px solid #F59E0B;
    border-radius: 10px;
}

QFrame#card_notice {
    background-color: #1A2029;
    border: 1px solid #2C3646;
    border-radius: 8px;
}

QGroupBox {
    background-color: #151C25;
    border: 1px solid #273242;
    border-radius: 8px;
    margin-top: 12px;
    padding-top: 14px;
    font-weight: 600;
    color: #C9D5E3;
}

QGroupBox::title {
    subcontrol-origin: margin;
    left: 12px;
    padding: 0 6px;
}

QPushButton {
    background-color: #222D3B;
    border: 1px solid #344356;
    border-radius: 7px;
    padding: 6px 13px;
    color: #E6EDF3;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #2B394B;
    border-color: #4A607A;
}

QPushButton:pressed {
    background-color: #1B2430;
}

QPushButton:disabled {
    background-color: #181F28;
    color: #6B7785;
    border-color: #242D39;
}

QPushButton:checked {
    background-color: #991B1B;
    border-color: #EF4444;
    color: #FFFFFF;
}

QPushButton#btn_start_stop[running="false"] {
    background-color: #059669;
    border-color: #10B981;
    color: #FFFFFF;
}

QPushButton#btn_start_stop[running="false"]:hover {
    background-color: #10B981;
}

QPushButton#btn_start_stop[running="true"] {
    background-color: #DC2626;
    border-color: #F87171;
    color: #FFFFFF;
}

QPushButton#btn_start_stop[running="true"]:hover {
    background-color: #EF4444;
}

QPushButton#btn_barge_in {
    background-color: #7C2D12;
    border-color: #EA580C;
    color: #FFEDD5;
}

QPushButton#btn_barge_in:hover {
    background-color: #9A3412;
}

QPushButton#btn_barge_in:disabled {
    background-color: #181F28;
    color: #6B7785;
    border-color: #242D39;
}

QFrame#controls_bar QPushButton {
    padding: 5px 9px;
}

QPushButton#btn_approve {
    background-color: #059669;
    border-color: #10B981;
    color: #FFFFFF;
}

QPushButton#btn_approve:hover {
    background-color: #10B981;
}

QPushButton#btn_cancel_confirm {
    background-color: #3F1D24;
    border-color: #9F1239;
    color: #FECDD3;
}

QPushButton#btn_overlay_unlock {
    background-color: #5B21B6;
    border-color: #A78BFA;
    color: #F5F3FF;
}

QPushButton#btn_overlay_unlock:hover {
    background-color: #6D28D9;
}

QComboBox#combo_mode {
    background-color: #102033;
    border: 1px solid #38BDF8;
    color: #E0F2FE;
    font-weight: 600;
}

QComboBox, QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox {
    background-color: #0B1016;
    border: 1px solid #2D394A;
    border-radius: 6px;
    padding: 5px 8px;
    color: #E6EDF3;
    selection-background-color: #2563EB;
}

QComboBox:focus, QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus {
    border-color: #3B82F6;
}

QComboBox QAbstractItemView {
    background-color: #131A22;
    border: 1px solid #344356;
    selection-background-color: #1D4ED8;
    color: #E6EDF3;
}

QProgressBar {
    background-color: #0B1016;
    border: 1px solid #2B3645;
    border-radius: 6px;
    text-align: center;
    color: #E6EDF3;
    font-size: 11px;
    min-height: 16px;
}

QProgressBar::chunk {
    background-color: #2563EB;
    border-radius: 5px;
}

QProgressBar#bar_vram[over_budget="true"]::chunk {
    background-color: #DC2626;
}

QProgressBar#vu_mic::chunk, QProgressBar#vu_loopback::chunk {
    background-color: qlineargradient(
        x1: 0, y1: 0, x2: 1, y2: 0,
        stop: 0.0 #10B981,
        stop: 0.72 #F59E0B,
        stop: 1.0 #EF4444
    );
}

QCheckBox {
    spacing: 7px;
    color: #D7E1EC;
}

QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border-radius: 4px;
    border: 1px solid #45566D;
    background-color: #0B1016;
}

QCheckBox::indicator:checked {
    background-color: #2563EB;
    border-color: #60A5FA;
}

QSlider::groove:horizontal {
    height: 6px;
    background: #0B1016;
    border: 1px solid #2B3645;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #3B82F6;
    border: 1px solid #93C5FD;
    width: 14px;
    margin: -5px 0;
    border-radius: 7px;
}

QTableWidget {
    background-color: #0B1016;
    alternate-background-color: #111821;
    border: 1px solid #283343;
    gridline-color: #222B38;
    border-radius: 6px;
}

QHeaderView::section {
    background-color: #18212C;
    color: #C7D3E0;
    border: none;
    border-right: 1px solid #283343;
    border-bottom: 1px solid #283343;
    padding: 6px 8px;
    font-weight: 600;
}

QScrollArea {
    background-color: #0B1016;
    border: 1px solid #253040;
    border-radius: 10px;
}

QWidget#scroll_canvas {
    background-color: #0B1016;
}

QScrollBar:vertical {
    background: #0D131A;
    width: 10px;
    margin: 2px;
    border-radius: 5px;
}

QScrollBar::handle:vertical {
    background: #334155;
    min-height: 24px;
    border-radius: 5px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QLabel#badge_pill {
    background-color: #1E293B;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 3px 9px;
    font-size: 11px;
    font-weight: 600;
}
"""
