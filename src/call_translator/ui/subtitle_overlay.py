"""Modern flat, multi-line always-on-top HUD subtitle overlay (Chinese UI).

Design highlights:
- Zero nested box-in-box: single sleek translucent rounded glass frame + borderless scrollable stream.
- Pulling the window taller immediately displays more historical subtitle lines (up to 40 turns).
- Integrated Start/Stop button + Pause Caller + Bilingual/Translation-only + A-/A+ + Opacity + Clear/Hide.
- Smart Click-Through Lock:
  * Uses Win32 WS_EX_TRANSPARENT directly (zero flicker, no window hide/show jump).
  * Hovering ONLY the compact "🔓 解锁" pill temporarily makes that button clickable right on the overlay!
  * Also supports global hotkey Ctrl+Alt+L and MainWindow/Tray unlock.
"""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QMouseEvent, QPainter
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..core.types import Direction, SubtitleRecord, UsageScenario, normalize_usage_scenario
from .theme import get_app_icon, make_bilingual_font

_DEFAULT_CALLER_SRC = "对方 [缅语]：等待对方说话..."
_DEFAULT_CALLER_TGT = "拉高窗口可同时浏览多行实时字幕"
_DEFAULT_YOU_SRC = "我 [中文]：准备就绪"
_DEFAULT_YOU_TGT = "မြန်မာဘာသာပြန် ဤနေရာတွင် ပေါ်လာမည်"
_DEFAULT_YOU_BACK = "回译核对：—"

# Win32 extended window style constants for flicker-free click-through
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020


def _set_win32_click_through(widget: QWidget, enabled: bool) -> bool:
    """Toggle Win32 WS_EX_TRANSPARENT without hiding/flashing the HWND."""
    if sys.platform != "win32":
        return False
    try:
        hwnd = int(widget.winId())
        if not hwnd:
            return False
        user32 = ctypes.windll.user32
        get_ptr = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_ptr = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int]
        get_ptr.restype = ctypes.c_ssize_t
        set_ptr.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t]
        set_ptr.restype = ctypes.c_ssize_t

        ex_style = int(get_ptr(hwnd, _GWL_EXSTYLE))
        if enabled:
            new_style = ex_style | _WS_EX_LAYERED | _WS_EX_TRANSPARENT
        else:
            new_style = (ex_style | _WS_EX_LAYERED) & (~_WS_EX_TRANSPARENT)
        if new_style != ex_style:
            set_ptr(hwnd, _GWL_EXSTYLE, new_style)
        return True
    except Exception:
        return False


class _FlatSubtitleRow(QWidget):
    """Single ultra-compact flat subtitle line item (zero outer card box)."""

    def __init__(
        self,
        rec: SubtitleRecord,
        *,
        font_size: int,
        show_source: bool,
        local_name: str = "中文",
        remote_name: str = "缅语",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.utterance_id: str = str(getattr(rec, "utterance_id", "") or "")
        self.is_refined: bool = bool(getattr(rec, "is_refined", False))
        self.direction = rec.direction
        self._source_text = rec.source_text
        self._local_name = local_name
        self._remote_name = remote_name
        is_caller = rec.direction == Direction.DIR_B_MY_TO_ZH
        accent = "#818CF8" if (is_caller and self.is_refined) else ("#38BDF8" if is_caller else "#10B981")

        self.setObjectName("overlay_row_caller" if is_caller else "overlay_row_you")
        self.setStyleSheet(
            f"QWidget#{self.objectName()} {{ "
            f"background: transparent; "
            f"border: none; "
            f"border-left: 3px solid {accent}; "
            f"border-bottom: 1px solid rgba(148, 163, 184, 26); }}"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(9, 4, 4, 5)
        lay.setSpacing(1)

        src_color = "#7DD3FC" if is_caller else "#6EE7B7"
        self.lbl_src = QLabel(self._formatted_source_text(), self)
        self.lbl_src.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_src.setWordWrap(True)
        self.lbl_src.setStyleSheet(f"color: {src_color}; background: transparent; border: none;")
        self.lbl_src.setVisible(show_source)
        lay.addWidget(self.lbl_src)

        self.lbl_tgt = QLabel(rec.translated_text or "—", self)
        self.lbl_tgt.setTextFormat(Qt.TextFormat.PlainText)
        self.lbl_tgt.setWordWrap(True)
        self.lbl_tgt.setStyleSheet(
            f"color: {'#FFFFFF' if is_caller else '#ECFDF5'}; background: transparent; border: none;"
        )
        lay.addWidget(self.lbl_tgt)

        self.lbl_back: QLabel | None = None
        if not is_caller:
            back_txt = rec.back_translation.strip() if rec.back_translation else "—"
            self.lbl_back = QLabel(f"回译核对：{back_txt}", self)
            self.lbl_back.setTextFormat(Qt.TextFormat.PlainText)
            self.lbl_back.setWordWrap(True)
            self.lbl_back.setStyleSheet("color: #FDE68A; background: transparent; border: none;")
            lay.addWidget(self.lbl_back)

        self.apply_typography(font_size)

    def _formatted_source_text(self) -> str:
        is_caller = self.direction == Direction.DIR_B_MY_TO_ZH
        refined_tag = " ✨已精修" if self.is_refined else ""
        src_prefix = (
            f"对方 [{self._remote_name}→{self._local_name}{refined_tag}]："
            if is_caller
            else f"我 [{self._local_name}→{self._remote_name}]："
        )
        return f"{src_prefix}{self._source_text}"

    def set_language_pair(self, local_name: str, remote_name: str) -> None:
        self._local_name = local_name
        self._remote_name = remote_name
        self.lbl_src.setText(self._formatted_source_text())

    def apply_typography(self, font_size: int) -> None:
        src_pt = max(9, font_size - 4)
        tgt_pt = font_size if self.direction == Direction.DIR_B_MY_TO_ZH else max(11, font_size - 1)
        back_pt = max(9, font_size - 5)
        self.lbl_src.setFont(make_bilingual_font(src_pt, bold=False))
        self.lbl_tgt.setFont(make_bilingual_font(tgt_pt, bold=True))
        if self.lbl_back is not None:
            self.lbl_back.setFont(make_bilingual_font(back_pt, bold=False))

    def set_show_source(self, show: bool) -> None:
        self.lbl_src.setVisible(show)


class SubtitleOverlay(QWidget):
    """Frameless, flat, multi-line scrollable always-on-top HUD subtitle window."""

    opacity_changed = Signal(float)
    overlay_hidden = Signal()
    pause_caller_toggled = Signal(bool)
    pause_self_toggled = Signal(bool)
    show_source_changed = Signal(bool)
    font_size_changed = Signal(int)
    click_through_changed = Signal(bool)
    start_stop_requested = Signal()

    _MIN_FONT_SIZE = 11
    _MAX_FONT_SIZE = 26
    _MAX_ROWS = 40

    def __init__(
        self,
        opacity: float = 0.82,
        *,
        font_size: int = 15,
        show_source: bool = True,
        listen_only: bool = False,
        scenario: UsageScenario | str | None = None,
        local_name: str = "中文",
        remote_name: str = "缅语",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("subtitle_overlay")
        self._local_name = (local_name or "中文").strip() or "中文"
        self._remote_name = (remote_name or "缅语").strip() or "缅语"
        self.setWindowTitle(f"通话翻译 ({self._local_name} ↔ {self._remote_name}) — 桌面悬浮字幕")
        ico = get_app_icon()
        if not ico.isNull():
            self.setWindowIcon(ico)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(540, 128)
        self.resize(740, 230)

        self._opacity = max(0.35, min(1.0, float(opacity)))
        self._font_size = max(self._MIN_FONT_SIZE, min(self._MAX_FONT_SIZE, int(font_size)))
        self._show_source = bool(show_source)
        self._scenario: UsageScenario = (
            normalize_usage_scenario(scenario)
            if scenario is not None
            else (UsageScenario.LISTEN_ONLY if listen_only else UsageScenario.BIDIRECTIONAL)
        )
        self._listen_only = self._scenario == UsageScenario.LISTEN_ONLY
        self._caller_paused = False
        self._self_paused = False
        self._running = False
        self._busy = False
        self._click_through = False
        self._hover_override_active = False
        self._drag_pos: QPoint | None = None
        self._rows: list[_FlatSubtitleRow] = []
        self._auto_scroll_bottom: bool = True

        self._hover_unlock_timer = QTimer(self)
        self._hover_unlock_timer.setInterval(90)
        self._hover_unlock_timer.timeout.connect(self._poll_unlock_hover)

        self._build_ui()
        self._apply_typography()
        self._apply_source_visibility()
        self.set_bg_opacity(self._opacity)
        self.set_scenario(self._scenario)
        self._update_status_indicator()

    # ------------------------------------------------------------------
    # UI Construction (Flat, Zero Box-in-Box)
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)

        self._container = QFrame(self)
        self._container.setObjectName("overlay_container")
        outer.addWidget(self._container)

        root = QVBoxLayout(self._container)
        root.setContentsMargins(10, 7, 10, 6)
        root.setSpacing(5)

        # ---- Slim Non-Crowding Top Toolbar (all empty space is draggable) ----
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.setSpacing(5)

        self._lbl_status_dot = QLabel("●", self._container)
        self._lbl_status_dot.setObjectName("overlay_status_dot")
        self._lbl_status_dot.setFixedWidth(12)
        self._lbl_status_dot.setStyleSheet("color: #38BDF8; font-size: 10px; background: transparent;")
        top_row.addWidget(self._lbl_status_dot)

        # Start / Stop button right inside overlay
        self.btn_start_stop = QPushButton("▶ 开始", self._container)
        self.btn_start_stop.setObjectName("overlay_btn_start_stop")
        self.btn_start_stop.setFixedHeight(23)
        self.btn_start_stop.setToolTip("直接开始或停止实时翻译（与主窗口同步）")
        self.btn_start_stop.clicked.connect(self.start_stop_requested.emit)
        top_row.addWidget(self.btn_start_stop)
        self._apply_start_stop_style()

        pill_base = (
            "QPushButton { background: rgba(30, 41, 59, 195); border: 1px solid rgba(100, 116, 139, 130); "
            "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600; color: #E2E8F0; }"
            "QPushButton:hover { background: rgba(51, 65, 85, 235); border-color: rgba(148, 163, 184, 210); }"
        )

        # Pause Caller button (visible in bidirectional & listen_only)
        self.btn_pause_caller = QPushButton("⏸ 暂停对方", self._container)
        self.btn_pause_caller.setObjectName("overlay_btn_pause_caller")
        self.btn_pause_caller.setCheckable(True)
        self.btn_pause_caller.setFixedHeight(23)
        self.btn_pause_caller.setToolTip("暂停或恢复转录翻译对方声音（与主窗口同步）")
        self.btn_pause_caller.setStyleSheet(
            pill_base
            + "QPushButton:checked { background: rgba(180, 83, 9, 230); "
            "border-color: #F59E0B; color: #FEF3C7; }"
        )
        self.btn_pause_caller.toggled.connect(self._on_pause_caller_toggled)
        top_row.addWidget(self.btn_pause_caller)

        # Pause Self / Mute Mic button (visible in speak_only)
        self.btn_pause_self = QPushButton("🎤 暂停我说", self._container)
        self.btn_pause_self.setObjectName("overlay_btn_pause_self")
        self.btn_pause_self.setCheckable(True)
        self.btn_pause_self.setFixedHeight(23)
        self.btn_pause_self.setToolTip("暂停或恢复麦克风识别与翻译我说的话（与主窗口同步）")
        self.btn_pause_self.setStyleSheet(
            pill_base
            + "QPushButton:checked { background: rgba(153, 27, 27, 230); "
            "border-color: #F87171; color: #FEE2E2; }"
        )
        self.btn_pause_self.toggled.connect(self._on_pause_self_toggled)
        self.btn_pause_self.setVisible(False)
        top_row.addWidget(self.btn_pause_self)

        # Bilingual / Translation-only toggle
        self.btn_bilingual = QPushButton("双语", self._container)
        self.btn_bilingual.setObjectName("overlay_btn_bilingual")
        self.btn_bilingual.setCheckable(True)
        self.btn_bilingual.setChecked(self._show_source)
        self.btn_bilingual.setFixedHeight(23)
        self.btn_bilingual.setToolTip("切换「双语原文+译文」或「仅译文（每屏可看更多行）」")
        self.btn_bilingual.setStyleSheet(
            pill_base
            + "QPushButton:checked { background: rgba(29, 78, 216, 195); "
            "border-color: #60A5FA; color: #EFF6FF; }"
        )
        self.btn_bilingual.toggled.connect(self._on_bilingual_toggled)
        top_row.addWidget(self.btn_bilingual)

        # Font A- / A+
        self.btn_font_dec = QPushButton("A-", self._container)
        self.btn_font_dec.setObjectName("overlay_btn_font_dec")
        self.btn_font_dec.setFixedSize(26, 23)
        self.btn_font_dec.setToolTip("缩小字幕字号")
        self.btn_font_dec.setStyleSheet(pill_base)
        self.btn_font_dec.clicked.connect(lambda: self.set_font_size(self._font_size - 1))
        top_row.addWidget(self.btn_font_dec)

        self.btn_font_inc = QPushButton("A+", self._container)
        self.btn_font_inc.setObjectName("overlay_btn_font_inc")
        self.btn_font_inc.setFixedSize(26, 23)
        self.btn_font_inc.setToolTip("放大字幕字号")
        self.btn_font_inc.setStyleSheet(pill_base)
        self.btn_font_inc.clicked.connect(lambda: self.set_font_size(self._font_size + 1))
        top_row.addWidget(self.btn_font_inc)

        # Click-through lock button (hovering directly over this button unlocks!)
        self.btn_lock = QPushButton("🔒 穿透", self._container)
        self.btn_lock.setObjectName("overlay_btn_lock")
        self.btn_lock.setFixedHeight(23)
        self.btn_lock.setToolTip(
            "开启鼠标穿透（可直接点击下方软件）；\n"
            "解除方法：① 鼠标直接移到本按钮上点击「解锁」 ② 按全局快捷键 Ctrl+Alt+L ③ 主窗口/托盘点解除"
        )
        self.btn_lock.setStyleSheet(pill_base)
        self.btn_lock.clicked.connect(lambda: self.set_click_through(not self._click_through))
        top_row.addWidget(self.btn_lock)

        top_row.addStretch(1)

        # Compact opacity slider
        self.slider_opacity = QSlider(Qt.Orientation.Horizontal, self._container)
        self.slider_opacity.setObjectName("overlay_opacity_slider")
        self.slider_opacity.setRange(35, 100)
        self.slider_opacity.setValue(int(round(self._opacity * 100)))
        self.slider_opacity.setFixedWidth(64)
        self.slider_opacity.setToolTip("调节悬浮窗背景透明度")
        self.slider_opacity.setStyleSheet(
            "QSlider::groove:horizontal { height: 4px; background: rgba(51, 65, 85, 200); border-radius: 2px; border: none; }"
            "QSlider::handle:horizontal { background: #38BDF8; border: 1px solid #BAE6FD; "
            "width: 11px; height: 11px; margin: -4px 0; border-radius: 6px; }"
        )
        self.slider_opacity.valueChanged.connect(self._on_slider_changed)
        top_row.addWidget(self.slider_opacity)

        self.lbl_opacity_val = QLabel(f"{int(round(self._opacity * 100))}%", self._container)
        self.lbl_opacity_val.setFixedWidth(31)
        self.lbl_opacity_val.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_opacity_val.setStyleSheet("color: #CBD5E1; font-size: 11px; background: transparent;")
        top_row.addWidget(self.lbl_opacity_val)

        # Clear button
        self.btn_clear = QPushButton("清空", self._container)
        self.btn_clear.setObjectName("overlay_btn_clear")
        self.btn_clear.setFixedHeight(23)
        self.btn_clear.setStyleSheet(pill_base)
        self.btn_clear.clicked.connect(self.clear_subtitles)
        top_row.addWidget(self.btn_clear)

        # Hide button
        self.btn_hide = QPushButton("隐藏", self._container)
        self.btn_hide.setObjectName("overlay_btn_hide")
        self.btn_hide.setFixedHeight(23)
        self.btn_hide.setStyleSheet(
            "QPushButton { background: rgba(127, 29, 29, 195); border: 1px solid rgba(239, 68, 68, 175); "
            "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600; color: #FEE2E2; }"
            "QPushButton:hover { background: rgba(185, 28, 28, 230); }"
        )
        self.btn_hide.clicked.connect(self._on_hide_clicked)
        top_row.addWidget(self.btn_hide)

        root.addLayout(top_row)

        # Thin subtle divider separating toolbar from flat subtitle stream
        divider = QFrame(self._container)
        divider.setFixedHeight(1)
        divider.setStyleSheet("background: rgba(148, 163, 184, 38); border: none;")
        root.addWidget(divider)

        # ---- Flat Borderless Multi-Line Scrollable Subtitle Stream ----
        self._scroll = QScrollArea(self._container)
        self._scroll.setObjectName("overlay_stream_scroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(
            "QScrollArea#overlay_stream_scroll { background: transparent; border: none; }"
            "QScrollBar:vertical { background: transparent; width: 6px; margin: 0px; }"
            "QScrollBar::handle:vertical { background: rgba(148, 163, 184, 90); border-radius: 3px; min-height: 20px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
        )

        self._stream_canvas = QWidget(self._scroll)
        self._stream_canvas.setObjectName("overlay_stream_canvas")
        self._stream_canvas.setStyleSheet("background: transparent;")
        self._stream_layout = QVBoxLayout(self._stream_canvas)
        self._stream_layout.setContentsMargins(0, 2, 2, 2)
        self._stream_layout.setSpacing(3)

        # Idle flat placeholder (hidden automatically as soon as first subtitle arrives)
        self._idle_holder = QWidget(self._stream_canvas)
        self._idle_holder.setStyleSheet("background: transparent; border-left: 3px solid #38BDF8;")
        idle_lay = QVBoxLayout(self._idle_holder)
        idle_lay.setContentsMargins(9, 4, 4, 4)
        idle_lay.setSpacing(2)

        self._idle_src = QLabel(self._idle_src_text(), self._idle_holder)
        self._idle_src.setObjectName("overlay_caller_src")
        self._idle_src.setWordWrap(True)
        self._idle_src.setStyleSheet("color: #7DD3FC; background: transparent; border: none;")
        idle_lay.addWidget(self._idle_src)

        self._idle_tgt = QLabel(self._idle_tgt_text(), self._idle_holder)
        self._idle_tgt.setObjectName("overlay_caller_tgt")
        self._idle_tgt.setWordWrap(True)
        self._idle_tgt.setStyleSheet("color: #FFFFFF; background: transparent; border: none;")
        idle_lay.addWidget(self._idle_tgt)

        self._stream_layout.addWidget(self._idle_holder)
        self._stream_layout.addStretch(1)
        self._scroll.setWidget(self._stream_canvas)
        self._scroll.verticalScrollBar().rangeChanged.connect(
            lambda _lo, hi: (
                self._scroll.verticalScrollBar().setValue(hi) if self._auto_scroll_bottom else None
            )
        )
        root.addWidget(self._scroll, 1)

        # Zero-pixel compatibility tracker for listen-only / You state & latest labels
        self._you_box = QFrame(self._container)
        self._you_box.setObjectName("overlay_you_box")
        self._you_box.setFixedHeight(0)
        self._you_box.setStyleSheet("background: transparent; border: none;")
        root.addWidget(self._you_box)

        # Public label pointers (kept synced to latest Caller / You rows for external inspection & tests)
        self.lbl_caller_src: QLabel = self._idle_src
        self.lbl_caller_tgt: QLabel = self._idle_tgt
        self.lbl_caller_prev: QLabel = QLabel("", self._you_box)
        self.lbl_caller_prev.setVisible(False)
        self.lbl_you_src: QLabel = QLabel(self._idle_you_src_text(), self._you_box)
        self.lbl_you_tgt: QLabel = QLabel(self._idle_you_tgt_text(), self._you_box)
        self.lbl_you_back: QLabel = QLabel(_DEFAULT_YOU_BACK, self._you_box)

        # Ultra-slim footer hint + bottom-right resize grip
        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(2, 0, 0, 0)
        self._lbl_footer_hint = QLabel("拖动顶栏移动 · 拖右下角拉高可显示多行字幕 · Ctrl+Alt+L 切换穿透", self._container)
        self._lbl_footer_hint.setStyleSheet("color: rgba(148, 163, 184, 145); font-size: 10px; background: transparent;")
        grip_row.addWidget(self._lbl_footer_hint)
        grip_row.addStretch(1)
        self._size_grip = QSizeGrip(self._container)
        self._size_grip.setObjectName("overlay_size_grip")
        self._size_grip.setFixedSize(13, 13)
        grip_row.addWidget(self._size_grip, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignBottom)
        root.addLayout(grip_row)

    # ------------------------------------------------------------------
    # Styling & State Helpers
    # ------------------------------------------------------------------

    def _apply_start_stop_style(self) -> None:
        if self._busy:
            self.btn_start_stop.setText("⏳ ...")
            self.btn_start_stop.setEnabled(False)
            self.btn_start_stop.setStyleSheet(
                "QPushButton { background: rgba(51, 65, 85, 200); border: 1px solid #64748B; "
                "border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 700; color: #CBD5E1; }"
            )
            return
        self.btn_start_stop.setEnabled(True)
        if self._running:
            self.btn_start_stop.setText("⏹ 停止")
            self.btn_start_stop.setStyleSheet(
                "QPushButton { background: rgba(220, 38, 38, 225); border: 1px solid #F87171; "
                "border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 700; color: #FFFFFF; }"
                "QPushButton:hover { background: rgba(239, 68, 68, 245); }"
            )
        else:
            self.btn_start_stop.setText("▶ 开始")
            self.btn_start_stop.setStyleSheet(
                "QPushButton { background: rgba(5, 150, 105, 225); border: 1px solid #34D399; "
                "border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 700; color: #FFFFFF; }"
                "QPushButton:hover { background: rgba(16, 185, 129, 245); }"
            )

    def _apply_typography(self) -> None:
        src_pt = max(9, self._font_size - 4)
        self._idle_src.setFont(make_bilingual_font(src_pt, bold=False))
        self._idle_tgt.setFont(make_bilingual_font(self._font_size, bold=True))
        for row in self._rows:
            row.apply_typography(self._font_size)

    def _apply_source_visibility(self) -> None:
        self._idle_src.setVisible(self._show_source)
        for row in self._rows:
            row.set_show_source(self._show_source)
        self.btn_bilingual.setText("双语" if self._show_source else "仅译文")

    def _idle_src_text(self) -> str:
        if self._scenario == UsageScenario.SPEAK_ONLY:
            return f"我 [{self._local_name}]：等待我对着麦克风说话..."
        return f"对方 [{self._remote_name}]：等待对方说话..."

    def _idle_tgt_text(self) -> str:
        if self._scenario == UsageScenario.SPEAK_ONLY:
            return f"拉高窗口可查看多行{self._remote_name}译文与回译核对"
        return _DEFAULT_CALLER_TGT

    def _idle_you_src_text(self) -> str:
        return f"我 [{self._local_name}]：准备就绪"

    def _idle_you_tgt_text(self) -> str:
        if self._remote_name in ("缅语", "缅甸语"):
            return _DEFAULT_YOU_TGT
        return f"{self._remote_name}译文将显示在这里"

    def set_language_pair(self, local_name: str, remote_name: str) -> None:
        """Dynamically update displayed language pair across idle hints and existing subtitle rows."""
        self._local_name = (local_name or "中文").strip() or "中文"
        self._remote_name = (remote_name or "缅语").strip() or "缅语"
        self.setWindowTitle(f"通话翻译 ({self._local_name} ↔ {self._remote_name}) — 桌面悬浮字幕")

        self._idle_src.setText(self._idle_src_text())
        self._idle_tgt.setText(self._idle_tgt_text())
        if not self._rows:
            self.lbl_you_src.setText(self._idle_you_src_text())
            self.lbl_you_tgt.setText(self._idle_you_tgt_text())
        for row in self._rows:
            row.set_language_pair(self._local_name, self._remote_name)
        self._update_status_indicator()

    def _update_status_indicator(self) -> None:
        if self._click_through:
            self._lbl_status_dot.setStyleSheet("color: #A78BFA; font-size: 10px; background: transparent;")
            self._lbl_footer_hint.setText("🔒 已穿透 · 鼠标移到「🔓 解锁」按钮直接点击，或按 Ctrl+Alt+L 解锁")
            self._lbl_footer_hint.setStyleSheet("color: #DDD6FE; font-size: 10px; font-weight: 600; background: transparent;")
        elif self._scenario == UsageScenario.SPEAK_ONLY and self._self_paused:
            self._lbl_status_dot.setStyleSheet("color: #F59E0B; font-size: 10px; background: transparent;")
            self._lbl_footer_hint.setText("⏸ 已静音麦克风 · 点击顶部「恢复我说」继续")
            self._lbl_footer_hint.setStyleSheet("color: #FDE68A; font-size: 10px; background: transparent;")
        elif self._scenario != UsageScenario.SPEAK_ONLY and self._caller_paused:
            self._lbl_status_dot.setStyleSheet("color: #F59E0B; font-size: 10px; background: transparent;")
            self._lbl_footer_hint.setText("⏸ 已暂停翻译对方 · 点击顶部「恢复对方」继续")
            self._lbl_footer_hint.setStyleSheet("color: #FDE68A; font-size: 10px; background: transparent;")
        elif self._running:
            self._lbl_status_dot.setStyleSheet("color: #34D399; font-size: 10px; background: transparent;")
            if self._scenario == UsageScenario.LISTEN_ONLY:
                mode_tag = f"仅译对方 ({self._remote_name}→{self._local_name})"
            elif self._scenario == UsageScenario.SPEAK_ONLY:
                mode_tag = f"仅译我说的话 ({self._local_name}→{self._remote_name})"
            else:
                mode_tag = f"双向通话中 ({self._local_name}↔{self._remote_name})"
            self._lbl_footer_hint.setText(f"{mode_tag} · 拖右下角拉高可显示更多行 · Ctrl+Alt+L 切换穿透")
            self._lbl_footer_hint.setStyleSheet("color: rgba(148, 163, 184, 150); font-size: 10px; background: transparent;")
        else:
            self._lbl_status_dot.setStyleSheet("color: #38BDF8; font-size: 10px; background: transparent;")
            if self._scenario == UsageScenario.LISTEN_ONLY:
                mode_tag = f"仅译对方待机 ({self._remote_name}→{self._local_name})"
            elif self._scenario == UsageScenario.SPEAK_ONLY:
                mode_tag = f"仅译我说的话待机 ({self._local_name}→{self._remote_name})"
            else:
                mode_tag = f"双向待机 ({self._local_name}↔{self._remote_name})"
            self._lbl_footer_hint.setText(f"{mode_tag} · 点左上角「▶ 开始」即可启动 · Ctrl+Alt+L 切换穿透")
            self._lbl_footer_hint.setStyleSheet("color: rgba(148, 163, 184, 150); font-size: 10px; background: transparent;")

    def _apply_container_styles(self) -> None:
        bg_alpha = int(round(self._opacity * 228))
        border_color = "rgba(167, 139, 250, 210)" if self._click_through else "rgba(100, 116, 139, 135)"
        self._container.setStyleSheet(
            f"QFrame#overlay_container {{ "
            f"background-color: rgba(10, 15, 24, {bg_alpha}); "
            f"border: 1px solid {border_color}; "
            f"border-radius: 12px; }}"
        )

    def _apply_lock_button_style(self) -> None:
        if self._click_through:
            self.btn_lock.setText("🔓 解锁")
            self.btn_lock.setStyleSheet(
                "QPushButton { background: rgba(109, 40, 217, 235); border: 1px solid #C4B5FD; "
                "border-radius: 5px; padding: 2px 8px; font-size: 11px; font-weight: 700; color: #FFFFFF; }"
                "QPushButton:hover { background: rgba(124, 58, 237, 255); }"
            )
        else:
            self.btn_lock.setText("🔒 穿透")
            self.btn_lock.setStyleSheet(
                "QPushButton { background: rgba(30, 41, 59, 195); border: 1px solid rgba(100, 116, 139, 130); "
                "border-radius: 5px; padding: 2px 7px; font-size: 11px; font-weight: 600; color: #E2E8F0; }"
                "QPushButton:hover { background: rgba(51, 65, 85, 235); border-color: rgba(148, 163, 184, 210); }"
            )

    def _scroll_to_bottom(self) -> None:
        sb = self._scroll.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    # ------------------------------------------------------------------
    # Hover-to-Unlock Click-Through Polling (Active ONLY while locked)
    # ------------------------------------------------------------------

    def _poll_unlock_hover(self) -> None:
        if not self._click_through or not self.isVisible():
            return
        btn_rect = QRect(self.btn_lock.mapToGlobal(QPoint(0, 0)), self.btn_lock.size()).adjusted(-6, -4, 6, 4)
        over_unlock = btn_rect.contains(QCursor.pos())
        if over_unlock != self._hover_override_active:
            self._hover_override_active = over_unlock
            # Temporarily make ONLY the unlock click possible while cursor rests on btn_lock
            _set_win32_click_through(self, not over_unlock)

    # ------------------------------------------------------------------
    # Public Controls & State Setters
    # ------------------------------------------------------------------

    def _on_slider_changed(self, value: int) -> None:
        alpha = max(0.35, min(1.0, value / 100.0))
        self.set_bg_opacity(alpha)

    def _on_pause_caller_toggled(self, checked: bool) -> None:
        self._caller_paused = bool(checked)
        self.btn_pause_caller.setText("▶ 恢复对方" if checked else "⏸ 暂停对方")
        self._update_status_indicator()
        self.pause_caller_toggled.emit(self._caller_paused)

    def _on_pause_self_toggled(self, checked: bool) -> None:
        self._self_paused = bool(checked)
        self.btn_pause_self.setText("▶ 恢复我说" if checked else "🎤 暂停我说")
        self._update_status_indicator()
        self.pause_self_toggled.emit(self._self_paused)

    def _on_bilingual_toggled(self, checked: bool) -> None:
        self._show_source = bool(checked)
        self._apply_source_visibility()
        self.show_source_changed.emit(self._show_source)

    def set_running_state(self, running: bool, *, busy: bool = False) -> None:
        self._running = bool(running)
        self._busy = bool(busy)
        self._apply_start_stop_style()
        self._update_status_indicator()

    def set_bg_opacity(self, alpha: float) -> None:
        new_alpha = max(0.35, min(1.0, float(alpha)))
        changed = abs(new_alpha - self._opacity) > 1e-4
        self._opacity = new_alpha
        pct = int(round(self._opacity * 100))
        if self.slider_opacity.value() != pct:
            self.slider_opacity.blockSignals(True)
            self.slider_opacity.setValue(pct)
            self.slider_opacity.blockSignals(False)
        self.lbl_opacity_val.setText(f"{pct}%")
        self._apply_container_styles()
        self.update()
        if changed:
            self.opacity_changed.emit(self._opacity)

    def set_font_size(self, size: int, *, emit_signal: bool = True) -> None:
        clamped = max(self._MIN_FONT_SIZE, min(self._MAX_FONT_SIZE, int(size)))
        changed = clamped != self._font_size
        self._font_size = clamped
        self._apply_typography()
        self.btn_font_dec.setEnabled(self._font_size > self._MIN_FONT_SIZE)
        self.btn_font_inc.setEnabled(self._font_size < self._MAX_FONT_SIZE)
        if changed and emit_signal:
            self.font_size_changed.emit(self._font_size)

    def set_show_source(self, show: bool, *, emit_signal: bool = False) -> None:
        val = bool(show)
        self._show_source = val
        if self.btn_bilingual.isChecked() != val:
            self.btn_bilingual.blockSignals(True)
            self.btn_bilingual.setChecked(val)
            self.btn_bilingual.blockSignals(False)
        self._apply_source_visibility()
        if emit_signal:
            self.show_source_changed.emit(val)

    def set_caller_paused(self, paused: bool) -> None:
        val = bool(paused)
        self._caller_paused = val
        if self.btn_pause_caller.isChecked() != val:
            self.btn_pause_caller.blockSignals(True)
            self.btn_pause_caller.setChecked(val)
            self.btn_pause_caller.blockSignals(False)
        self.btn_pause_caller.setText("▶ 恢复对方" if val else "⏸ 暂停对方")
        self._update_status_indicator()

    def set_self_paused(self, paused: bool) -> None:
        val = bool(paused)
        self._self_paused = val
        if self.btn_pause_self.isChecked() != val:
            self.btn_pause_self.blockSignals(True)
            self.btn_pause_self.setChecked(val)
            self.btn_pause_self.blockSignals(False)
        self.btn_pause_self.setText("▶ 恢复我说" if val else "🎤 暂停我说")
        self._update_status_indicator()

    def set_scenario(self, scenario: UsageScenario | str) -> None:
        scen = normalize_usage_scenario(scenario)
        self._scenario = scen
        self._listen_only = scen == UsageScenario.LISTEN_ONLY
        is_speak_only = scen == UsageScenario.SPEAK_ONLY

        self._you_box.setVisible(not self._listen_only)
        self.btn_pause_caller.setVisible(not is_speak_only)
        self.btn_pause_self.setVisible(is_speak_only)

        accent = "#10B981" if is_speak_only else "#38BDF8"
        self._idle_holder.setStyleSheet(f"background: transparent; border-left: 3px solid {accent};")
        self._idle_src.setText(self._idle_src_text())
        self._idle_tgt.setText(self._idle_tgt_text())

        for row in self._rows:
            if self._listen_only:
                row.setVisible(row.direction == Direction.DIR_B_MY_TO_ZH)
            elif is_speak_only:
                row.setVisible(row.direction == Direction.DIR_A_ZH_TO_MY)
            else:
                row.setVisible(True)
        self._update_status_indicator()

    def set_listen_only(self, listen_only: bool) -> None:
        self.set_scenario(UsageScenario.LISTEN_ONLY if listen_only else UsageScenario.BIDIRECTIONAL)

    def set_click_through(self, enabled: bool, *, emit_signal: bool = True) -> None:
        val = bool(enabled)
        if val == self._click_through:
            return
        self._click_through = val
        self._hover_override_active = False

        if not _set_win32_click_through(self, val):
            was_visible = self.isVisible()
            old_pos = self.pos()
            self.setWindowFlag(Qt.WindowType.WindowTransparentForInput, val)
            if was_visible:
                self.move(old_pos)
                self.show()
                self.raise_()

        if val:
            self._hover_unlock_timer.start()
        else:
            self._hover_unlock_timer.stop()

        self._apply_lock_button_style()
        self._update_status_indicator()
        self._apply_container_styles()
        if emit_signal:
            self.click_through_changed.emit(val)

    @property
    def is_click_through(self) -> bool:
        return self._click_through

    @property
    def row_count(self) -> int:
        return len(self._rows)

    def update_subtitle(self, rec: SubtitleRecord) -> None:
        if self._idle_holder.isVisible():
            self._idle_holder.setVisible(False)

        sb = self._scroll.verticalScrollBar()
        was_at_bottom = True if sb is None else (sb.value() >= sb.maximum() - 24)
        saved_scroll = 0 if sb is None else sb.value()
        self._auto_scroll_bottom = was_at_bottom

        replaces_ids = tuple(str(x) for x in (getattr(rec, "replaces_ids", ()) or ()) if x)
        insert_after_id = str(getattr(rec, "insert_after_id", "") or "")
        replace_set = set(replaces_ids)
        insert_row_idx: int | None = None
        insert_layout_idx: int | None = None

        if replace_set:
            matching_rows: list[tuple[int, _FlatSubtitleRow]] = [
                (i, r) for i, r in enumerate(self._rows) if r.utterance_id in replace_set
            ]
            if matching_rows:
                insert_row_idx = matching_rows[0][0]
                first_layout_idx = self._stream_layout.indexOf(matching_rows[0][1])
                if first_layout_idx >= 0:
                    insert_layout_idx = first_layout_idx
                for _i, old_row in reversed(matching_rows):
                    self._rows.remove(old_row)
                    self._stream_layout.removeWidget(old_row)
                    old_row.setParent(None)
                    old_row.deleteLater()
        elif insert_after_id:
            for i, existing_row in enumerate(self._rows):
                if existing_row.utterance_id == insert_after_id:
                    insert_row_idx = i + 1
                    anchor_layout_idx = self._stream_layout.indexOf(existing_row)
                    if anchor_layout_idx >= 0:
                        insert_layout_idx = anchor_layout_idx + 1
                    break

        row = _FlatSubtitleRow(
            rec,
            font_size=self._font_size,
            show_source=self._show_source,
            local_name=self._local_name,
            remote_name=self._remote_name,
            parent=self._stream_canvas,
        )
        if self._scenario == UsageScenario.LISTEN_ONLY and rec.direction == Direction.DIR_A_ZH_TO_MY:
            row.setVisible(False)
        elif self._scenario == UsageScenario.SPEAK_ONLY and rec.direction == Direction.DIR_B_MY_TO_ZH:
            row.setVisible(False)

        if insert_row_idx is not None and insert_layout_idx is not None:
            clamped_layout_idx = min(insert_layout_idx, max(0, self._stream_layout.count() - 1))
            self._stream_layout.insertWidget(clamped_layout_idx, row)
            self._rows.insert(min(insert_row_idx, len(self._rows)), row)
        else:
            insert_idx = max(0, self._stream_layout.count() - 1)
            self._stream_layout.insertWidget(insert_idx, row)
            self._rows.append(row)

        if rec.direction == Direction.DIR_B_MY_TO_ZH:
            caller_rows = [r for r in self._rows if r.direction == Direction.DIR_B_MY_TO_ZH]
            if caller_rows:
                self.lbl_caller_src = caller_rows[-1].lbl_src
                self.lbl_caller_tgt = caller_rows[-1].lbl_tgt
                if len(caller_rows) >= 2:
                    self.lbl_caller_prev = caller_rows[-2].lbl_tgt
        else:
            self.lbl_you_src = row.lbl_src
            self.lbl_you_tgt = row.lbl_tgt
            if row.lbl_back is not None:
                self.lbl_you_back = row.lbl_back

        # Cap history length to keep memory tiny
        while len(self._rows) > self._MAX_ROWS:
            oldest = self._rows.pop(0)
            self._stream_layout.removeWidget(oldest)
            oldest.setParent(None)
            oldest.deleteLater()

        if was_at_bottom:
            QTimer.singleShot(15, self._scroll_to_bottom)
        elif sb is not None:
            QTimer.singleShot(0, lambda v=saved_scroll: sb.setValue(min(v, sb.maximum())))

    def clear_subtitles(self) -> None:
        for row in self._rows:
            self._stream_layout.removeWidget(row)
            row.setParent(None)
            row.deleteLater()
        self._rows.clear()

        self._idle_src.setText(self._idle_src_text())
        self._idle_tgt.setText(self._idle_tgt_text())
        self._idle_holder.setVisible(True)
        self.lbl_caller_src = self._idle_src
        self.lbl_caller_tgt = self._idle_tgt
        self.lbl_caller_prev = QLabel("", self._you_box)
        self.lbl_caller_prev.setVisible(False)
        self.lbl_you_src = QLabel(self._idle_you_src_text(), self._you_box)
        self.lbl_you_tgt = QLabel(self._idle_you_tgt_text(), self._you_box)
        self.lbl_you_back = QLabel(_DEFAULT_YOU_BACK, self._you_box)

    def _on_hide_clicked(self) -> None:
        if self._click_through:
            self.set_click_through(False)
        self.hide()
        self.overlay_hidden.emit()

    # ------------------------------------------------------------------
    # Painting, Dragging & Cleanup
    # ------------------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 1))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_pos is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        self._drag_pos = None
        super().mouseReleaseEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._hover_unlock_timer.stop()
        super().closeEvent(event)
