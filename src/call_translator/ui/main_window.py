"""PySide6 Main Control Studio window (100% Chinese UI + 1-glance Soundcard Quick-Setup Bar)."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QAbstractNativeEventFilter, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSplitter,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ..audio.devices import DeviceInventory, endpoints_conflict, query_gpu_vram_mib
from ..audio.playback import play_test_tone
from ..core.compliance import audit_environment
from ..core.config import AppConfig, load_config, save_config
from ..core.types import (
    USAGE_SCENARIO_LABELS_ZH,
    AudioDeviceInfo,
    Direction,
    ModelTier,
    PendingConfirmation,
    PipelineState,
    QualityTier,
    SessionMode,
    SubtitleRecord,
    TelemetrySnapshot,
    UsageScenario,
    UtteranceEvent,
    normalize_usage_scenario,
)
from ..core.vram import GpuVramInfo, probe_gpu_vram
from ..languages.base import ScenarioExecutionPlan
from ..languages.planner import plan_scenario
from ..languages.registry import LANGUAGE_PROFILES, get_language_profile
from ..pipeline.session import TranslationSession
from ..text.glossary import GlossaryStore, get_glossary_path_for_lang, get_glossary_path_for_pair
from .download_dialog import AutoDownloadProgressDialog
from .error_messages import (
    build_friendly_status_line,
    is_cancelled_error,
    show_friendly_error_dialog,
)
from .subtitle_overlay import SubtitleOverlay
from .theme import get_app_icon, make_bilingual_font


def _format_refined_meta_prefix(replaces_ids: tuple[str, ...], insert_after_id: str) -> str:
    if len(replaces_ids) >= 2:
        return f"✨ 智能精修（优化 {len(replaces_ids)} 句）"
    if insert_after_id and not replaces_ids:
        return "✨ 智能重分精修"
    return "✨ 上下文智能精修"


def _lang_short_zh(code: str) -> str:
    norm = (code or "").strip().lower()
    if norm == "zh":
        return "中文"
    if norm == "my":
        return "缅语"
    try:
        return get_language_profile(norm).name_zh
    except KeyError:
        return norm or "未知语言"


def _lang_combo_label(code: str) -> str:
    prof = get_language_profile(code)
    base = f"{prof.name_zh} ({prof.code})"
    if prof.status != "production":
        return f"{base} [待验证]"
    return base

# Win32 global hotkey Ctrl+Alt+L for toggling overlay click-through from any app
_HOTKEY_ID_CLICK_THROUGH = 0xC701
_WM_HOTKEY = 0x0312
_MOD_ALT = 0x0001
_MOD_CONTROL = 0x0002
_MOD_NOREPEAT = 0x4000
_VK_L = 0x4C


class _WinGlobalHotkeyFilter(QAbstractNativeEventFilter):
    """Catches Windows WM_HOTKEY for global Ctrl+Alt+L overlay click-through toggle."""

    def __init__(self, hotkey_id: int, callback) -> None:
        super().__init__()
        self._hotkey_id = int(hotkey_id)
        self._callback = callback

    def nativeEventFilter(self, event_type, message):  # noqa: N802
        if sys.platform == "win32" and event_type in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            try:
                class _MSG(ctypes.Structure):
                    _fields_ = [
                        ("hwnd", ctypes.c_void_p),
                        ("message", ctypes.c_uint),
                        ("wParam", ctypes.c_size_t),
                        ("lParam", ctypes.c_ssize_t),
                        ("time", ctypes.c_uint),
                        ("pt_x", ctypes.c_long),
                        ("pt_y", ctypes.c_long),
                    ]

                msg = _MSG.from_address(int(message))
                if msg.message == _WM_HOTKEY and msg.wParam == self._hotkey_id:
                    self._callback()
                    return True, 0
            except Exception:
                pass
        return False, 0


class SessionSignalBridge(QObject):
    """Bridges TranslationSession background-thread callbacks onto the Qt GUI thread."""

    state_changed = Signal(object, str)
    subtitle_received = Signal(object)
    utterance_received = Signal(object)
    pending_added = Signal(object)
    confirmation_resolved = Signal(str, str)
    telemetry_received = Signal(object)
    diagnostic_received = Signal(str, str)
    error_received = Signal(str, object)

    # Async UI-action completions
    action_finished = Signal(str)
    action_failed = Signal(str, str)
    confirm_failed = Signal(str, str)
    idle_vram_updated = Signal(int, int, int, object, bool)
    quick_tone_done = Signal(bool, str)
    update_check_done = Signal(bool, object, str)
    update_stage_done = Signal(bool, object, str)
    compliance_checked = Signal(object)


class _PendingConfirmCard(QFrame):
    """Interactive critical-scene confirmation card for a queued Direction A utterance."""

    approve_requested = Signal(str, str, str)
    edit_respeak_requested = Signal(str, str, str)
    cancel_requested = Signal(str)

    def __init__(
        self,
        pending: PendingConfirmation,
        *,
        local_name: str = "中文",
        remote_name: str = "缅语",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.utterance_id = pending.utterance_id
        self._original_zh = pending.zh_source
        self._original_my = pending.my_translated
        src_name = _lang_short_zh(pending.src_lang) if pending.src_lang else local_name
        tgt_name = _lang_short_zh(pending.tgt_lang) if pending.tgt_lang else remote_name
        self.setObjectName("card_pending")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(6)

        hdr = QHBoxLayout()
        lbl_tag = QLabel(f"⏳ 等待确认播报  •  {pending.utterance_id}", self)
        lbl_tag.setStyleSheet("color: #FBBF24; font-weight: 700; font-size: 11px;")
        hdr.addWidget(lbl_tag)
        hdr.addStretch(1)
        lay.addLayout(hdr)
        if pending.glossary_hits:
            lbl_hits = QLabel(f"📌 命中术语：{'  |  '.join(pending.glossary_hits)}", self)
            lbl_hits.setTextFormat(Qt.TextFormat.PlainText)
            lbl_hits.setWordWrap(True)
            lbl_hits.setFont(make_bilingual_font(9))
            lbl_hits.setStyleSheet("color: #93C5FD;")
            lay.addWidget(lbl_hits)

        lbl_zh_hint = QLabel(f"我说的话（{src_name}，可直接改字，改完点重播会重新翻译）：", self)
        lbl_zh_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        lay.addWidget(lbl_zh_hint)

        self.edit_zh = QPlainTextEdit(self)
        self.edit_zh.setObjectName("edit_confirm_zh")
        self.edit_zh.setFont(make_bilingual_font(10))
        self.edit_zh.setPlainText(pending.zh_source)
        self.edit_zh.setFixedHeight(48)
        lay.addWidget(self.edit_zh)

        lbl_back = QLabel(f"回译核对（确认意思对不对）：{pending.back_translation or '—'}", self)
        lbl_back.setTextFormat(Qt.TextFormat.PlainText)
        lbl_back.setWordWrap(True)
        lbl_back.setFont(make_bilingual_font(9))
        lbl_back.setStyleSheet("color: #FDE68A;")
        lay.addWidget(lbl_back)

        lbl_edit_hint = QLabel(f"准备发给对方的{tgt_name}（也可直接编辑）：", self)
        lbl_edit_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        lay.addWidget(lbl_edit_hint)

        self.edit_my = QPlainTextEdit(self)
        self.edit_my.setObjectName("edit_confirm_my")
        self.edit_my.setFont(make_bilingual_font(11))
        self.edit_my.setPlainText(pending.my_translated)
        self.edit_my.setFixedHeight(64)
        lay.addWidget(self.edit_my)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)

        self.btn_approve = QPushButton("✅ 确认并播报", self)
        self.btn_approve.setObjectName("btn_approve")
        self.btn_approve.clicked.connect(lambda: self._emit_approve(edited=False))
        btn_row.addWidget(self.btn_approve)

        self.btn_edit_respeak = QPushButton("✏️ 修改并重播", self)
        self.btn_edit_respeak.setObjectName("btn_edit_respeak")
        self.btn_edit_respeak.clicked.connect(lambda: self._emit_approve(edited=True))
        btn_row.addWidget(self.btn_edit_respeak)

        self.btn_cancel = QPushButton("❌ 取消不发", self)
        self.btn_cancel.setObjectName("btn_cancel_confirm")
        self.btn_cancel.clicked.connect(self._on_cancel)
        btn_row.addWidget(self.btn_cancel)
        lay.addLayout(btn_row)

    def set_busy(self, busy: bool) -> None:
        self._set_buttons_enabled(not busy)

    def _set_buttons_enabled(self, enabled: bool) -> None:
        self.btn_approve.setEnabled(enabled)
        self.btn_edit_respeak.setEnabled(enabled)
        self.btn_cancel.setEnabled(enabled)

    def _emit_approve(self, *, edited: bool) -> None:
        self.set_busy(True)
        zh_txt = self.edit_zh.toPlainText().strip()
        my_txt = self.edit_my.toPlainText().strip()
        edited_zh = zh_txt if zh_txt != self._original_zh else ""
        if edited:
            edited_my = "" if edited_zh else my_txt
            self.edit_respeak_requested.emit(self.utterance_id, edited_my, edited_zh)
        else:
            edited_my = "" if (edited_zh or my_txt == self._original_my) else my_txt
            self.approve_requested.emit(self.utterance_id, edited_my, edited_zh)

    def _on_cancel(self) -> None:
        self.set_busy(True)
        self.cancel_requested.emit(self.utterance_id)


class MainWindow(QMainWindow):
    """Primary CallTranslator Studio Window (Chinese UI)."""

    _MAX_FEED_CARDS = 200

    _TIER_ITEMS: tuple[tuple[ModelTier, str], ...] = (
        (ModelTier.FLAGSHIP, "旗舰档"),
        (ModelTier.LOW_VRAM, "省显存档"),
        (ModelTier.CPU_FALLBACK, "极省CPU"),
    )

    _MODE_ITEMS: tuple[tuple[UsageScenario, str], ...] = (
        (UsageScenario.BIDIRECTIONAL, "双向通话"),
        (UsageScenario.LISTEN_ONLY, "仅译对方"),
        (UsageScenario.SPEAK_ONLY, "仅译我说的话"),
    )

    _VAD_PRESET_ITEMS: tuple[tuple[str, str], ...] = (
        ("auto_adaptive", "自适应断句"),
        ("fast_video", "快语速视频"),
        ("slow_call", "慢速通话"),
    )

    def __init__(
        self,
        session: TranslationSession | None = None,
        *,
        config: AppConfig | None = None,
        glossary: GlossaryStore | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("main_window")
        ico = get_app_icon()
        if not ico.isNull():
            self.setWindowIcon(ico)
        self.resize(1240, 860)
        self.setMinimumSize(960, 680)

        if session is not None:
            self._session = session
            self._config = session.config
            self._glossary = session.glossary
        else:
            self._config = config or load_config()
            explicit_glossary = glossary
            if explicit_glossary is None and self._config.glossary_path:
                explicit_glossary = GlossaryStore.load_json(Path(self._config.glossary_path))
            self._session = TranslationSession(config=self._config, glossary=explicit_glossary)
            self._glossary = self._session.glossary

        # R4 privacy invariant: always start every session strictly memory-only
        self._session.set_record_subtitles(False)

        self._bridge = SessionSignalBridge(self)
        self._wire_session_callbacks()

        self._busy_action = False
        self._is_starting = False
        self._updating_app = False
        self._closing = False
        self._gpu_info: GpuVramInfo | None = None
        self._active_plan: ScenarioExecutionPlan | None = None
        self._active_run_plan: ScenarioExecutionPlan | None = None
        self._pre_start_vram_used_mib: int = -1
        self._pre_start_gpu_info: GpuVramInfo | None = None
        self._pending_cards: dict[str, _PendingConfirmCard] = {}
        self._utterance_cards: dict[str, QFrame] = {}
        self._utterance_card_meta: dict[str, QLabel] = {}
        self._diag_dialog: object | None = None
        self._glossary_dialog: object | None = None
        self._model_manager_dialog: object | None = None
        self._active_download_dialog: AutoDownloadProgressDialog | None = None

        self._overlay = SubtitleOverlay(
            opacity=self._config.overlay_opacity,
            font_size=self._config.overlay_font_size,
            show_source=self._config.overlay_show_source,
            scenario=self._session.usage_scenario,
            local_name=_lang_short_zh(self._session.local_lang),
            remote_name=_lang_short_zh(self._session.remote_lang),
        )
        self._overlay.opacity_changed.connect(self._on_overlay_opacity_changed)
        self._overlay.overlay_hidden.connect(self._on_overlay_hidden_by_user)
        self._overlay.pause_caller_toggled.connect(self._on_overlay_pause_caller_toggled)
        self._overlay.pause_self_toggled.connect(self._on_overlay_pause_self_toggled)
        self._overlay.show_source_changed.connect(self._on_overlay_show_source_changed)
        self._overlay.font_size_changed.connect(self._on_overlay_font_size_changed)
        self._overlay.click_through_changed.connect(self._on_overlay_click_through_changed)
        self._overlay.start_stop_requested.connect(self._toggle_start_stop)

        self._tray_icon: QSystemTrayIcon | None = None
        self._hotkey_filter: _WinGlobalHotkeyFilter | None = None
        self._hotkey_registered = False

        self._build_ui()
        self._sync_ui_from_config()
        self._sync_language_labels()
        self._populate_quick_audio_bar()
        self._apply_session_mode_ui()
        # Instant-open optimization: render optimistic badges immediately; probe GPU/compliance async
        self.badge_compliance.setText("纯本地 · 离线")
        self.badge_compliance.setStyleSheet(
            "background: #064E3B; border: 1px solid #10B981; border-radius: 8px; "
            "padding: 4px 8px; color: #D1FAE5; font-size: 11px; font-weight: 700;"
        )
        self._refresh_monitor_conflict_ui()
        self._setup_tray_and_hotkey()

        QTimer.singleShot(40, self._refresh_compliance_badge_async)

        self._idle_vram_timer = QTimer(self)
        self._idle_vram_timer.setInterval(2500)
        self._idle_vram_timer.timeout.connect(self._poll_idle_vram_async)
        self._idle_vram_timer.start()
        QTimer.singleShot(60, self._poll_idle_vram_async)

        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setTimerType(Qt.TimerType.CoarseTimer)
        self._scroll_timer.setInterval(25)
        self._scroll_timer.timeout.connect(self._scroll_feed_to_bottom)

        if self._config.overlay_enabled:
            self._overlay.show()

    def _wire_session_callbacks(self) -> None:
        self._session.on_state_change = lambda st, msg: self._bridge.state_changed.emit(st, msg)
        self._session.on_subtitle = lambda rec: self._bridge.subtitle_received.emit(rec)
        self._session.on_utterance = lambda ev: self._bridge.utterance_received.emit(ev)
        self._session.on_pending_confirmation = lambda p: self._bridge.pending_added.emit(p)
        self._session.on_confirmation_resolved = lambda uid, res: self._bridge.confirmation_resolved.emit(uid, res)
        self._session.on_telemetry = lambda snap: self._bridge.telemetry_received.emit(snap)
        self._session.on_diagnostic = lambda tag, msg: self._bridge.diagnostic_received.emit(tag, msg)
        self._session.on_error = lambda msg, exc: self._bridge.error_received.emit(msg, exc)

        qconn = Qt.ConnectionType.QueuedConnection
        self._bridge.state_changed.connect(self._on_state_changed, qconn)
        self._bridge.subtitle_received.connect(self._on_subtitle_received, qconn)
        self._bridge.utterance_received.connect(self._on_utterance_received, qconn)
        self._bridge.pending_added.connect(self._on_pending_added, qconn)
        self._bridge.confirmation_resolved.connect(self._on_confirmation_resolved, qconn)
        self._bridge.telemetry_received.connect(self._on_telemetry_received, qconn)
        self._bridge.diagnostic_received.connect(self._on_diagnostic_received, qconn)
        self._bridge.error_received.connect(self._on_error_received, qconn)
        self._bridge.action_finished.connect(self._on_async_action_finished, qconn)
        self._bridge.action_failed.connect(self._on_async_action_failed, qconn)
        self._bridge.confirm_failed.connect(self._on_confirm_failed, qconn)
        self._bridge.idle_vram_updated.connect(self._on_idle_vram_updated, qconn)
        self._bridge.quick_tone_done.connect(self._on_quick_tone_done, qconn)
        self._bridge.update_check_done.connect(self._on_update_check_done, qconn)
        self._bridge.update_stage_done.connect(self._on_update_stage_done, qconn)
        self._bridge.compliance_checked.connect(self._apply_compliance_badge, qconn)

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(9)

        # 1. Top Header & Status Bar
        header = QFrame(central)
        header.setObjectName("header_bar")
        hdr_lay = QHBoxLayout(header)
        hdr_lay.setContentsMargins(12, 10, 12, 10)
        hdr_lay.setSpacing(10)

        self.btn_start_stop = QPushButton("▶ 开始通话翻译", header)
        self.btn_start_stop.setObjectName("btn_start_stop")
        self.btn_start_stop.setProperty("running", "false")
        self.btn_start_stop.setMinimumHeight(36)
        self.btn_start_stop.clicked.connect(self._toggle_start_stop)
        hdr_lay.addWidget(self.btn_start_stop)

        self.badge_state = QLabel("待机中", header)
        self.badge_state.setObjectName("badge_pipeline_state")
        self.badge_state.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge_state.setMinimumWidth(68)
        hdr_lay.addWidget(self.badge_state)

        self.combo_mode = QComboBox(header)
        self.combo_mode.setObjectName("combo_mode")
        self.combo_mode.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        for scen, label in self._MODE_ITEMS:
            self.combo_mode.addItem(label, scen.value)
            idx_m = self.combo_mode.count() - 1
            self.combo_mode.setItemData(idx_m, USAGE_SCENARIO_LABELS_ZH[scen][1], Qt.ItemDataRole.ToolTipRole)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_combo_changed)
        hdr_lay.addWidget(self.combo_mode)

        self.combo_tier = QComboBox(header)
        self.combo_tier.setObjectName("combo_tier")
        self.combo_tier.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_tier.setMinimumWidth(148)
        self.combo_tier.setToolTip("根据显卡实时可用显存自动匹配最高安全档位，超出安全预算的档位会自动锁定以防爆显存")
        self.combo_tier.addItem("旗舰极准 (检测中...)", QualityTier.ULTRA.value)
        self.combo_tier.addItem("省显存轻快", QualityTier.LITE.value)
        self.combo_tier.currentIndexChanged.connect(self._on_tier_combo_changed)
        hdr_lay.addWidget(self.combo_tier)

        self.bar_vram = QProgressBar(header)
        self.bar_vram.setObjectName("bar_vram")
        self.bar_vram.setRange(0, 6144)
        self.bar_vram.setValue(0)
        self.bar_vram.setFormat("显存检测中...")
        self.bar_vram.setMinimumWidth(150)
        self.bar_vram.setToolTip("GPU 显存实时监控（自动区分全机显存与本软件占用）")
        self.bar_vram.setProperty("over_budget", "false")
        hdr_lay.addWidget(self.bar_vram, 1)

        self.lbl_dir_a_latency = QLabel("我说→对方: -- ms", header)
        self.lbl_dir_a_latency.setObjectName("lbl_dir_a_latency")
        self.lbl_dir_a_latency.setStyleSheet(
            "background: #132820; border: 1px solid #1F5E48; border-radius: 7px; "
            "padding: 4px 8px; color: #6EE7B7; font-size: 11px; font-weight: 600;"
        )
        hdr_lay.addWidget(self.lbl_dir_a_latency)

        self.lbl_dir_b_latency = QLabel("对方→我看: -- ms", header)
        self.lbl_dir_b_latency.setObjectName("lbl_dir_b_latency")
        self.lbl_dir_b_latency.setStyleSheet(
            "background: #142236; border: 1px solid #264D78; border-radius: 7px; "
            "padding: 4px 8px; color: #93C5FD; font-size: 11px; font-weight: 600;"
        )
        hdr_lay.addWidget(self.lbl_dir_b_latency)

        self.badge_compliance = QLabel("纯本地离线 · 零联网", header)
        self.badge_compliance.setObjectName("badge_compliance")
        hdr_lay.addWidget(self.badge_compliance)

        root.addWidget(header)

        # 1b. Dynamic Language Pair + Model Manager + Hot-Update Bar
        lang_bar = QFrame(central)
        lang_bar.setObjectName("controls_bar")
        lang_lay = QHBoxLayout(lang_bar)
        lang_lay.setContentsMargins(12, 7, 12, 7)
        lang_lay.setSpacing(8)

        lbl_loc = QLabel("🗣️ 我方语言:", lang_bar)
        lbl_loc.setStyleSheet("color: #6EE7B7; font-weight: 700; font-size: 12px;")
        lang_lay.addWidget(lbl_loc)

        self.combo_local_lang = QComboBox(lang_bar)
        self.combo_local_lang.setObjectName("combo_local_lang")
        self.combo_local_lang.setMaxVisibleItems(14)
        self.combo_local_lang.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_local_lang.setToolTip("选择您对着麦克风说的语言（我方母语）")
        for prof in LANGUAGE_PROFILES.values():
            self.combo_local_lang.addItem(_lang_combo_label(prof.code), prof.code)
        self.combo_local_lang.currentIndexChanged.connect(self._on_local_lang_changed)
        lang_lay.addWidget(self.combo_local_lang)

        self.btn_swap_langs = QPushButton("⇄", lang_bar)
        self.btn_swap_langs.setObjectName("btn_swap_langs")
        self.btn_swap_langs.setFixedWidth(32)
        self.btn_swap_langs.setToolTip("快速互换我方语言与对方语言")
        self.btn_swap_langs.clicked.connect(self._on_swap_langs_clicked)
        lang_lay.addWidget(self.btn_swap_langs)

        lbl_rem = QLabel("🌐 对方语言:", lang_bar)
        lbl_rem.setStyleSheet("color: #93C5FD; font-weight: 700; font-size: 12px;")
        lang_lay.addWidget(lbl_rem)

        self.combo_remote_lang = QComboBox(lang_bar)
        self.combo_remote_lang.setObjectName("combo_remote_lang")
        self.combo_remote_lang.setMaxVisibleItems(14)
        self.combo_remote_lang.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_remote_lang.setToolTip("选择通话对方说的语言（标有 [待验证] 表示第一批待实测扩展语种）")
        for prof in LANGUAGE_PROFILES.values():
            self.combo_remote_lang.addItem(_lang_combo_label(prof.code), prof.code)
        self.combo_remote_lang.currentIndexChanged.connect(self._on_remote_lang_changed)
        lang_lay.addWidget(self.combo_remote_lang)

        self.lbl_lang_pair_badge = QLabel("", lang_bar)
        self.lbl_lang_pair_badge.setObjectName("lbl_lang_pair_badge")
        self.lbl_lang_pair_badge.setStyleSheet("color: #94A3B8; font-size: 11px; font-weight: 600;")
        lang_lay.addWidget(self.lbl_lang_pair_badge)

        lbl_vad = QLabel("⏱️ 断句:", lang_bar)
        lbl_vad.setStyleSheet("color: #CBD5E1; font-size: 11px; font-weight: 600;")
        lang_lay.addWidget(lbl_vad)

        self.combo_vad_preset = QComboBox(lang_bar)
        self.combo_vad_preset.setObjectName("combo_vad_preset")
        self.combo_vad_preset.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.combo_vad_preset.setToolTip(
            "自适应语音断句节奏：\n"
            "• 自适应断句（推荐）：实时感知语速与背景音乐底噪，快语速自动收紧、慢语速保留停顿\n"
            "• 快语速视频：针对新闻/短视频连贯口播优化防硬切\n"
            "• 慢速通话：保留更长思考停顿，避免把一句话切碎"
        )
        for p_key, p_lbl in self._VAD_PRESET_ITEMS:
            self.combo_vad_preset.addItem(p_lbl, p_key)
        self.combo_vad_preset.currentIndexChanged.connect(self._on_vad_preset_changed)
        lang_lay.addWidget(self.combo_vad_preset)

        lang_lay.addStretch(1)

        self.btn_model_manager = QPushButton("📦 模型中心", lang_bar)
        self.btn_model_manager.setObjectName("btn_model_manager")
        self.btn_model_manager.setToolTip("打开模型管理中心：按当前语言、场景与显存档位最小化下载、离线导入与清理未用模型")
        self.btn_model_manager.clicked.connect(self._open_model_manager)
        lang_lay.addWidget(self.btn_model_manager)

        self.btn_check_update = QPushButton("🔄 检查更新", lang_bar)
        self.btn_check_update.setObjectName("btn_check_update")
        self.btn_check_update.setToolTip("从配置的更新源检查、下载校验并准备应用热更新")
        self.btn_check_update.clicked.connect(self._on_check_update_clicked)
        lang_lay.addWidget(self.btn_check_update)

        root.addWidget(lang_bar)

        # 1c. Real GPU Adapter + VRAM-Aware Execution Plan & Lock Status Strip (2 compact rows, zero clipping)
        plan_bar = QFrame(central)
        plan_bar.setObjectName("plan_info_bar")
        plan_outer = QVBoxLayout(plan_bar)
        plan_outer.setContentsMargins(12, 6, 12, 6)
        plan_outer.setSpacing(3)

        plan_row1 = QHBoxLayout()
        plan_row1.setSpacing(8)

        self.lbl_gpu_info = QLabel("🎮 正在检测本机显卡与可用显存...", plan_bar)
        self.lbl_gpu_info.setObjectName("lbl_gpu_info")
        self.lbl_gpu_info.setWordWrap(True)
        self.lbl_gpu_info.setStyleSheet("color: #93C5FD; font-size: 11px; font-weight: 700;")
        plan_row1.addWidget(self.lbl_gpu_info, 1)

        self.lbl_vram_lock_notice = QLabel("", plan_bar)
        self.lbl_vram_lock_notice.setObjectName("lbl_vram_lock_notice")
        self.lbl_vram_lock_notice.setVisible(False)
        self.lbl_vram_lock_notice.setStyleSheet(
            "background: #422006; border: 1px solid #F59E0B; border-radius: 6px; "
            "padding: 2px 7px; color: #FDE68A; font-size: 11px; font-weight: 700;"
        )
        plan_row1.addWidget(self.lbl_vram_lock_notice, 0, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        plan_outer.addLayout(plan_row1)

        self.lbl_plan_recipe = QLabel("⚡ 正在根据当前语种与场景匹配最高安全档位...", plan_bar)
        self.lbl_plan_recipe.setObjectName("lbl_plan_recipe")
        self.lbl_plan_recipe.setWordWrap(True)
        self.lbl_plan_recipe.setStyleSheet("color: #6EE7B7; font-size: 11px; font-weight: 600;")
        plan_outer.addWidget(self.lbl_plan_recipe)

        root.addWidget(plan_bar)

        # 2. 1-Glance Beginner Soundcard Quick-Setup Bar (3 slots + 1-click auto + call app hint)
        quick_audio = QFrame(central)
        quick_audio.setObjectName("audio_quick_bar")
        qa_outer = QVBoxLayout(quick_audio)
        qa_outer.setContentsMargins(12, 8, 12, 8)
        qa_outer.setSpacing(6)

        qa_row = QHBoxLayout()
        qa_row.setSpacing(8)

        lbl_qmic = QLabel("① 🎤 我说话的麦:", quick_audio)
        lbl_qmic.setStyleSheet("color: #6EE7B7; font-weight: 700; font-size: 12px;")
        qa_row.addWidget(lbl_qmic)

        self.combo_quick_mic = QComboBox(quick_audio)
        self.combo_quick_mic.setObjectName("combo_quick_mic")
        self.combo_quick_mic.setMinimumWidth(88)
        self.combo_quick_mic.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_quick_mic.setToolTip("选择您说话的物理麦克风（耳机麦或电脑麦）")
        self.combo_quick_mic.currentIndexChanged.connect(lambda _i: self._on_quick_audio_changed())
        qa_row.addWidget(self.combo_quick_mic, 1)

        lbl_qlb = QLabel("② 🎧 听对方的耳机:", quick_audio)
        lbl_qlb.setStyleSheet("color: #93C5FD; font-weight: 700; font-size: 12px;")
        qa_row.addWidget(lbl_qlb)

        self.combo_quick_loopback = QComboBox(quick_audio)
        self.combo_quick_loopback.setObjectName("combo_quick_loopback")
        self.combo_quick_loopback.setMinimumWidth(88)
        self.combo_quick_loopback.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_quick_loopback.setToolTip("选择您戴着听对方声音的耳机，软件会自动从这里抓对方语音来翻译")
        self.combo_quick_loopback.currentIndexChanged.connect(lambda _i: self._on_quick_audio_changed())
        qa_row.addWidget(self.combo_quick_loopback, 1)

        lbl_qvc = QLabel("③ 🔊 给对方听的虚拟麦:", quick_audio)
        lbl_qvc.setStyleSheet("color: #FDE68A; font-weight: 700; font-size: 12px;")
        qa_row.addWidget(lbl_qvc)

        self.combo_quick_virtual_cable = QComboBox(quick_audio)
        self.combo_quick_virtual_cable.setObjectName("combo_quick_virtual_cable")
        self.combo_quick_virtual_cable.setMinimumWidth(92)
        self.combo_quick_virtual_cable.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combo_quick_virtual_cable.setToolTip("软件会把翻译好的语音播到这里；请在微信/Teams/Zoom里把麦克风选成这个虚拟声卡")
        self.combo_quick_virtual_cable.currentIndexChanged.connect(lambda _i: self._on_quick_audio_changed())
        qa_row.addWidget(self.combo_quick_virtual_cable, 1)

        self.btn_quick_auto_audio = QPushButton("✨ 一键自动配好", quick_audio)
        self.btn_quick_auto_audio.setObjectName("btn_quick_auto_audio")
        self.btn_quick_auto_audio.setToolTip("不懂选哪个？点这里自动选好最合适的麦克风、耳机和虚拟声卡")
        self.btn_quick_auto_audio.clicked.connect(self._on_quick_auto_audio)
        qa_row.addWidget(self.btn_quick_auto_audio)

        self.btn_quick_test_tone = QPushButton("🔔 测虚拟麦", quick_audio)
        self.btn_quick_test_tone.setObjectName("btn_quick_test_tone")
        self.btn_quick_test_tone.setToolTip("向虚拟声卡发一声“滴”，测试通话软件里的麦克风条会不会跳动")
        self.btn_quick_test_tone.clicked.connect(self._on_quick_test_tone)
        qa_row.addWidget(self.btn_quick_test_tone)

        qa_outer.addLayout(qa_row)

        self.lbl_quick_call_hint = QLabel("", quick_audio)
        self.lbl_quick_call_hint.setObjectName("lbl_quick_call_hint")
        self.lbl_quick_call_hint.setWordWrap(True)
        self.lbl_quick_call_hint.setStyleSheet("color: #BAE6FD; font-size: 11px;")
        qa_outer.addWidget(self.lbl_quick_call_hint)

        root.addWidget(quick_audio)

        # 3. Quick Audio Controls Bar
        controls = QFrame(central)
        controls.setObjectName("controls_bar")
        ctl_lay = QHBoxLayout(controls)
        ctl_lay.setContentsMargins(10, 7, 10, 7)
        ctl_lay.setSpacing(6)

        self.btn_mute_mic = QPushButton("🎤 静音麦", controls)
        self.btn_mute_mic.setObjectName("btn_mute_mic")
        self.btn_mute_mic.setCheckable(True)
        self.btn_mute_mic.setToolTip("暂停转录和翻译自己说的话")
        self.btn_mute_mic.toggled.connect(self._on_mute_mic_toggled)
        ctl_lay.addWidget(self.btn_mute_mic)

        self.btn_mute_loopback = QPushButton("🎧 暂停译对方", controls)
        self.btn_mute_loopback.setObjectName("btn_mute_loopback")
        self.btn_mute_loopback.setCheckable(True)
        self.btn_mute_loopback.setToolTip("暂停转录和翻译听到的对方声音（仍可在耳机中正常听到原声）")
        self.btn_mute_loopback.toggled.connect(self._on_mute_loopback_toggled)
        ctl_lay.addWidget(self.btn_mute_loopback)

        self.btn_mute_tts = QPushButton("🔊 暂停发音", controls)
        self.btn_mute_tts.setObjectName("btn_mute_tts")
        self.btn_mute_tts.setCheckable(True)
        self.btn_mute_tts.setToolTip("暂停把翻译后的缅语发音播报给对方")
        self.btn_mute_tts.toggled.connect(self._on_mute_tts_toggled)
        ctl_lay.addWidget(self.btn_mute_tts)

        self.btn_barge_in = QPushButton("✋ 打断播报", controls)
        self.btn_barge_in.setObjectName("btn_barge_in")
        self.btn_barge_in.setToolTip("对方插话或说错想立刻停掉正在读的缅语时点这里")
        self.btn_barge_in.clicked.connect(self._on_barge_in_clicked)
        ctl_lay.addWidget(self.btn_barge_in)

        self.chk_local_monitor = QCheckBox("🎧 监听", controls)
        self.chk_local_monitor.setObjectName("chk_local_monitor")
        self.chk_local_monitor.setToolTip("勾选后可在独立副耳机/音箱听到发给对方的翻译语音（平时建议关闭防回声）")
        self.chk_local_monitor.toggled.connect(self._on_local_monitor_toggled)
        ctl_lay.addWidget(self.chk_local_monitor)

        self.slider_monitor_gain = QSlider(Qt.Orientation.Horizontal, controls)
        self.slider_monitor_gain.setObjectName("slider_monitor_gain")
        self.slider_monitor_gain.setRange(0, 100)
        self.slider_monitor_gain.setFixedWidth(64)
        self.slider_monitor_gain.valueChanged.connect(self._on_monitor_gain_changed)
        ctl_lay.addWidget(self.slider_monitor_gain)

        self.lbl_monitor_warn = QLabel("", controls)
        self.lbl_monitor_warn.setObjectName("lbl_monitor_warn")
        self.lbl_monitor_warn.setStyleSheet("color: #F87171; font-size: 11px; font-weight: 600;")
        ctl_lay.addWidget(self.lbl_monitor_warn)

        ctl_lay.addStretch(1)

        self.chk_context_refine = QCheckBox("✨ 上下文精修", controls)
        self.chk_context_refine.setObjectName("chk_context_refine")
        self.chk_context_refine.setToolTip(
            "对方停顿且空闲时，用上下文对连续 2–3 句做二次精修合并（仅译对方默认开启，双向通话默认关闭；不阻塞实时首句字幕）"
        )
        self.chk_context_refine.toggled.connect(self._on_context_refine_toggled)
        ctl_lay.addWidget(self.chk_context_refine)

        self.chk_floating_overlay = QCheckBox("🪟 悬浮字幕", controls)
        self.chk_floating_overlay.setObjectName("chk_floating_overlay")
        self.chk_floating_overlay.toggled.connect(self._on_overlay_toggled)
        ctl_lay.addWidget(self.chk_floating_overlay)

        self.btn_overlay_unlock = QPushButton("🔓 解除穿透", controls)
        self.btn_overlay_unlock.setObjectName("btn_overlay_unlock")
        self.btn_overlay_unlock.setToolTip("关闭悬浮字幕的鼠标穿透锁定，恢复拖动与按钮操作")
        self.btn_overlay_unlock.setVisible(False)
        self.btn_overlay_unlock.clicked.connect(self._on_unlock_overlay_clicked)
        ctl_lay.addWidget(self.btn_overlay_unlock)

        self.btn_setup_guide = QPushButton("📘 新手向导", controls)
        self.btn_setup_guide.setObjectName("btn_setup_guide")
        self.btn_setup_guide.setToolTip("新手 4 步配置向导")
        self.btn_setup_guide.clicked.connect(self._open_setup_wizard)
        ctl_lay.addWidget(self.btn_setup_guide)

        self.btn_diagnostics = QPushButton("🎚️ 声卡检测", controls)
        self.btn_diagnostics.setObjectName("btn_diagnostics")
        self.btn_diagnostics.setToolTip("声卡高级检测与实时音量表")
        self.btn_diagnostics.clicked.connect(self._open_diagnostics)
        ctl_lay.addWidget(self.btn_diagnostics)

        self.btn_glossary = QPushButton("📖 专有名词表", controls)
        self.btn_glossary.setObjectName("btn_glossary")
        self.btn_glossary.clicked.connect(self._open_glossary)
        ctl_lay.addWidget(self.btn_glossary)

        root.addWidget(controls)

        # 4. Center Splitter: Bilingual Feed (left) + Critical-Scene Confirmation Panel (right)
        splitter = QSplitter(Qt.Orientation.Horizontal, central)
        splitter.setObjectName("main_splitter")

        # Left: Bilingual Subtitle Feed
        feed_container = QWidget(splitter)
        feed_box = QVBoxLayout(feed_container)
        feed_box.setContentsMargins(0, 0, 0, 0)
        feed_box.setSpacing(6)

        feed_hdr = QHBoxLayout()
        lbl_feed = QLabel("💬 实时双语对话记录", feed_container)
        lbl_feed.setStyleSheet("font-size: 13px; font-weight: 700; color: #E2E8F0;")
        feed_hdr.addWidget(lbl_feed)
        feed_hdr.addStretch(1)
        self.lbl_echo_status = QLabel("防回声已拦截: 0 条", feed_container)
        self.lbl_echo_status.setObjectName("lbl_echo_status")
        self.lbl_echo_status.setStyleSheet("color: #94A3B8; font-size: 11px;")
        feed_hdr.addWidget(self.lbl_echo_status)
        feed_box.addLayout(feed_hdr)

        self.feed_scroll = QScrollArea(feed_container)
        self.feed_scroll.setObjectName("feed_scroll")
        self.feed_scroll.setWidgetResizable(True)
        self._feed_inner = QWidget(self.feed_scroll)
        self._feed_inner.setObjectName("scroll_canvas")
        self._feed_layout = QVBoxLayout(self._feed_inner)
        self._feed_layout.setContentsMargins(10, 10, 10, 10)
        self._feed_layout.setSpacing(8)
        self._feed_layout.addStretch(1)
        self.feed_scroll.setWidget(self._feed_inner)
        feed_box.addWidget(self.feed_scroll, 1)

        splitter.addWidget(feed_container)

        # Right: Critical-Scene Confirmation Panel
        confirm_panel = QFrame(splitter)
        confirm_panel.setObjectName("confirm_panel")
        confirm_panel.setMinimumWidth(350)
        conf_lay = QVBoxLayout(confirm_panel)
        conf_lay.setContentsMargins(10, 10, 10, 10)
        conf_lay.setSpacing(8)

        self.chk_confirm_before_speak = QCheckBox(
            "✅ 关键句子先确认再发音（防翻错）",
            confirm_panel,
        )
        self.chk_confirm_before_speak.setObjectName("chk_confirm_before_speak")
        self.chk_confirm_before_speak.setStyleSheet("font-weight: 700; color: #FDE68A;")
        self.chk_confirm_before_speak.toggled.connect(self._on_confirm_toggle)
        conf_lay.addWidget(self.chk_confirm_before_speak)

        self.lbl_confirm_hint = QLabel(
            "平时不勾即可自动实时播报；谈金额、地址、时间等重要信息时勾选此项，软件会先在下方显示「回译核对」，您看懂确认没翻错再点“确认并播报”。",
            confirm_panel,
        )
        self.lbl_confirm_hint.setWordWrap(True)
        self.lbl_confirm_hint.setStyleSheet("color: #94A3B8; font-size: 11px;")
        conf_lay.addWidget(self.lbl_confirm_hint)

        self.confirm_scroll = QScrollArea(confirm_panel)
        self.confirm_scroll.setObjectName("confirm_scroll")
        self.confirm_scroll.setWidgetResizable(True)
        self._confirm_inner = QWidget(self.confirm_scroll)
        self._confirm_inner.setObjectName("scroll_canvas")
        self._confirm_layout = QVBoxLayout(self._confirm_inner)
        self._confirm_layout.setContentsMargins(6, 6, 6, 6)
        self._confirm_layout.setSpacing(8)
        self._confirm_layout.addStretch(1)
        self.confirm_scroll.setWidget(self._confirm_inner)
        conf_lay.addWidget(self.confirm_scroll, 1)

        splitter.addWidget(confirm_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        root.addWidget(splitter, 1)

        # 5. Privacy & Subtitle Recording Bar
        privacy = QFrame(central)
        privacy.setObjectName("privacy_bar")
        prv_lay = QHBoxLayout(privacy)
        prv_lay.setContentsMargins(12, 8, 12, 8)
        prv_lay.setSpacing(10)

        self.lbl_privacy_status = QLabel("🔒 仅当前显示（不自动保存记录）", privacy)
        self.lbl_privacy_status.setObjectName("lbl_privacy_status")
        prv_lay.addWidget(self.lbl_privacy_status)

        self.chk_record_subtitles = QCheckBox("记录本次字幕", privacy)
        self.chk_record_subtitles.setObjectName("chk_record_subtitles")
        self.chk_record_subtitles.toggled.connect(self._on_record_subtitles_toggled)
        prv_lay.addWidget(self.chk_record_subtitles)

        self.lbl_status_msg = QLabel("准备就绪，点击左上角绿色按钮即可开始", privacy)
        self.lbl_status_msg.setObjectName("lbl_status_msg")
        self.lbl_status_msg.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.lbl_status_msg.setStyleSheet("color: #94A3B8; font-size: 11px;")
        prv_lay.addWidget(self.lbl_status_msg, 1)

        self.btn_export_subtitles = QPushButton("💾 导出字幕", privacy)
        self.btn_export_subtitles.setObjectName("btn_export_subtitles")
        self.btn_export_subtitles.clicked.connect(self._export_subtitles)
        prv_lay.addWidget(self.btn_export_subtitles)

        self.btn_clear_session = QPushButton("🗑️ 清空屏幕", privacy)
        self.btn_clear_session.setObjectName("btn_clear_session")
        self.btn_clear_session.clicked.connect(self._clear_session_feed)
        prv_lay.addWidget(self.btn_clear_session)

        root.addWidget(privacy)

        self._apply_state_badge_style(self._session.state)

    # ------------------------------------------------------------------
    # Quick Soundcard Bar Helpers
    # ------------------------------------------------------------------

    def _populate_quick_audio_bar(self) -> None:
        inv: DeviceInventory = self._session.inventory
        cfg = self._session.config
        rec = inv.recommended_defaults()

        def _fill(combo: QComboBox, devs: list[AudioDeviceInfo], saved_name: str, fallback: AudioDeviceInfo | None) -> None:
            combo.blockSignals(True)
            combo.clear()
            for dev in devs:
                tags: list[str] = []
                if dev.is_default:
                    tags.append("默认")
                if dev.is_virtual_cable:
                    tags.append("虚拟声卡")
                suffix = f" [{'｜'.join(tags)}]" if tags else ""
                clean_name = dev.name.replace(" [Loopback]", "")
                combo.addItem(f"{clean_name}{suffix}", dev.name)
            target = saved_name or (fallback.name if fallback else "")
            if target:
                idx = combo.findData(target)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        _fill(self.combo_quick_mic, inv.inputs, cfg.mic_device_name, rec.get("mic"))
        _fill(self.combo_quick_loopback, inv.loopbacks, cfg.loopback_device_name, rec.get("loopback"))
        _fill(self.combo_quick_virtual_cable, inv.outputs, cfg.virtual_cable_name, rec.get("virtual_cable"))
        self._update_quick_call_hint()

    def _update_quick_call_hint(self) -> None:
        inv = self._session.inventory
        lb_name = str(self.combo_quick_loopback.currentData() or "").replace(" [Loopback]", "")
        hp = lb_name or "您的耳机"
        loc_short = _lang_short_zh(self._session.local_lang)
        rem_short = _lang_short_zh(self._session.remote_lang)
        scen = self._session.usage_scenario
        if scen == UsageScenario.LISTEN_ONLY:
            self.lbl_quick_call_hint.setText(
                f"💡 仅译对方模式：只需选好「② 听对方的耳机（{hp}）」，无需麦克风和虚拟声卡，不加载己方识别与发音模型！"
            )
            return
        virt_in = [d for d in inv.inputs if d.is_virtual_cable]
        vc_out_name = str(self.combo_quick_virtual_cable.currentData() or "")
        if virt_in:
            call_mic = virt_in[0].name
        elif "voicemod" in vc_out_name.lower():
            call_mic = "麦克风 (Voicemod Virtual Audio Device)"
        elif "cable" in vc_out_name.lower():
            call_mic = "CABLE Output (VB-Audio Virtual Cable)"
        else:
            call_mic = "请先安装 VB-Cable 或 Voicemod 虚拟声卡"
        if scen == UsageScenario.SPEAK_ONLY:
            self.lbl_quick_call_hint.setText(
                f"💡 仅译我说的话模式：只需选好「① 我说话的麦」与「③ 虚拟麦」，通话软件麦克风选「{call_mic}」（播报{rem_short}），不加载对方识别模型、不捕获扬声器！"
            )
            return
        self.lbl_quick_call_hint.setText(
            f"💡 通话软件（微信 / Teams / Zoom）只需改 2 处：① 麦克风选「{call_mic}」（播报{rem_short}）  ② 扬声器选「{hp}」，说{loc_short}译{rem_short}、听{rem_short}译{loc_short}！"
        )

    def _on_quick_audio_changed(self) -> None:
        mic_name = str(self.combo_quick_mic.currentData() or "")
        lb_name = str(self.combo_quick_loopback.currentData() or "")
        vc_name = str(self.combo_quick_virtual_cable.currentData() or "")
        ok, msg = self._session.select_devices(
            mic_name=mic_name,
            loopback_name=lb_name,
            virtual_cable_name=vc_name,
            monitor_name=self._session.config.monitor_device_name,
        )
        self._update_quick_call_hint()
        self._refresh_monitor_conflict_ui()
        self.lbl_status_msg.setText("✅ 声卡已更新并生效" if ok else f"声卡提示：{msg}")

    def _on_quick_auto_audio(self) -> None:
        inv = self._session.inventory
        rec = inv.recommended_defaults()
        mic = rec.get("mic")
        lb = rec.get("loopback")
        vc = rec.get("virtual_cable")
        mon = rec.get("monitor")
        ok, msg = self._session.select_devices(
            mic_name=mic.name if mic else "",
            loopback_name=lb.name if lb else "",
            virtual_cable_name=vc.name if vc else "",
            monitor_name=mon.name if mon else "",
        )
        self._populate_quick_audio_bar()
        self._refresh_monitor_conflict_ui()
        self.lbl_status_msg.setText("✨ 已一键自动配好最佳麦克风、耳机与虚拟声卡！" if ok else f"自动匹配提示：{msg}")

    def _on_quick_test_tone(self) -> None:
        vc_name = str(self.combo_quick_virtual_cable.currentData() or "")
        dev = self._session.inventory.find_output(vc_name, prefer_virtual_cable=True)
        if dev is None:
            self.lbl_status_msg.setText("⚠️ 尚未检测到虚拟声卡，请先安装 VB-Cable 或 Voicemod。")
            return
        self.btn_quick_test_tone.setEnabled(False)
        self.lbl_status_msg.setText(f"🔔 正在向「{dev.name}」发送测试“滴”声...")

        def _worker() -> None:
            try:
                play_test_tone(dev, freq=440.0, duration_s=0.6, amplitude=0.22)
                self._bridge.quick_tone_done.emit(True, f"✅ 测试“滴”声已发送至「{dev.name}」，可查看通话软件麦克风条是否跳动！")
            except Exception as exc:
                self._bridge.quick_tone_done.emit(False, f"❌ 虚拟麦发声测试失败：{exc}")

        threading.Thread(target=_worker, name="QuickToneWorker", daemon=True).start()

    def _on_quick_tone_done(self, _ok: bool, msg: str) -> None:
        self.btn_quick_test_tone.setEnabled(True)
        self.lbl_status_msg.setText(msg)

    # ------------------------------------------------------------------
    # Config Sync & Compliance Badge
    # ------------------------------------------------------------------

    def _sync_ui_from_config(self) -> None:
        cfg = self._session.config
        scen = self._session.usage_scenario
        mode_idx = self.combo_mode.findData(scen.value)
        if mode_idx >= 0:
            self.combo_mode.blockSignals(True)
            self.combo_mode.setCurrentIndex(mode_idx)
            self.combo_mode.blockSignals(False)

        vad_idx = self.combo_vad_preset.findData(cfg.vad_preset)
        if vad_idx >= 0:
            self.combo_vad_preset.blockSignals(True)
            self.combo_vad_preset.setCurrentIndex(vad_idx)
            self.combo_vad_preset.blockSignals(False)

        loc_idx = self.combo_local_lang.findData(self._session.local_lang)
        if loc_idx >= 0:
            self.combo_local_lang.blockSignals(True)
            self.combo_local_lang.setCurrentIndex(loc_idx)
            self.combo_local_lang.blockSignals(False)

        rem_idx = self.combo_remote_lang.findData(self._session.remote_lang)
        if rem_idx >= 0:
            self.combo_remote_lang.blockSignals(True)
            self.combo_remote_lang.setCurrentIndex(rem_idx)
            self.combo_remote_lang.blockSignals(False)

        self.btn_mute_mic.blockSignals(True)
        self.btn_mute_mic.setChecked(cfg.mic_muted)
        self.btn_mute_mic.setText("🔇 已静音麦" if cfg.mic_muted else "🎤 静音麦")
        self.btn_mute_mic.blockSignals(False)
        self._overlay.set_self_paused(cfg.mic_muted)

        self.btn_mute_loopback.blockSignals(True)
        self.btn_mute_loopback.setChecked(cfg.loopback_muted)
        self.btn_mute_loopback.setText("🔇 已暂停对方" if cfg.loopback_muted else "🎧 暂停译对方")
        self.btn_mute_loopback.blockSignals(False)
        self._overlay.set_caller_paused(cfg.loopback_muted)

        self.btn_mute_tts.blockSignals(True)
        self.btn_mute_tts.setChecked(cfg.tts_muted)
        self.btn_mute_tts.setText("🔇 已暂停发音" if cfg.tts_muted else "🔊 暂停发音")
        self.btn_mute_tts.blockSignals(False)

        self.chk_local_monitor.blockSignals(True)
        self.chk_local_monitor.setChecked(cfg.local_monitor_enabled)
        self.chk_local_monitor.blockSignals(False)

        self.slider_monitor_gain.blockSignals(True)
        self.slider_monitor_gain.setValue(int(round(cfg.local_monitor_gain * 100)))
        self.slider_monitor_gain.blockSignals(False)

        self.chk_floating_overlay.blockSignals(True)
        self.chk_floating_overlay.setChecked(cfg.overlay_enabled)
        self.chk_floating_overlay.blockSignals(False)

        self.chk_confirm_before_speak.blockSignals(True)
        self.chk_confirm_before_speak.setChecked(cfg.confirm_before_speak)
        self.chk_confirm_before_speak.blockSignals(False)

        self.chk_record_subtitles.blockSignals(True)
        self.chk_record_subtitles.setChecked(cfg.record_subtitles)
        self.chk_record_subtitles.blockSignals(False)
        self._update_privacy_badge(None)

    def _refresh_compliance_badge_async(self) -> None:
        if self._closing:
            return

        def _worker() -> None:
            try:
                res = audit_environment(check_stubs=True)
                self._bridge.compliance_checked.emit(res)
            except Exception:
                pass

        threading.Thread(target=_worker, name="ComplianceAuditWorker", daemon=True).start()

    def _refresh_compliance_badge(self) -> None:
        self._apply_compliance_badge(audit_environment(check_stubs=True))

    def _apply_compliance_badge(self, res) -> None:
        if res.ok and res.offline_env_ready:
            self.badge_compliance.setText("纯本地 · 离线")
            self.badge_compliance.setToolTip("纯本地离线 · 零联网 · 零云端 API")
            self.badge_compliance.setStyleSheet(
                "background: #064E3B; border: 1px solid #10B981; border-radius: 8px; "
                "padding: 4px 8px; color: #D1FAE5; font-size: 11px; font-weight: 700;"
            )
        elif res.ok:
            self.badge_compliance.setText("纯本地模式 · 就绪")
            self.badge_compliance.setStyleSheet(
                "background: #1E3A8A; border: 1px solid #3B82F6; border-radius: 8px; "
                "padding: 4px 9px; color: #DBEAFE; font-size: 11px; font-weight: 700;"
            )
        else:
            self.badge_compliance.setText("⚠️ 环境异常警告")
            self.badge_compliance.setStyleSheet(
                "background: #7F1D1D; border: 1px solid #EF4444; border-radius: 8px; "
                "padding: 4px 9px; color: #FEE2E2; font-size: 11px; font-weight: 700;"
            )

    def _refresh_monitor_conflict_ui(self) -> None:
        scen = self._session.usage_scenario
        if scen == UsageScenario.LISTEN_ONLY:
            self.chk_local_monitor.setEnabled(False)
            self.slider_monitor_gain.setEnabled(False)
            self.lbl_monitor_warn.setText("")
            return
        if scen == UsageScenario.SPEAK_ONLY:
            self.chk_local_monitor.setEnabled(True)
            self.slider_monitor_gain.setEnabled(True)
            self.lbl_monitor_warn.setText("")
            return
        inv = self._session.inventory
        rec = inv.recommended_defaults()
        lb_name = self._session.config.loopback_device_name or (rec["loopback"].name if rec["loopback"] else "")
        mon_name = self._session.config.monitor_device_name or (rec["monitor"].name if rec["monitor"] else "")
        if endpoints_conflict(mon_name, lb_name):
            if self.chk_local_monitor.isChecked():
                self.chk_local_monitor.blockSignals(True)
                self.chk_local_monitor.setChecked(False)
                self.chk_local_monitor.blockSignals(False)
                self._session.set_local_monitor(False)
            self.chk_local_monitor.setEnabled(False)
            self.slider_monitor_gain.setEnabled(False)
            self.lbl_monitor_warn.setText("防回声：监听与耳机冲突已自动关闭")
        else:
            self.chk_local_monitor.setEnabled(True)
            self.slider_monitor_gain.setEnabled(True)
            self.lbl_monitor_warn.setText("")

    # ------------------------------------------------------------------
    # VRAM-Aware Tier Auto-Selection & Recipe Banner
    # ------------------------------------------------------------------

    @property
    def active_execution_plan(self) -> ScenarioExecutionPlan | None:
        if self._is_starting or self._session.is_running:
            return self._active_run_plan or self._session.execution_plan or self._active_plan
        return self._active_plan

    @property
    def _is_session_active(self) -> bool:
        return bool(self._is_starting or self._session.is_running)

    def _estimate_running_app_vram_mib(self, used_mib: int, proc_mib: int) -> int:
        """Estimate this app's GPU VRAM usage (covering child llama-server & crispasr subprocesses)."""
        if self._pre_start_vram_used_mib >= 0 and used_mib > self._pre_start_vram_used_mib:
            delta = used_mib - self._pre_start_vram_used_mib
            if delta >= 64:
                return delta
        plan = self._active_run_plan or self._session.execution_plan or self._active_plan
        if plan is not None and plan.estimated_vram_mib > 0:
            return plan.estimated_vram_mib
        return proc_mib if proc_mib > 0 else 0

    def _render_frozen_running_plan(self) -> None:
        """Render the frozen active plan while starting/running without re-evaluating post-load free VRAM."""
        plan = self._active_run_plan or self._session.execution_plan or self._active_plan
        if plan is None:
            return
        tier_zh = next(
            (ev.tier_name_zh for ev in plan.tiers if ev.tier == plan.selected_tier),
            plan.selected_tier,
        )
        dual_badge = " [双路ASR融合]" if plan.uses_dual_asr else ""
        status_prefix = "启动中" if self._is_starting else "运行中"
        self.lbl_plan_recipe.setText(f"⚡ {status_prefix} [{tier_zh}{dual_badge}]：{plan.recipe_display_zh}")

        # NEVER show a false post-load VRAM downgrade banner; only show if already downgraded BEFORE start
        if plan.was_downgraded:
            self.lbl_vram_lock_notice.setText("🛡️ 显存受限 · 已自动锁定最高安全档")
            self.lbl_vram_lock_notice.setToolTip(plan.downgrade_reason or "启动前显存受限，已自动锁定最高安全档位")
            self.lbl_vram_lock_notice.setVisible(True)
        else:
            self.lbl_vram_lock_notice.setVisible(False)
            self.lbl_vram_lock_notice.setText("")

    def _update_running_gpu_readout(
        self,
        *,
        gpu_name: str,
        total_mib: int,
        used_mib: int,
        free_mib: int,
        proc_mib: int,
    ) -> None:
        """Clearly separate 全机显存总占 vs 本软件占用 during an active translation session."""
        if total_mib <= 0 or used_mib < 0:
            return
        used_gib = used_mib / 1024.0
        total_gib = total_mib / 1024.0
        eff_free_mib = free_mib if free_mib >= 0 else max(0, total_mib - used_mib)
        free_gib = eff_free_mib / 1024.0
        app_mib = self._estimate_running_app_vram_mib(used_mib, proc_mib)
        app_gib = app_mib / 1024.0
        name_prefix = f"{gpu_name} · " if gpu_name else ""
        if app_mib > 0:
            self.lbl_gpu_info.setText(
                f"🎮 {name_prefix}全机显存 {used_gib:.1f} / {total_gib:.1f} GB（本软件约 +{app_gib:.1f} GB · 剩余 {free_gib:.1f} GB）"
            )
        else:
            self.lbl_gpu_info.setText(
                f"🎮 {name_prefix}全机显存 {used_gib:.1f} / {total_gib:.1f} GB（剩余 {free_gib:.1f} GB）"
            )

    def _sync_plan_controls_enabled(self) -> None:
        """Lock scenario/tier/language selectors while busy, starting, or actively running."""
        locked = self._busy_action or self._is_session_active
        self.combo_tier.setEnabled(not locked)
        self.combo_mode.setEnabled(not locked)
        self.combo_local_lang.setEnabled(not locked)
        self.combo_remote_lang.setEnabled(not locked)
        self.btn_swap_langs.setEnabled(not locked)
        self.combo_vad_preset.setEnabled(not self._busy_action)

    def _refresh_execution_plan_ui(
        self,
        *,
        auto_select_highest_safe: bool = False,
        available_vram_mib: int | None = None,
    ) -> ScenarioExecutionPlan | None:
        """Re-evaluate plan_scenario(...) for active (Language, Scenario, VRAM) and update combo_tier + locks."""
        # CRITICAL: Never re-evaluate against post-load free VRAM while starting or running (prevents self-subtraction loop!)
        if self._is_session_active:
            self._render_frozen_running_plan()
            return self._active_run_plan or self._session.execution_plan or self._active_plan

        cfg = self._session.config
        scen = self._session.usage_scenario
        rem_lang = self._session.remote_lang
        loc_lang = self._session.local_lang

        if available_vram_mib is not None:
            avail_mib: int | None = available_vram_mib
        elif self._gpu_info is not None:
            avail_mib = self._gpu_info.free_mib
            # If session models are somehow still warm in VRAM after non-unloading stop, avoid self-subtraction
            if (
                self._session.has_loaded_models
                and self._pre_start_vram_used_mib >= 0
                and self._gpu_info.used_mib > self._pre_start_vram_used_mib
            ):
                avail_mib = min(
                    self._gpu_info.total_mib,
                    avail_mib + (self._gpu_info.used_mib - self._pre_start_vram_used_mib),
                )
        else:
            # Avoid blocking cold GUI startup on synchronous nvidia-smi; async probe fills this in ~60ms
            return self._active_plan

        if str(cfg.quality_tier or "").strip().lower() == "balanced":
            cfg.quality_tier = "auto"
        req_tier: str | None = None if auto_select_highest_safe else cfg.quality_tier
        try:
            plan = plan_scenario(
                rem_lang,
                scen,
                available_vram_mib=avail_mib,
                requested_tier=req_tier,
                local_lang=loc_lang,
            )
        except Exception:
            return None

        self._active_plan = plan
        if auto_select_highest_safe:
            cfg.quality_tier = "auto"
        elif plan.was_downgraded:
            cfg.quality_tier = plan.selected_tier

        if plan.selected_tier == QualityTier.ULTRA.value:
            cfg.model_tier = ModelTier.FLAGSHIP
        elif plan.selected_tier == QualityTier.LITE.value and plan.estimated_vram_mib == 0:
            cfg.model_tier = ModelTier.CPU_FALLBACK
        else:
            cfg.model_tier = ModelTier.LOW_VRAM

        self.combo_tier.blockSignals(True)
        self.combo_tier.clear()
        model = self.combo_tier.model()
        locked_reasons: list[str] = []
        selected_tier_zh = plan.selected_tier
        selected_note = ""

        for ev in plan.tiers:
            est_gib = ev.recipe.estimated_vram_gib
            vram_str = "纯CPU" if est_gib <= 0 else f"{est_gib:.1f}G"
            if ev.tier == plan.selected_tier:
                selected_tier_zh = ev.tier_name_zh
                selected_note = ev.note_zh
            if ev.allowed:
                label = f"{ev.tier_name_zh} ({vram_str})"
                if ev.tier == plan.selected_tier and cfg.quality_tier == "auto":
                    label = f"{label} ★"
            else:
                label = f"🔒 {ev.tier_name_zh} ({vram_str}·显存不足)"
                locked_reasons.append(f"• {ev.tier_name_zh}：{ev.block_reason}")
            self.combo_tier.addItem(label, ev.tier)
            row_i = self.combo_tier.count() - 1
            tip = ev.block_reason if not ev.allowed else f"{ev.recipe.display_zh}\n{ev.recipe.description_zh}"
            if ev.note_zh:
                tip = f"{tip}\n说明：{ev.note_zh}"
            self.combo_tier.setItemData(row_i, tip, Qt.ItemDataRole.ToolTipRole)
            if isinstance(model, QStandardItemModel):
                item = model.item(row_i)
                if item is not None:
                    item.setEnabled(ev.allowed)

        sel_idx = self.combo_tier.findData(plan.selected_tier)
        if sel_idx >= 0:
            self.combo_tier.setCurrentIndex(sel_idx)
        self.combo_tier.blockSignals(False)

        # Update recipe & lock banners
        dual_badge = " [双路ASR融合]" if plan.uses_dual_asr else ""
        self.lbl_plan_recipe.setText(f"⚡ 方案 [{selected_tier_zh}{dual_badge}]：{plan.recipe_display_zh}")
        recipe_tip = (
            f"当前语种：{_lang_short_zh(loc_lang)} ↔ {_lang_short_zh(rem_lang)}\n"
            f"当前场景：{USAGE_SCENARIO_LABELS_ZH[scen][0]}\n"
            f"选用档位：{selected_tier_zh}\n"
            f"模型组合：{plan.recipe_display_zh}\n"
            f"说明：{plan.selected_recipe.description_zh}"
        )
        if selected_note:
            recipe_tip = f"{recipe_tip}\n自适应优化：{selected_note}"
        self.lbl_plan_recipe.setToolTip(recipe_tip)

        if locked_reasons or plan.was_downgraded:
            self.lbl_vram_lock_notice.setText("🛡️ 显存受限 · 已自动锁定最高安全档")
            tip_lines = ["当前可用显存不足，已自动锁定最高安全档位以防爆显存："]
            if plan.downgrade_reason:
                tip_lines.append(plan.downgrade_reason)
            tip_lines.extend(locked_reasons)
            self.lbl_vram_lock_notice.setToolTip("\n".join(tip_lines))
            self.lbl_vram_lock_notice.setVisible(True)
        elif selected_note:
            self.lbl_vram_lock_notice.setText("ℹ️ 已自适应优化显存")
            self.lbl_vram_lock_notice.setToolTip(selected_note)
            self.lbl_vram_lock_notice.setVisible(True)
        else:
            self.lbl_vram_lock_notice.setVisible(False)
            self.lbl_vram_lock_notice.setText("")

        # Sync combo_tier overall tooltip with current lock status
        tier_tip = f"当前方案：{plan.recipe_display_zh}\n" + (
            "\n".join(locked_reasons) if locked_reasons else "所有档位均在当前显卡安全预算内"
        )
        self.combo_tier.setToolTip(tier_tip)
        return plan

    # ------------------------------------------------------------------
    # Async Session Controls
    # ------------------------------------------------------------------

    def _start_stop_label(self, running: bool) -> str:
        scen = self._session.usage_scenario
        if scen == UsageScenario.LISTEN_ONLY:
            return "⏹ 停止听译" if running else "▶ 开始听译对方"
        if scen == UsageScenario.SPEAK_ONLY:
            return "⏹ 停止说译" if running else "▶ 开始译我说的话"
        return "⏹ 停止翻译" if running else "▶ 开始通话翻译"

    def _apply_session_mode_ui(self) -> None:
        scen = self._session.usage_scenario
        dir_a_enabled = scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.SPEAK_ONLY)
        dir_b_enabled = scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY)

        self.btn_mute_mic.setEnabled(dir_a_enabled)
        self.btn_mute_tts.setEnabled(dir_a_enabled)
        self.btn_barge_in.setEnabled(dir_a_enabled)
        self.chk_confirm_before_speak.setEnabled(dir_a_enabled)
        self.combo_quick_mic.setEnabled(dir_a_enabled)
        self.combo_quick_virtual_cable.setEnabled(dir_a_enabled)
        self.btn_quick_test_tone.setEnabled(dir_a_enabled)

        self.btn_mute_loopback.setEnabled(dir_b_enabled)
        self.combo_quick_loopback.setEnabled(dir_b_enabled)
        self.chk_context_refine.setEnabled(dir_b_enabled)
        self.chk_context_refine.blockSignals(True)
        self.chk_context_refine.setChecked(self._session.config.effective_context_refine_enabled())
        self.chk_context_refine.blockSignals(False)

        if not dir_a_enabled:
            self.lbl_dir_a_latency.setText("我说→对方: 已关闭")
            self.lbl_dir_a_latency.setStyleSheet(
                "background: #161E28; border: 1px solid #2A3544; border-radius: 7px; "
                "padding: 4px 8px; color: #64748B; font-size: 11px; font-weight: 600;"
            )
        else:
            if "关闭" in self.lbl_dir_a_latency.text():
                self.lbl_dir_a_latency.setText("我说→对方: -- ms")
            self.lbl_dir_a_latency.setStyleSheet(
                "background: #132820; border: 1px solid #1F5E48; border-radius: 7px; "
                "padding: 4px 8px; color: #6EE7B7; font-size: 11px; font-weight: 600;"
            )

        if not dir_b_enabled:
            self.lbl_dir_b_latency.setText("对方→我看: 已关闭")
            self.lbl_dir_b_latency.setStyleSheet(
                "background: #161E28; border: 1px solid #2A3544; border-radius: 7px; "
                "padding: 4px 8px; color: #64748B; font-size: 11px; font-weight: 600;"
            )
        else:
            if "关闭" in self.lbl_dir_b_latency.text():
                self.lbl_dir_b_latency.setText("对方→我看: -- ms")
            self.lbl_dir_b_latency.setStyleSheet(
                "background: #142236; border: 1px solid #264D78; border-radius: 7px; "
                "padding: 4px 8px; color: #93C5FD; font-size: 11px; font-weight: 600;"
            )

        if not self._busy_action:
            running = self._session.is_running
            self.btn_start_stop.setText(self._start_stop_label(running))
            self.btn_start_stop.setProperty("running", "true" if running else "false")
            self.btn_start_stop.style().unpolish(self.btn_start_stop)
            self.btn_start_stop.style().polish(self.btn_start_stop)
            self._overlay.set_running_state(running, busy=False)

        self._overlay.set_scenario(scen)
        self._update_quick_call_hint()
        self._refresh_monitor_conflict_ui()
        self._sync_plan_controls_enabled()
        self._refresh_execution_plan_ui(auto_select_highest_safe=False)

    def _set_busy(self, busy: bool) -> None:
        self._busy_action = busy
        self.btn_start_stop.setEnabled(not busy)
        self._sync_plan_controls_enabled()
        self._overlay.set_running_state(self._session.is_running, busy=busy)

    def _toggle_start_stop(self) -> None:
        if self._busy_action:
            return
        if self._session.is_running:
            self._set_busy(True)
            self.btn_start_stop.setText("⏳ 正在停止并释放显存...")
            self._run_worker("stop", lambda: self._session.stop(unload_models=True))
        else:
            # Snapshot pre-load idle VRAM & freeze active plan BEFORE models load
            if self._active_plan is None and self._gpu_info is not None:
                self._refresh_execution_plan_ui(auto_select_highest_safe=(self._session.config.quality_tier == "auto"))
            plan_to_run = self._active_plan
            if plan_to_run is None:
                plan_to_run = self._session.compute_execution_plan(
                    available_vram_mib=(self._gpu_info.safe_budget_mib if self._gpu_info is not None else None),
                    budget_already_adjusted=(self._gpu_info is not None),
                )
                self._active_plan = plan_to_run

            # Fast pre-start missing-model check BEFORE loading heavy GPU models.
            # Skip only when start/load_models are mocked without an explicit preflight hook (e.g. CI smoke tests).
            should_preflight = (
                "check_plan_models_ready" in self._session.__dict__
                or (
                    "start" not in self._session.__dict__
                    and "load_models" not in self._session.__dict__
                    and not self._session._has_injected_engines
                )
            )
            if should_preflight:
                preflight = self._session.check_plan_models_ready(plan_to_run)
                if not preflight.ok:
                    self._start_auto_download_and_launch(plan_to_run, preflight)
                    return
                if preflight.fallback_notices_zh:
                    self.lbl_status_msg.setText("ℹ️ " + "；".join(preflight.fallback_notices_zh))

            self._begin_session_start(plan_to_run)

    def _start_auto_download_and_launch(self, plan_to_run: ScenarioExecutionPlan, preflight: Any) -> None:
        """Auto-download missing required models with live speed/ETA, then seamlessly start translation."""
        scen_label = self.combo_mode.currentText() or self._session.usage_scenario.value
        names_preview = "、".join(preflight.missing_names_zh)
        self.lbl_status_msg.setText(
            f"⬇️ 正在自动下载缺失模型（共 {len(preflight.missing_keys)} 项）：{names_preview}"
        )
        dlg = AutoDownloadProgressDialog(
            preflight.missing_keys,
            missing_names_zh=preflight.missing_names_zh,
            scenario_label=scen_label,
            hf_model_repo=self._session.config.hf_model_repo,
            parent=self,
        )
        self._active_download_dialog = dlg
        try:
            res = dlg.exec()
        finally:
            self._active_download_dialog = None

        if dlg.was_cancelled:
            self.lbl_status_msg.setText("已取消模型下载")
            return
        if dlg.error_exc is not None:
            self.lbl_status_msg.setText(build_friendly_status_line(dlg.error_exc, action_zh="download"))
            if not self._closing:
                show_friendly_error_dialog(self, "模型下载未完成", dlg.error_exc, action_zh="download")
            return
        if res != int(QDialog.DialogCode.Accepted):
            self.lbl_status_msg.setText("已取消模型下载")
            return

        if self._model_manager_dialog is not None and self._model_manager_dialog.isVisible():
            self._model_manager_dialog.refresh_models()
        self.lbl_status_msg.setText("✅ 所需模型已下载完成，正在自动启动翻译...")
        self._begin_session_start(plan_to_run)

    def _begin_session_start(self, plan_to_run: ScenarioExecutionPlan) -> None:
        """Freeze active VRAM plan and spawn the background session.start worker."""
        self._active_run_plan = plan_to_run
        self._pre_start_gpu_info = self._gpu_info
        self._pre_start_vram_used_mib = (
            self._gpu_info.used_mib
            if (self._gpu_info is not None and self._gpu_info.used_mib >= 0)
            else -1
        )
        self._is_starting = True
        self._set_busy(True)
        self._render_frozen_running_plan()
        scen = self._session.usage_scenario
        if scen == UsageScenario.LISTEN_ONLY:
            self.btn_start_stop.setText("⏳ 按需加载听译模型...")
        elif scen == UsageScenario.SPEAK_ONLY:
            self.btn_start_stop.setText("⏳ 按需加载说译模型...")
        else:
            self.btn_start_stop.setText("⏳ 正在加载双向模型...")
        self._run_worker("start", lambda: self._session.start(with_audio_io=True))

    def _on_mode_combo_changed(self, _index: int) -> None:
        if self._busy_action:
            return
        mode_val = str(self.combo_mode.currentData() or UsageScenario.BIDIRECTIONAL.value)
        target = normalize_usage_scenario(mode_val)
        if target == self._session.usage_scenario and (
            self._session._loaded_scenario is None or self._session._loaded_scenario == target
        ):
            self._refresh_execution_plan_ui(auto_select_highest_safe=True)
            self._apply_session_mode_ui()
            return

        loc_short = _lang_short_zh(self._session.local_lang)
        rem_short = _lang_short_zh(self._session.remote_lang)
        # Fast path when completely idle and no models loaded yet
        if not self._session.is_running and self._session._loaded_mode is None and self._session._loaded_scenario is None:
            self._session.config.set_scenario(target)
            plan = self._refresh_execution_plan_ui(auto_select_highest_safe=True)
            self._apply_session_mode_ui()
            tier_zh = (
                next((ev.tier_name_zh for ev in plan.tiers if ev.tier == plan.selected_tier), plan.selected_tier)
                if plan
                else ""
            )
            recipe_hint = f"（已自动锁定最高安全档位：{tier_zh}）" if tier_zh else ""
            if target == UsageScenario.LISTEN_ONLY:
                msg = f"已切换「仅译对方」：仅加载{rem_short}识别+翻译{recipe_hint}"
            elif target == UsageScenario.SPEAK_ONLY:
                msg = f"已切换「仅译我说的话」：仅加载{loc_short}识别+翻译+{rem_short}发音{recipe_hint}"
            else:
                msg = f"已切换「双向通话」{recipe_hint}"
            self.lbl_status_msg.setText(msg)
            if self._model_manager_dialog is not None and self._model_manager_dialog.isVisible():
                self._model_manager_dialog.set_language_pair(
                    self._session.local_lang,
                    self._session.remote_lang,
                    scenario=target,
                    quality_tier="auto",
                )
            return

        self._session.config.quality_tier = "auto"
        self._set_busy(True)
        self.lbl_status_msg.setText(f"正在切换使用场景：{self.combo_mode.currentText()}...")
        self._run_worker(f"switch_mode:{target.value}", lambda: self._session.switch_scenario(target))

    def _on_tier_combo_changed(self, _index: int) -> None:
        if self._busy_action:
            return
        tier_val = str(self.combo_tier.currentData() or "").strip().lower()
        if not tier_val:
            return
        # Guard against programmatically or manually selecting a locked tier
        if self._active_plan is not None:
            ev = self._active_plan.get_tier_evaluation(tier_val)
            if ev is not None and not ev.allowed:
                self.lbl_status_msg.setText(f"🛡️ {ev.block_reason}")
                self._refresh_execution_plan_ui(auto_select_highest_safe=False)
                return

        if (
            not self._session.is_running
            and self._session._loaded_mode is None
            and self._session._loaded_scenario is None
        ):
            self._session.config.quality_tier = tier_val
            plan = self._refresh_execution_plan_ui(auto_select_highest_safe=False)
            if plan is not None:
                self.lbl_status_msg.setText(f"✅ 已切换质量档位：{plan.recipe_display_zh}")
            return

        self._set_busy(True)
        self.lbl_status_msg.setText(f"正在切换模型档位：{self.combo_tier.currentText()}...")
        self._run_worker(f"switch_tier:{tier_val}", lambda: self._session.switch_quality_tier(tier_val))

    def _on_vad_preset_changed(self, _index: int) -> None:
        preset = str(self.combo_vad_preset.currentData() or "auto_adaptive").strip().lower()
        self._session.set_vad_preset(preset)
        self.lbl_status_msg.setText(f"⏱️ 已切换断句节奏：{self.combo_vad_preset.currentText()}")

    def _on_local_lang_changed(self, _index: int) -> None:
        if self._busy_action:
            return
        new_loc = str(self.combo_local_lang.currentData() or "zh").strip().lower()
        new_rem = str(self.combo_remote_lang.currentData() or "my").strip().lower()
        if new_loc == new_rem:
            prev_loc = self._session.local_lang
            new_rem = prev_loc if prev_loc != new_loc else next(
                (c for c in LANGUAGE_PROFILES if c != new_loc), "my"
            )
            rem_idx = self.combo_remote_lang.findData(new_rem)
            if rem_idx >= 0:
                self.combo_remote_lang.blockSignals(True)
                self.combo_remote_lang.setCurrentIndex(rem_idx)
                self.combo_remote_lang.blockSignals(False)
        self._apply_language_pair_change(new_loc, new_rem)

    def _on_remote_lang_changed(self, _index: int) -> None:
        if self._busy_action:
            return
        new_loc = str(self.combo_local_lang.currentData() or "zh").strip().lower()
        new_rem = str(self.combo_remote_lang.currentData() or "my").strip().lower()
        if new_rem == new_loc:
            prev_rem = self._session.remote_lang
            new_loc = prev_rem if prev_rem != new_rem else next(
                (c for c in LANGUAGE_PROFILES if c != new_rem), "zh"
            )
            loc_idx = self.combo_local_lang.findData(new_loc)
            if loc_idx >= 0:
                self.combo_local_lang.blockSignals(True)
                self.combo_local_lang.setCurrentIndex(loc_idx)
                self.combo_local_lang.blockSignals(False)
        self._apply_language_pair_change(new_loc, new_rem)

    def _on_swap_langs_clicked(self) -> None:
        if self._busy_action:
            return
        cur_loc = str(self.combo_local_lang.currentData() or self._session.local_lang).strip().lower()
        cur_rem = str(self.combo_remote_lang.currentData() or self._session.remote_lang).strip().lower()
        if cur_loc == cur_rem:
            return
        new_loc, new_rem = cur_rem, cur_loc
        self.combo_local_lang.blockSignals(True)
        self.combo_remote_lang.blockSignals(True)
        loc_idx = self.combo_local_lang.findData(new_loc)
        rem_idx = self.combo_remote_lang.findData(new_rem)
        if loc_idx >= 0:
            self.combo_local_lang.setCurrentIndex(loc_idx)
        if rem_idx >= 0:
            self.combo_remote_lang.setCurrentIndex(rem_idx)
        self.combo_local_lang.blockSignals(False)
        self.combo_remote_lang.blockSignals(False)
        self._apply_language_pair_change(new_loc, new_rem)

    def _apply_language_pair_change(self, new_loc: str, new_rem: str) -> None:
        if (
            new_loc == self._session.local_lang
            and new_rem == self._session.remote_lang
            and self._session._loaded_local_lang in (None, new_loc)
            and self._session._loaded_remote_lang in (None, new_rem)
        ):
            self._sync_language_labels()
            return

        loc_short = _lang_short_zh(new_loc)
        rem_short = _lang_short_zh(new_rem)

        # Fast path when completely idle and no models loaded yet
        if not self._session.is_running and self._session._loaded_mode is None and self._session._loaded_scenario is None:
            self._session.switch_languages(new_loc, new_rem)
            self._after_language_pair_switched(auto_select_tier=True)
            tier_zh = (
                next(
                    (ev.tier_name_zh for ev in self._active_plan.tiers if ev.tier == self._active_plan.selected_tier),
                    self._active_plan.selected_tier,
                )
                if self._active_plan
                else ""
            )
            tier_suffix = f"（已匹配：{tier_zh}）" if tier_zh else ""
            self.lbl_status_msg.setText(f"✅ 已切换语言对：{loc_short} ↔ {rem_short}{tier_suffix}")
            return

        self._session.config.quality_tier = "auto"
        self._set_busy(True)
        self.lbl_status_msg.setText(f"⏳ 正在切换语言对为 {loc_short} ↔ {rem_short} 并按显存匹配最优模型...")
        self._run_worker(
            f"switch_lang:{new_loc}->{new_rem}",
            lambda: self._session.switch_languages(new_loc, new_rem),
        )

    def _sync_language_labels(self) -> None:
        loc_code = self._session.local_lang
        rem_code = self._session.remote_lang
        loc_short = _lang_short_zh(loc_code)
        rem_short = _lang_short_zh(rem_code)
        loc_prof = get_language_profile(loc_code)
        rem_prof = get_language_profile(rem_code)

        self.setWindowTitle(f"通话翻译助手 ({loc_short} ↔ {rem_short}) — 纯本地离线实时翻译")
        self.btn_mute_tts.setToolTip(f"暂停把翻译后的{rem_short}发音播报给对方")
        self.btn_barge_in.setToolTip(f"对方插话或说错想立刻停掉正在读的{rem_short}时点这里")
        self.chk_local_monitor.setToolTip(f"勾选后可在独立副耳机/音箱听到发给对方的{rem_short}（平时建议关闭防回声）")
        self.combo_quick_mic.setToolTip(f"选择您对着说{loc_short}的物理麦克风（耳机麦或电脑麦）")
        self.combo_quick_loopback.setToolTip(f"选择您戴着听对方声音的耳机，软件会自动从这里抓对方说的{rem_short}来翻译")
        self.combo_quick_virtual_cable.setToolTip(f"软件会把翻译好的{rem_short}播到这里；请在微信/Teams/Zoom里把麦克风选成这个虚拟声卡")
        self.combo_mode.setToolTip(
            "使用场景切换（自动按显卡安全显存匹配最高安全档位）：\n"
            f"• 双向通话：同时翻译{loc_short} ↔ {rem_short}\n"
            f"• 仅译对方：仅听对方{rem_short}译为{loc_short}，不加载己方识别与发音模型\n"
            f"• 仅译我说的话：仅听麦克风{loc_short}译为{rem_short}并发音，不加载对方识别、不捕获扬声器"
        )

        if loc_prof.status == "production" and rem_prof.status == "production":
            self.lbl_lang_pair_badge.setText("✅ 已生产验证")
            self.lbl_lang_pair_badge.setStyleSheet("color: #34D399; font-size: 11px; font-weight: 700;")
        else:
            self.lbl_lang_pair_badge.setText("⚠️ 含待验证扩展语种")
            self.lbl_lang_pair_badge.setStyleSheet("color: #FBBF24; font-size: 11px; font-weight: 700;")

        if self._tray_icon is not None:
            self._tray_icon.setToolTip(
                f"通话翻译助手 ({loc_short}↔{rem_short}) · 纯本地离线 · Ctrl+Alt+L 切换悬浮穿透"
            )

        self._overlay.set_language_pair(loc_short, rem_short)
        self._update_quick_call_hint()

    def _after_language_pair_switched(self, *, auto_select_tier: bool = True) -> None:
        self._glossary = self._session.glossary
        self._sync_ui_from_config()
        self._sync_language_labels()
        self._refresh_execution_plan_ui(auto_select_highest_safe=auto_select_tier)
        loc_code = self._session.local_lang
        rem_code = self._session.remote_lang
        if self._glossary_dialog is not None and self._glossary_dialog.isVisible():
            self._glossary_dialog.set_language_pair(
                loc_code,
                rem_code,
                glossary=self._session.glossary,
                glossary_path=get_glossary_path_for_lang(rem_code),
            )
        if self._model_manager_dialog is not None and self._model_manager_dialog.isVisible():
            self._model_manager_dialog.set_language_pair(
                loc_code,
                rem_code,
                scenario=self._session.usage_scenario,
                quality_tier=self._session.config.quality_tier,
            )

    def _run_worker(self, label: str, fn) -> None:
        def _worker() -> None:
            try:
                fn()
                self._bridge.action_finished.emit(label)
            except Exception as exc:
                self._bridge.action_failed.emit(label, str(exc))

        threading.Thread(target=_worker, name=f"UIWorker-{label}", daemon=True).start()

    def _on_async_action_finished(self, label: str) -> None:
        if label == "start":
            self._is_starting = False
            if self._session.execution_plan is not None:
                self._active_run_plan = self._session.execution_plan
                self._active_plan = self._active_run_plan
            self._set_busy(False)
            self._apply_session_mode_ui()
            self._render_frozen_running_plan()
            return
        if label == "stop":
            self._is_starting = False
            self._active_run_plan = None
            self._pre_start_vram_used_mib = -1
            self._pre_start_gpu_info = None
            self._set_busy(False)
            self._apply_session_mode_ui()
            # Re-probe true idle VRAM immediately + 800ms after subprocesses release GPU memory
            self._poll_idle_vram_async(force_refresh=True, refresh_plan=True)
            QTimer.singleShot(
                800,
                lambda: self._poll_idle_vram_async(force_refresh=True, refresh_plan=True),
            )
            return

        self._set_busy(False)
        if label.startswith("switch_lang:"):
            self._after_language_pair_switched(auto_select_tier=True)
            loc_short = _lang_short_zh(self._session.local_lang)
            rem_short = _lang_short_zh(self._session.remote_lang)
            self.lbl_status_msg.setText(f"✅ 已切换语言对：{loc_short} ↔ {rem_short}")
        elif label.startswith("switch_mode:"):
            self._refresh_execution_plan_ui(auto_select_highest_safe=True)
        elif label.startswith("switch_tier:"):
            self._refresh_execution_plan_ui(auto_select_highest_safe=False)
        self._apply_session_mode_ui()
        if label.startswith("switch_tier") or label.startswith("switch_mode") or label.startswith("switch_lang"):
            self._poll_idle_vram_async(force_refresh=True, refresh_plan=False)

    def _on_async_action_failed(self, label: str, err: str) -> None:
        if label in ("start", "stop"):
            self._is_starting = False
            if not self._session.is_running:
                self._active_run_plan = None
                self._pre_start_vram_used_mib = -1
                self._pre_start_gpu_info = None
        self._set_busy(False)
        if label.startswith("switch_tier:"):
            self._refresh_execution_plan_ui(auto_select_highest_safe=False)
        elif label.startswith("switch_mode:"):
            mode_idx = self.combo_mode.findData(self._session.usage_scenario.value)
            if mode_idx >= 0:
                self.combo_mode.blockSignals(True)
                self.combo_mode.setCurrentIndex(mode_idx)
                self.combo_mode.blockSignals(False)
        elif label.startswith("switch_lang:"):
            self._sync_ui_from_config()
            self._sync_language_labels()
        self._apply_session_mode_ui()
        if (
            not self._session.is_running
            and (label == "start" or label.startswith(("switch_mode:", "switch_tier:", "switch_lang:")))
        ):
            self._poll_idle_vram_async(force_refresh=True, refresh_plan=True)
            QTimer.singleShot(
                800,
                lambda: (
                    self._poll_idle_vram_async(force_refresh=True, refresh_plan=True)
                    if (not self._closing and not self._is_session_active)
                    else None
                ),
            )
        if is_cancelled_error(err):
            self.lbl_status_msg.setText("已取消当前操作")
            return
        self.lbl_status_msg.setText(build_friendly_status_line(err, action_zh=label))
        if not self._closing:
            show_friendly_error_dialog(self, "操作未完成", err, action_zh=label)

    def _on_mute_mic_toggled(self, checked: bool) -> None:
        self._session.set_mic_muted(checked)
        self.btn_mute_mic.setText("🔇 已静音麦" if checked else "🎤 静音麦")
        self._overlay.set_self_paused(checked)

    def _on_overlay_pause_self_toggled(self, paused: bool) -> None:
        if self.btn_mute_mic.isChecked() != paused:
            self.btn_mute_mic.setChecked(paused)
        else:
            self._session.set_mic_muted(paused)

    def _on_mute_loopback_toggled(self, checked: bool) -> None:
        self._session.set_loopback_muted(checked)
        self.btn_mute_loopback.setText("🔇 已暂停对方" if checked else "🎧 暂停译对方")
        self._overlay.set_caller_paused(checked)
        self.lbl_status_msg.setText("⏸ 已暂停翻译对方声音（仍可正常听原声）" if checked else "▶ 已恢复翻译对方声音")

    def _on_overlay_pause_caller_toggled(self, paused: bool) -> None:
        if self.btn_mute_loopback.isChecked() != paused:
            self.btn_mute_loopback.setChecked(paused)
        else:
            self._session.set_loopback_muted(paused)

    def _on_overlay_show_source_changed(self, show_source: bool) -> None:
        self._session.config.overlay_show_source = bool(show_source)

    def _on_overlay_font_size_changed(self, font_size: int) -> None:
        self._session.config.overlay_font_size = int(font_size)

    def _on_overlay_click_through_changed(self, locked: bool) -> None:
        self.btn_overlay_unlock.setVisible(bool(locked))
        if locked:
            self.lbl_status_msg.setText("🔒 悬浮字幕已开启鼠标穿透，点击主窗口「🔓 解除穿透」即可恢复拖动")
        else:
            self.lbl_status_msg.setText("🔓 已解除悬浮字幕鼠标穿透")

    def _on_unlock_overlay_clicked(self) -> None:
        self._overlay.set_click_through(False)

    def _on_mute_tts_toggled(self, checked: bool) -> None:
        self._session.set_tts_muted(checked)
        self.btn_mute_tts.setText("🔇 已暂停发音" if checked else "🔊 暂停发音")

    def _on_barge_in_clicked(self) -> None:
        epoch = self._session.barge_in()
        rem_short = _lang_short_zh(self._session.remote_lang)
        self.lbl_status_msg.setText(f"✋ 已立刻打断当前{rem_short}播报（批次 {epoch}）")

    def _on_local_monitor_toggled(self, checked: bool) -> None:
        ok, msg = self._session.set_local_monitor(checked, gain=self.slider_monitor_gain.value() / 100.0)
        if not ok:
            self.chk_local_monitor.blockSignals(True)
            self.chk_local_monitor.setChecked(False)
            self.chk_local_monitor.blockSignals(False)
            self.lbl_monitor_warn.setText(msg)
        else:
            self.lbl_monitor_warn.setText("")

    def _on_monitor_gain_changed(self, value: int) -> None:
        self._session.set_monitor_gain(value / 100.0)

    def _on_context_refine_toggled(self, checked: bool) -> None:
        self._session.set_context_refine_enabled(bool(checked))
        self.lbl_status_msg.setText(
            "✨ 已开启上下文二次精修（空闲时自动合并精修连续长句）"
            if checked
            else "已关闭上下文二次精修（仅显示实时首遍译文）"
        )

    def _on_overlay_toggled(self, checked: bool) -> None:
        self._session.config.overlay_enabled = bool(checked)
        if checked:
            self._overlay.show()
            self._overlay.raise_()
        else:
            if self._overlay.is_click_through:
                self._overlay.set_click_through(False)
            self._overlay.hide()

    def _on_overlay_opacity_changed(self, alpha: float) -> None:
        self._session.config.overlay_opacity = alpha

    def _on_overlay_hidden_by_user(self) -> None:
        self._session.config.overlay_enabled = False
        self.chk_floating_overlay.blockSignals(True)
        self.chk_floating_overlay.setChecked(False)
        self.chk_floating_overlay.blockSignals(False)

    def _on_confirm_toggle(self, checked: bool) -> None:
        self._session.set_confirm_before_speak(checked)

    def _on_record_subtitles_toggled(self, checked: bool) -> None:
        log_path = self._session.set_record_subtitles(checked)
        self._update_privacy_badge(log_path)

    def _update_privacy_badge(self, log_path: Path | None) -> None:
        if self._session.config.record_subtitles and log_path is not None:
            self.lbl_privacy_status.setText(f"🟠 正在记录字幕 → {log_path.name}")
            self.lbl_privacy_status.setStyleSheet(
                "background: #422006; border: 1px solid #F59E0B; border-radius: 7px; "
                "padding: 4px 9px; color: #FEF3C7; font-weight: 700; font-size: 11px;"
            )
        else:
            self.lbl_privacy_status.setText("🔒 仅当前显示（不自动保存记录）")
            self.lbl_privacy_status.setStyleSheet(
                "background: #064E3B; border: 1px solid #10B981; border-radius: 7px; "
                "padding: 4px 9px; color: #D1FAE5; font-weight: 700; font-size: 11px;"
            )

    # ------------------------------------------------------------------
    # Queued Signal Slots (GUI Thread Only)
    # ------------------------------------------------------------------

    def _apply_state_badge_style(self, state: PipelineState) -> None:
        styles = {
            PipelineState.IDLE: ("待机中", "#1E293B", "#475569", "#E2E8F0"),
            PipelineState.LOADING: ("加载中", "#1E3A8A", "#3B82F6", "#DBEAFE"),
            PipelineState.RUNNING: ("翻译中", "#065F46", "#10B981", "#D1FAE5"),
            PipelineState.RECOVERING: ("恢复中", "#78350F", "#F59E0B", "#FEF3C7"),
            PipelineState.ERROR: ("异常", "#7F1D1D", "#EF4444", "#FEE2E2"),
        }
        text, bg, border, fg = styles.get(state, ("待机中", "#1E293B", "#475569", "#E2E8F0"))
        self.badge_state.setText(text)
        self.badge_state.setStyleSheet(
            f"background: {bg}; border: 1px solid {border}; border-radius: 8px; "
            f"padding: 5px 10px; color: {fg}; font-weight: 700;"
        )

    def _on_state_changed(self, state: PipelineState, message: str) -> None:
        self._apply_state_badge_style(state)
        if message and not message.startswith(("Languages set to ", "Scenario set to ", "Mode set to ")):
            self.lbl_status_msg.setText(message)
        elif not message:
            self.lbl_status_msg.setText(self.badge_state.text())
        running = state == PipelineState.RUNNING
        if not self._busy_action:
            self.btn_start_stop.setText(self._start_stop_label(running))
            self.btn_start_stop.setProperty("running", "true" if running else "false")
            self.btn_start_stop.style().unpolish(self.btn_start_stop)
            self.btn_start_stop.style().polish(self.btn_start_stop)
            self._overlay.set_running_state(running, busy=False)
        self._sync_plan_controls_enabled()
        if self._is_session_active:
            self._render_frozen_running_plan()

    def _on_subtitle_received(self, rec: SubtitleRecord) -> None:
        self._add_subtitle_card(rec)
        self._overlay.update_subtitle(rec)

    def _on_utterance_received(self, ev: UtteranceEvent) -> None:
        if ev.is_echo_dropped:
            self._add_notice_card(f"🛡️ 防回声已自动过滤本机回音：\"{ev.src_text}\"")
            return

        if ev.direction == Direction.DIR_A_ZH_TO_MY:
            self.lbl_dir_a_latency.setText(f"我说→对方: {ev.e2e_ms:.0f} ms")
        elif not ev.is_refined:
            self.lbl_dir_b_latency.setText(f"对方→我看: {ev.e2e_ms:.0f} ms")

        meta_lbl = self._utterance_card_meta.get(ev.utterance_id)
        if meta_lbl is not None:
            if ev.is_refined:
                ev_replaces = tuple(str(x) for x in (getattr(ev, "replaces_ids", ()) or ()) if x)
                ev_insert_after = str(getattr(ev, "insert_after_id", "") or "")
                parts = [_format_refined_meta_prefix(ev_replaces, ev_insert_after)]
                if ev.mt_ms > 0:
                    parts.append(f"精修耗时 {ev.mt_ms:.0f}ms")
                if ev.glossary_hits:
                    parts.append(f"命中术语：{', '.join(ev.glossary_hits)}")
                meta_lbl.setText("  |  ".join(parts))
            else:
                parts = [
                    f"断句 {ev.vad_ms:.0f}ms",
                    f"识别 {ev.asr_ms:.0f}ms",
                    f"翻译 {ev.mt_ms:.0f}ms",
                ]
                if ev.tts_ms > 0:
                    parts.append(f"发音 {ev.tts_ms:.0f}ms")
                parts.append(f"总耗时 {ev.e2e_ms:.0f}ms")
                if ev.glossary_hits:
                    parts.append(f"命中术语：{', '.join(ev.glossary_hits)}")
                meta_lbl.setText("  |  ".join(parts))

    def _add_subtitle_card(self, rec: SubtitleRecord) -> None:
        is_caller = rec.direction == Direction.DIR_B_MY_TO_ZH
        is_refined = bool(getattr(rec, "is_refined", False))
        replaces_ids = tuple(str(x) for x in (getattr(rec, "replaces_ids", ()) or ()) if x)
        insert_after_id = str(getattr(rec, "insert_after_id", "") or "")

        sb = self.feed_scroll.verticalScrollBar()
        was_at_bottom = True if sb is None else (sb.value() >= sb.maximum() - 24)
        saved_scroll = 0 if sb is None else sb.value()

        insert_idx: int | None = None
        if replaces_ids:
            replace_set = set(replaces_ids)
            matching_indices: list[tuple[int, QWidget]] = []
            for idx_i in range(self._feed_layout.count()):
                item = self._feed_layout.itemAt(idx_i)
                w = item.widget() if item is not None else None
                if w is not None and str(w.property("utterance_id") or "") in replace_set:
                    matching_indices.append((idx_i, w))
            if matching_indices:
                insert_idx = matching_indices[0][0]
                for _idx_i, old_w in reversed(matching_indices):
                    old_uid = str(old_w.property("utterance_id") or "")
                    self._utterance_cards.pop(old_uid, None)
                    self._utterance_card_meta.pop(old_uid, None)
                    self._feed_layout.removeWidget(old_w)
                    old_w.setParent(None)
                    old_w.deleteLater()
        elif insert_after_id:
            for idx_i in range(self._feed_layout.count()):
                item = self._feed_layout.itemAt(idx_i)
                w = item.widget() if item is not None else None
                if w is not None and str(w.property("utterance_id") or "") == insert_after_id:
                    insert_idx = idx_i + 1
                    break

        card = QFrame(self._feed_inner)
        card.setObjectName("card_caller" if is_caller else "card_you")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(4)

        top = QHBoxLayout()
        src_code = rec.src_lang or (self._session.remote_lang if is_caller else self._session.local_lang)
        tgt_code = rec.tgt_lang or (self._session.local_lang if is_caller else self._session.remote_lang)
        src_name = _lang_short_zh(src_code)
        tgt_name = _lang_short_zh(tgt_code)
        tag_text = f"👤 对方 [{src_name} → {tgt_name}]" if is_caller else f"🎙️ 我 [{src_name} → {tgt_name}]"
        lbl_speaker = QLabel(tag_text, card)
        lbl_speaker.setStyleSheet(
            f"color: {'#60A5FA' if is_caller else '#34D399'}; font-weight: 700; font-size: 11px;"
        )
        top.addWidget(lbl_speaker)

        if is_refined:
            lbl_refined = QLabel("✨ 已精修", card)
            lbl_refined.setObjectName("pill_refined")
            lbl_refined.setToolTip("已结合上下文对该段连续长句完成智能精修与重分")
            lbl_refined.setStyleSheet(
                "background: #312E81; border: 1px solid #818CF8; border-radius: 8px; "
                "padding: 1px 7px; color: #E0E7FF; font-size: 10px; font-weight: 700;"
            )
            top.addWidget(lbl_refined)

        top.addStretch(1)

        ts_str = datetime.fromtimestamp(rec.timestamp).strftime("%H:%M:%S")
        lbl_time = QLabel(ts_str, card)
        lbl_time.setStyleSheet("color: #64748B; font-size: 11px;")
        top.addWidget(lbl_time)
        lay.addLayout(top)

        lbl_src = QLabel(rec.source_text, card)
        lbl_src.setTextFormat(Qt.TextFormat.PlainText)
        lbl_src.setWordWrap(True)
        lbl_src.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl_src.setFont(make_bilingual_font(11))
        lbl_src.setStyleSheet("color: #CBD5E1;")
        lay.addWidget(lbl_src)

        lbl_tgt = QLabel(rec.translated_text, card)
        lbl_tgt.setTextFormat(Qt.TextFormat.PlainText)
        lbl_tgt.setWordWrap(True)
        lbl_tgt.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl_tgt.setFont(make_bilingual_font(12, bold=True))
        lbl_tgt.setStyleSheet("color: #FFFFFF;")
        lay.addWidget(lbl_tgt)

        if not is_caller:
            back = rec.back_translation.strip() if rec.back_translation else "—"
            lbl_back = QLabel(f"回译核对：{back}", card)
            lbl_back.setTextFormat(Qt.TextFormat.PlainText)
            lbl_back.setObjectName("pill_back_translation")
            lbl_back.setWordWrap(True)
            lbl_back.setFont(make_bilingual_font(10))
            lbl_back.setStyleSheet(
                "background: rgba(245, 158, 11, 28); border: 1px solid rgba(245, 158, 11, 90); "
                "border-radius: 6px; padding: 3px 8px; color: #FDE68A;"
            )
            lay.addWidget(lbl_back)

        default_meta = (
            _format_refined_meta_prefix(replaces_ids, insert_after_id)
            if is_refined
            else (f"总耗时 {rec.e2e_ms:.0f}ms" if rec.e2e_ms > 0 else "")
        )
        lbl_meta = QLabel(default_meta, card)
        lbl_meta.setTextFormat(Qt.TextFormat.PlainText)
        lbl_meta.setStyleSheet("color: #94A3B8; font-size: 10px;")
        lay.addWidget(lbl_meta)
        card.setProperty("utterance_id", rec.utterance_id)
        if rec.utterance_id:
            self._utterance_cards[rec.utterance_id] = card
            self._utterance_card_meta[rec.utterance_id] = lbl_meta

        final_idx = (
            min(insert_idx, max(0, self._feed_layout.count() - 1))
            if insert_idx is not None
            else max(0, self._feed_layout.count() - 1)
        )
        self._feed_layout.insertWidget(final_idx, card)
        self._trim_feed_overflow()
        if was_at_bottom:
            self._scroll_timer.start()
        elif sb is not None:
            QTimer.singleShot(0, lambda v=saved_scroll: sb.setValue(min(v, sb.maximum())))

    def _add_notice_card(self, text: str) -> None:
        card = QFrame(self._feed_inner)
        card.setObjectName("card_notice")
        lay = QHBoxLayout(card)
        lay.setContentsMargins(10, 5, 10, 5)
        ts = time.strftime("%H:%M:%S")
        lbl = QLabel(f"[{ts}] {text}", card)
        lbl.setTextFormat(Qt.TextFormat.PlainText)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: #94A3B8; font-size: 11px; font-style: italic;")
        lay.addWidget(lbl)
        idx = max(0, self._feed_layout.count() - 1)
        self._feed_layout.insertWidget(idx, card)
        self._trim_feed_overflow()
        self._scroll_timer.start()

    def _trim_feed_overflow(self) -> None:
        while self._feed_layout.count() > self._MAX_FEED_CARDS + 1:
            item = self._feed_layout.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                uid = w.property("utterance_id")
                if uid:
                    self._utterance_cards.pop(str(uid), None)
                    self._utterance_card_meta.pop(str(uid), None)
                w.setParent(None)
                w.deleteLater()

    def _scroll_feed_to_bottom(self) -> None:
        sb = self.feed_scroll.verticalScrollBar()
        if sb is not None:
            sb.setValue(sb.maximum())

    def _on_pending_added(self, pending: PendingConfirmation) -> None:
        if pending.utterance_id in self._pending_cards:
            return
        card = _PendingConfirmCard(
            pending,
            local_name=_lang_short_zh(self._session.local_lang),
            remote_name=_lang_short_zh(self._session.remote_lang),
            parent=self._confirm_inner,
        )
        card.approve_requested.connect(self._handle_approve_confirmation)
        card.edit_respeak_requested.connect(self._handle_edit_respeak_confirmation)
        card.cancel_requested.connect(self._handle_cancel_confirmation)
        self._pending_cards[pending.utterance_id] = card
        idx = max(0, self._confirm_layout.count() - 1)
        self._confirm_layout.insertWidget(idx, card)

    def _handle_approve_confirmation(self, utterance_id: str, edited_my: str, edited_zh: str) -> None:
        def _worker() -> None:
            try:
                self._session.approve_confirmation(
                    utterance_id,
                    edited_my_text=edited_my if edited_my else None,
                    edited_zh_text=edited_zh if edited_zh else None,
                )
            except Exception as exc:
                self._bridge.confirm_failed.emit(utterance_id, str(exc))
                self._bridge.error_received.emit(f"确认播报失败：{exc}", exc)

        threading.Thread(target=_worker, name="ConfirmApproveWorker", daemon=True).start()

    def _handle_edit_respeak_confirmation(self, utterance_id: str, edited_my: str, edited_zh: str) -> None:
        def _worker() -> None:
            try:
                self._session.approve_confirmation(
                    utterance_id,
                    edited_my_text=edited_my if edited_my else None,
                    edited_zh_text=edited_zh if edited_zh else None,
                )
            except Exception as exc:
                self._bridge.confirm_failed.emit(utterance_id, str(exc))
                self._bridge.error_received.emit(f"修改并重播失败：{exc}", exc)

        threading.Thread(target=_worker, name="ConfirmRespeakWorker", daemon=True).start()

    def _handle_cancel_confirmation(self, utterance_id: str) -> None:
        if not self._session.cancel_confirmation(utterance_id):
            self._on_confirmation_resolved(utterance_id, "已取消")

    def _on_confirm_failed(self, utterance_id: str, err: str) -> None:
        card = self._pending_cards.get(utterance_id)
        if card is not None:
            card.set_busy(False)
        self.lbl_status_msg.setText(f"播报确认失败 ({utterance_id})：{err}")
        if not self._closing:
            QMessageBox.warning(self, "播报失败", f"句子「{utterance_id}」播报失败：\n{err}")

    def _on_confirmation_resolved(self, utterance_id: str, resolution: str) -> None:
        card = self._pending_cards.pop(utterance_id, None)
        if card is not None:
            card.setParent(None)
            card.deleteLater()
        res_zh = {"approved": "已播报", "cancelled": "已取消", "dismissed": "已关闭"}.get(resolution, resolution)
        self.lbl_status_msg.setText(f"确认项 {utterance_id}：{res_zh}")

    def _on_telemetry_received(self, snap: TelemetrySnapshot) -> None:
        self._update_vram_bar(
            snap.gpu_total_mib,
            snap.gpu_used_mib,
            snap.gpu_process_mib,
            snap.gpu_budget_mib,
            running_context=self._is_session_active,
        )
        if snap.gpu_total_mib > 0 and snap.gpu_used_mib >= 0:
            gpu_name = snap.gpu_name or (self._gpu_info.gpu_name if self._gpu_info is not None else "")
            if self._is_session_active:
                self._update_running_gpu_readout(
                    gpu_name=gpu_name,
                    total_mib=snap.gpu_total_mib,
                    used_mib=snap.gpu_used_mib,
                    free_mib=snap.gpu_free_mib,
                    proc_mib=snap.gpu_process_mib,
                )
            elif snap.gpu_name and snap.gpu_free_mib >= 0:
                free_gib = snap.gpu_free_mib / 1024.0
                total_gib = snap.gpu_total_mib / 1024.0
                budget_gib = max(0, snap.gpu_safe_budget_mib) / 1024.0
                self.lbl_gpu_info.setText(
                    f"🎮 {snap.gpu_name} · 可用 {free_gib:.1f} / {total_gib:.1f} GB（安全预算 {budget_gib:.1f} GB）"
                )
        if snap.dir_a_e2e_ms > 0:
            self.lbl_dir_a_latency.setText(f"我说→对方: {snap.dir_a_e2e_ms:.0f} ms")
        if snap.dir_b_e2e_ms > 0:
            self.lbl_dir_b_latency.setText(f"对方→我看: {snap.dir_b_e2e_ms:.0f} ms")
        self.lbl_echo_status.setText(f"防回声已拦截: {snap.echo_dropped_count} 条")

    def _poll_idle_vram_async(self, *, force_refresh: bool = False, refresh_plan: bool = False) -> None:
        if self._closing or self._is_session_active:
            return

        def _worker() -> None:
            gpu_info = probe_gpu_vram(force_refresh=force_refresh)
            total_mib, used_mib, proc_mib = query_gpu_vram_mib()
            if total_mib <= 0 and gpu_info.total_mib > 0:
                total_mib = gpu_info.total_mib
                used_mib = gpu_info.used_mib
            self._bridge.idle_vram_updated.emit(total_mib, used_mib, proc_mib, gpu_info, bool(refresh_plan))

        threading.Thread(target=_worker, name="IdleVramProbe", daemon=True).start()

    def _on_idle_vram_updated(
        self,
        total_mib: int,
        used_mib: int,
        proc_mib: int,
        gpu_info: object,
        force_refresh_plan: bool = False,
    ) -> None:
        # Guard against an in-flight idle probe completing right after user clicked Start!
        if self._is_session_active:
            ref_budget = (
                self._pre_start_gpu_info.safe_budget_mib
                if (self._pre_start_gpu_info is not None and self._pre_start_gpu_info.safe_budget_mib > 0)
                else (
                    self._active_run_plan.safe_budget_mib
                    if (self._active_run_plan is not None and self._active_run_plan.safe_budget_mib > 0)
                    else 4915
                )
            )
            self._update_vram_bar(total_mib, used_mib, proc_mib, ref_budget, running_context=True)
            if isinstance(gpu_info, GpuVramInfo) and gpu_info.total_mib > 0:
                self._update_running_gpu_readout(
                    gpu_name=gpu_info.gpu_name,
                    total_mib=gpu_info.total_mib,
                    used_mib=gpu_info.used_mib,
                    free_mib=gpu_info.free_mib,
                    proc_mib=proc_mib,
                )
            return

        first_probe = self._gpu_info is None
        if isinstance(gpu_info, GpuVramInfo):
            self._gpu_info = gpu_info
            self.lbl_gpu_info.setText(f"🎮 {gpu_info.summary_zh}")
            self.lbl_gpu_info.setToolTip(
                f"显卡：{gpu_info.gpu_name}\n"
                f"总显存：{gpu_info.total_mib} MiB ({gpu_info.total_gib:.2f} GB)\n"
                f"实时空闲：{gpu_info.free_mib} MiB ({gpu_info.free_gib:.2f} GB)\n"
                f"预留系统缓冲：{gpu_info.reserved_headroom_mib} MiB\n"
                f"安全可用预算：{gpu_info.safe_budget_mib} MiB ({gpu_info.safe_budget_gib:.2f} GB)"
            )
            budget = gpu_info.safe_budget_mib if gpu_info.safe_budget_mib > 0 else 4915
        else:
            budget = 4915
        self._update_vram_bar(total_mib, used_mib, proc_mib, budget, running_context=False)
        if first_probe or force_refresh_plan or self._active_plan is None:
            self._refresh_execution_plan_ui(auto_select_highest_safe=(self._session.config.quality_tier == "auto"))

    def _update_vram_bar(
        self,
        total_mib: int,
        used_mib: int,
        proc_mib: int,
        budget_mib: int,
        *,
        running_context: bool = False,
    ) -> None:
        if total_mib <= 0 or used_mib < 0:
            self.bar_vram.setRange(0, 100)
            self.bar_vram.setValue(0)
            self.bar_vram.setFormat("显存: CPU 模式 (0 GB 显存)")
            return

        self.bar_vram.setRange(0, max(total_mib, budget_mib))
        self.bar_vram.setValue(min(used_mib, max(total_mib, budget_mib)))
        if running_context:
            app_mib = self._estimate_running_app_vram_mib(used_mib, proc_mib)
            eff_budget = (
                self._pre_start_gpu_info.safe_budget_mib
                if (self._pre_start_gpu_info is not None and self._pre_start_gpu_info.safe_budget_mib > 0)
                else (
                    self._active_run_plan.safe_budget_mib
                    if (self._active_run_plan is not None and self._active_run_plan.safe_budget_mib > 0)
                    else budget_mib
                )
            )
            app_str = f" (+{app_mib / 1024.0:.1f}G)" if app_mib > 0 else ""
            over = app_mib > eff_budget if (eff_budget > 0 and app_mib > 0) else False
            fmt = f"全机 {used_mib} / {total_mib} MiB{app_str}"
        else:
            proc_str = f" | 本软件 {proc_mib} MiB" if proc_mib > 0 else ""
            over = proc_mib > budget_mib if budget_mib > 0 else False
            fmt = f"全机 {used_mib} / {total_mib} MiB{proc_str}"
        self.bar_vram.setProperty("over_budget", "true" if over else "false")
        self.bar_vram.style().unpolish(self.bar_vram)
        self.bar_vram.style().polish(self.bar_vram)
        self.bar_vram.setFormat(fmt)

    def _on_diagnostic_received(self, tag: str, message: str) -> None:
        if tag == "tts_fallback":
            self.lbl_status_msg.setText(f"ℹ️ {message}")
            self._add_notice_card(f"ℹ️ {message}")
        else:
            self.lbl_status_msg.setText(f"[{tag}] {message}")
        if self._diag_dialog is not None and self._diag_dialog.isVisible():
            self._diag_dialog.append_diagnostic(tag, message)
        if tag in ("warning", "audio_fault", "recovered", "devices_changed"):
            self._populate_quick_audio_bar()
            self._refresh_monitor_conflict_ui()

    def _on_error_received(self, message: str, exc: object) -> None:
        source: BaseException | str = exc if isinstance(exc, BaseException) else message
        self.lbl_status_msg.setText(build_friendly_status_line(source))

    # ------------------------------------------------------------------
    # Subtitle Export / Clear & Child Dialogs
    # ------------------------------------------------------------------

    def _export_subtitles(self) -> None:
        path_str, selected_filter = QFileDialog.getSaveFileName(
            self,
            "导出本次对话字幕",
            str(Path.home() / "通话字幕记录.txt"),
            "纯文本记录 (*.txt);;SRT 字幕文件 (*.srt);;JSON 数据 (*.json)",
        )
        if not path_str:
            return
        p = Path(path_str)
        ext = p.suffix.lower().lstrip(".")
        if ext not in ("txt", "srt", "json"):
            if "srt" in selected_filter.lower():
                ext = "srt"
            elif "json" in selected_filter.lower():
                ext = "json"
            else:
                ext = "txt"
            p = p.with_suffix(f".{ext}")
        out = self._session.export_subtitles(p, fmt=ext)
        self.lbl_status_msg.setText(f"✅ 字幕已导出到：{out.name}")

    def _clear_session_feed(self) -> None:
        self._session.clear_subtitles()
        self._overlay.clear_subtitles()
        self._utterance_cards.clear()
        self._utterance_card_meta.clear()
        while self._feed_layout.count() > 1:
            item = self._feed_layout.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self.lbl_status_msg.setText("已清空当前屏幕记录")

    def _sync_inventory_after_setup(self, inv) -> None:
        if inv is not None:
            self._session._inventory = inv
            self._session._bind_devices_from_inventory(inv)
        self._populate_quick_audio_bar()
        self._refresh_monitor_conflict_ui()

    def _open_setup_wizard(self) -> None:
        from .setup_wizard import SetupWizardDialog

        dlg = SetupWizardDialog(
            inventory=self._session.inventory,
            config=self._session.config,
            local_lang=self._session.local_lang,
            remote_lang=self._session.remote_lang,
            scenario=self._session.usage_scenario,
            can_reinit_audio=not self._session.is_running,
            parent=self,
        )
        dlg.devices_refreshed.connect(self._sync_inventory_after_setup)
        dlg.exec()
        self._sync_inventory_after_setup(dlg._inventory)
        self._refresh_compliance_badge()

    def _open_diagnostics(self) -> None:
        from .diagnostics_dialog import AudioDiagnosticsDialog

        dlg = AudioDiagnosticsDialog(self._session, auto_start_probes=True, parent=self)
        self._diag_dialog = dlg
        dlg.devices_applied.connect(self._on_diag_devices_applied)
        try:
            dlg.exec()
        finally:
            self._diag_dialog = None
            self._populate_quick_audio_bar()
            self._refresh_monitor_conflict_ui()

    def _on_diag_devices_applied(self) -> None:
        self._populate_quick_audio_bar()
        self._refresh_monitor_conflict_ui()

    def _open_glossary(self) -> None:
        from .glossary_dialog import GlossaryEditorDialog

        loc_code = self._session.local_lang
        rem_code = self._session.remote_lang
        lang_path = get_glossary_path_for_lang(rem_code)
        g_path = (
            Path(self._session.config.glossary_path)
            if self._session.config.glossary_path and {loc_code, rem_code} == {"zh", "my"}
            else lang_path
        )
        dlg = GlossaryEditorDialog(
            self._session.glossary,
            glossary_path=g_path,
            local_lang=loc_code,
            remote_lang=rem_code,
            parent=self,
        )
        self._glossary_dialog = dlg
        dlg.glossary_applied.connect(
            lambda: self.lbl_status_msg.setText(
                f"✅ 专有名词表已更新（共 {len(self._session.glossary.list_entries())} 条规则）"
            )
        )
        try:
            dlg.exec()
        finally:
            self._glossary_dialog = None

    def _open_model_manager(self) -> None:
        from .model_manager_dialog import ModelManagerDialog

        dlg = ModelManagerDialog(
            config=self._session.config,
            local_lang=self._session.local_lang,
            remote_lang=self._session.remote_lang,
            scenario=self._session.usage_scenario,
            quality_tier=self._session.config.quality_tier,
            available_vram_mib=self._gpu_info.free_mib if self._gpu_info is not None else None,
            parent=self,
        )
        self._model_manager_dialog = dlg
        dlg.config_updated.connect(self._on_model_manager_config_updated)
        dlg.models_updated.connect(
            lambda: self.lbl_status_msg.setText("✅ 模型管理中心状态已更新")
        )
        try:
            dlg.exec()
        finally:
            self._model_manager_dialog = None

    def _on_model_manager_config_updated(self, cfg_obj: object) -> None:
        if isinstance(cfg_obj, AppConfig):
            self._session.config.update_repo = cfg_obj.update_repo
            self._session.config.hf_model_repo = cfg_obj.hf_model_repo

    def _on_check_update_clicked(self) -> None:
        if self._updating_app:
            return
        from ..core import updater as updater_mod

        self._updating_app = True
        self.btn_check_update.setEnabled(False)
        src_hint = self._session.config.update_manifest_url or self._session.config.update_repo
        self.lbl_status_msg.setText(f"⏳ 正在从 {src_hint} 检查更新...")

        def _worker() -> None:
            try:
                res = updater_mod.check_for_updates(self._session.config)
                self._bridge.update_check_done.emit(True, res, str(getattr(res, "reason", "") or ""))
            except Exception as exc:
                self._bridge.update_check_done.emit(False, None, str(exc))

        threading.Thread(target=_worker, name="MainWindowUpdateCheck", daemon=True).start()

    def _on_update_check_done(self, ok: bool, res: object, msg: str) -> None:
        if not ok or res is None:
            self._updating_app = False
            self.btn_check_update.setEnabled(True)
            self.lbl_status_msg.setText(f"❌ 检查更新失败：{msg}")
            if not self._closing:
                QMessageBox.warning(self, "检查更新失败", f"无法获取更新信息：\n{msg}")
            return

        update_avail = bool(getattr(res, "update_available", False))
        cur_ver = str(getattr(res, "current_version", "") or "")
        latest_ver = str(getattr(res, "latest_version", "") or "")
        compatible = bool(getattr(res, "compatible", True))
        requires_full = bool(getattr(res, "requires_full_download", False))
        manifest = getattr(res, "manifest", None)

        if not update_avail or manifest is None:
            self._updating_app = False
            self.btn_check_update.setEnabled(True)
            note = msg or f"当前已是最新版本 v{cur_ver}"
            self.lbl_status_msg.setText(f"✅ {note}")
            if not self._closing:
                QMessageBox.information(self, "检查更新", note)
            return

        if not compatible or requires_full:
            self._updating_app = False
            self.btn_check_update.setEnabled(True)
            self.lbl_status_msg.setText(f"⚠️ 发现 v{latest_ver}（需完整包升级）")
            if not self._closing:
                QMessageBox.warning(self, "需要完整便携包升级", msg or f"请下载 v{latest_ver} 完整便携包。")
            return

        notes = str(getattr(manifest, "release_notes", "") or "性能优化与功能升级").strip()
        answer = QMessageBox.question(
            self,
            "发现新版本",
            f"发现新版本 v{latest_ver}（当前版本 v{cur_ver}）。\n\n"
            f"更新内容：\n{notes}\n\n"
            "是否立即下载补丁包、执行 SHA-256 校验并准备热更新？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._updating_app = False
            self.btn_check_update.setEnabled(True)
            self.lbl_status_msg.setText(f"ℹ️ 已跳过安装 v{latest_ver} 更新")
            return

        self._start_download_and_stage_update(manifest)

    def _start_download_and_stage_update(self, manifest: object) -> None:
        from ..core import updater as updater_mod

        ver = str(getattr(manifest, "version", "") or "")
        self.lbl_status_msg.setText(f"⬇️ 正在下载并校验更新包 v{ver}...")

        def _worker() -> None:
            try:
                pkg_path = updater_mod.download_update_package(manifest)
                updater_mod.verify_file_sha256(
                    pkg_path,
                    getattr(manifest, "sha256", ""),
                    getattr(manifest, "size", 0),
                )
                updater_mod.stage_update(pkg_path, manifest)
                self._bridge.update_stage_done.emit(
                    True,
                    manifest,
                    f"新版本 v{ver} 已下载、通过 SHA-256 校验并准备就绪，重启软件即可完成无损更新。",
                )
            except Exception as exc:
                self._bridge.update_stage_done.emit(False, manifest, str(exc))

        threading.Thread(target=_worker, name="MainWindowUpdateStage", daemon=True).start()

    def _on_update_stage_done(self, ok: bool, manifest: object, msg: str) -> None:
        self._updating_app = False
        self.btn_check_update.setEnabled(True)
        ver = str(getattr(manifest, "version", "") or "")
        if not ok:
            self.lbl_status_msg.setText(f"❌ 更新准备失败：{msg}")
            if not self._closing:
                QMessageBox.warning(self, "更新失败", f"下载或校验更新包 v{ver} 失败：\n{msg}")
            return

        self.lbl_status_msg.setText(f"✅ 更新 v{ver} 已准备就绪，重启即可生效")
        if not self._closing:
            QMessageBox.information(
                self,
                "更新已准备就绪",
                f"{msg}\n\n提示：请通过便携包根目录的 CallTranslator.exe 重启以自动完成切换。",
            )

    # ------------------------------------------------------------------
    # System Tray & Global Hotkey (Ctrl+Alt+L Click-Through Toggle)
    # ------------------------------------------------------------------

    def _setup_tray_and_hotkey(self) -> None:
        ico = get_app_icon()
        if QSystemTrayIcon.isSystemTrayAvailable() and not ico.isNull():
            tray = QSystemTrayIcon(ico, self)
            loc_short = _lang_short_zh(self._session.local_lang)
            rem_short = _lang_short_zh(self._session.remote_lang)
            tray.setToolTip(
                f"通话翻译助手 ({loc_short}↔{rem_short}) · 纯本地离线 · Ctrl+Alt+L 切换悬浮穿透"
            )
            menu = QMenu(self)
            act_show = menu.addAction("🪟 显示主窗口")
            act_show.triggered.connect(self._bring_to_front)
            act_toggle = menu.addAction("▶ 开始 / 停止翻译")
            act_toggle.triggered.connect(self._toggle_start_stop)
            act_ov = menu.addAction("💬 显示 / 隐藏悬浮字幕")
            act_ov.triggered.connect(lambda: self.chk_floating_overlay.setChecked(not self.chk_floating_overlay.isChecked()))
            act_unlock = menu.addAction("🔓 解除悬浮穿透 (Ctrl+Alt+L)")
            act_unlock.triggered.connect(self._on_unlock_overlay_clicked)
            menu.addSeparator()
            act_quit = menu.addAction("❌ 退出程序")
            act_quit.triggered.connect(self.close)
            tray.setContextMenu(menu)
            tray.activated.connect(
                lambda reason: self._bring_to_front()
                if reason == QSystemTrayIcon.ActivationReason.DoubleClick
                else None
            )
            tray.show()
            self._tray_icon = tray

        # Register Windows global hotkey Ctrl+Alt+L
        if sys.platform == "win32":
            try:
                hwnd = int(self.winId())
                ok = bool(
                    ctypes.windll.user32.RegisterHotKey(
                        hwnd,
                        _HOTKEY_ID_CLICK_THROUGH,
                        _MOD_CONTROL | _MOD_ALT | _MOD_NOREPEAT,
                        _VK_L,
                    )
                )
                if ok:
                    self._hotkey_registered = True
                    app = QApplication.instance()
                    if app is not None:
                        self._hotkey_filter = _WinGlobalHotkeyFilter(
                            _HOTKEY_ID_CLICK_THROUGH,
                            self._on_global_click_through_hotkey,
                        )
                        app.installNativeEventFilter(self._hotkey_filter)
            except Exception:
                pass

    def _bring_to_front(self) -> None:
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _on_global_click_through_hotkey(self) -> None:
        if not self._overlay.isVisible():
            self.chk_floating_overlay.setChecked(True)
            return
        self._overlay.set_click_through(not self._overlay.is_click_through)

    # ------------------------------------------------------------------
    # Clean Shutdown
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # noqa: N802
        self._closing = True
        self._idle_vram_timer.stop()
        self._scroll_timer.stop()
        if self._hotkey_registered and sys.platform == "win32":
            try:
                ctypes.windll.user32.UnregisterHotKey(int(self.winId()), _HOTKEY_ID_CLICK_THROUGH)
            except Exception:
                pass
            self._hotkey_registered = False
        if self._hotkey_filter is not None:
            app = QApplication.instance()
            if app is not None:
                try:
                    app.removeNativeEventFilter(self._hotkey_filter)
                except Exception:
                    pass
            self._hotkey_filter = None
        if self._tray_icon is not None:
            try:
                self._tray_icon.hide()
                self._tray_icon.deleteLater()
            except Exception:
                pass
            self._tray_icon = None
        # R4 privacy invariant: never persist record_subtitles=True across launches
        self._session.set_record_subtitles(False)
        try:
            save_config(self._session.config)
        except Exception:
            pass
        try:
            self._overlay.close()
        except Exception:
            pass
        if self._diag_dialog is not None:
            try:
                self._diag_dialog.close()
            except Exception:
                pass
        if self._glossary_dialog is not None:
            try:
                self._glossary_dialog.close()
            except Exception:
                pass
        if self._model_manager_dialog is not None:
            try:
                self._model_manager_dialog.close()
            except Exception:
                pass
        try:
            self._session.close()
        except Exception:
            pass
        super().closeEvent(event)
