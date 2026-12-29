"""Stage-2 PySide6 UI walkthrough, signal bridge, dialogs, confirmation, privacy & CLI preflight tests."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import socketserver
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt, QTimer, qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from call_translator.audio.devices import enumerate_devices
from call_translator.core.compliance import configure_offline_env, install_f5_stubs
from call_translator.core.config import AppConfig, get_app_root, save_config
from call_translator.core.model_paths import get_required_models_for_pair
from call_translator.core.portable import bootstrap_portable_env
from call_translator.core.types import (
    Direction,
    GlossaryDirection,
    ModelTier,
    PendingConfirmation,
    PipelineState,
    SessionMode,
    SubtitleRecord,
    TelemetrySnapshot,
    UtteranceEvent,
)
from call_translator.core.updater import PendingUpdateState, load_pending_update_state, save_pending_update_state
from call_translator.languages.registry import LANGUAGE_PROFILES
from call_translator.pipeline.session import TranslationSession
from call_translator.text.glossary import GlossaryStore, get_glossary_path_for_pair
from call_translator.ui import ModelManagerDialog
from call_translator.ui.diagnostics_dialog import AudioDiagnosticsDialog
from call_translator.ui.glossary_dialog import GlossaryEditorDialog
from call_translator.ui.main_window import MainWindow
from call_translator.ui.setup_wizard import SetupWizardDialog
from call_translator.ui.theme import apply_studio_theme


class _StubTranslator:
    """Fast deterministic translator stub for UI confirmation edit & re-speak flow."""

    def translate_zh_to_my(self, zh_text: str, glossary=None, beam_size: int = 2):
        del glossary, beam_size
        return SimpleNamespace(
            src_zh=zh_text,
            en_pivot="confirm US$3,500",
            tgt_my="US$3,500 ကျသင့်ပါတယ်",
            glossary_hits=[],
            latency_ms=12.0,
        )

    def back_translate_my_to_zh(self, my_text: str, beam_size: int = 1) -> str:
        del beam_size
        return f"回译({my_text[:24]})"

    def close(self) -> None:
        pass


class _StubTts:
    """Fast deterministic TTS stub for UI confirmation approval playback check."""

    def synthesize(self, my_text: str, steps: int = 16):
        del steps
        return SimpleNamespace(
            pcm_24k=np.zeros(2400, dtype=np.float32),
            sample_rate=24000,
            tts_input_text=my_text,
            duration_s=0.1,
            latency_ms=5.0,
            backend="stub",
        )

    def close(self) -> None:
        pass


@pytest.fixture(scope="session")
def qt_app():
    install_f5_stubs()
    configure_offline_env(True)
    app = QApplication.instance()
    if app is None:
        app = QApplication(["call-translator-test"])
    apply_studio_theme(app)
    return app


def _pump_events(app: QApplication, duration_s: float = 0.08) -> None:
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)


def _wait_until(app: QApplication, pred, timeout_s: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.015)
    app.processEvents()
    return bool(pred())


# ---------------------------------------------------------------------------
# 1. CLI --check preflight subprocess & MainWindow defaults
# ---------------------------------------------------------------------------


def test_app_cli_check_preflight_subprocess() -> None:
    root = get_app_root()
    proc = subprocess.run(
        [sys.executable, str(root / "app.py"), "--check"],
        cwd=str(root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, f"app.py --check failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["compliance_ok"] is True
    assert payload["portable_ok"] is True
    assert payload["offline_env_ready"] is True
    assert payload["forbidden_packages"] == []
    assert payload["source_violations"] == []
    assert payload["stub_issues"] == []
    if (root / "bench" / "models").is_dir():
        assert payload["models_cached"] == "10/10"
        assert payload["required_models_cached"] == "4/4"
        assert payload["audio_devices"]["loopbacks"] >= 1


def test_main_window_defaults_and_zero_qt_warnings(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    portable_root = tmp_path / "portable_defaults"
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(portable_root / "data"))
    bootstrap_portable_env(ensure_dirs=True)

    qt_warnings: list[str] = []

    def _msg_handler(msg_type, _ctx, msg) -> None:
        text = str(msg)
        if "Warning" in str(msg_type) or "Critical" in str(msg_type) or "Fatal" in str(msg_type):
            qt_warnings.append(f"{msg_type}: {text}")

    old_handler = qInstallMessageHandler(_msg_handler)
    cfg = AppConfig(glossary_path=str(tmp_path / "glossary.json"))
    session = TranslationSession(config=cfg, glossary=GlossaryStore())
    win = MainWindow(session=session)
    try:
        win.show()
        _pump_events(qt_app, 0.15)

        assert win.chk_record_subtitles.isChecked() is False
        assert "不自动保存" in win.lbl_privacy_status.text()
        assert win.chk_confirm_before_speak.isChecked() is False
        assert "纯本地" in win.badge_compliance.text()
        assert win.badge_state.text() == "待机中"
        inv_chk = enumerate_devices(force_refresh=False)
        if inv_chk.inputs:
            assert win.combo_quick_mic.count() >= 1
        if inv_chk.loopbacks:
            assert win.combo_quick_loopback.count() >= 1
        if inv_chk.outputs:
            assert win.combo_quick_virtual_cable.count() >= 1
        assert "麦克风选" in win.lbl_quick_call_hint.text()
        assert win.combo_local_lang.count() == len(LANGUAGE_PROFILES)
        assert win.combo_remote_lang.count() == len(LANGUAGE_PROFILES)
        assert win.btn_model_manager.text() == "📦 模型中心"
        assert win.btn_check_update.text() == "🔄 检查更新"
        win.btn_quick_auto_audio.click()
        _pump_events(qt_app, 0.05)
        assert "自动配好" in win.lbl_status_msg.text() or "匹配" in win.lbl_status_msg.text()
        assert qt_warnings == [], f"Unexpected Qt warnings: {qt_warnings}"
    finally:
        win.close()
        _pump_events(qt_app, 0.05)
        qInstallMessageHandler(old_handler)
    assert not (fake_appdata / "CallTranslator").exists()


# ---------------------------------------------------------------------------
# 2. Thread-safe Signal Bridge, Feed Cards, Overlay Sync, Confirm, Mute, Barge-in & Export
# ---------------------------------------------------------------------------


def test_ui_signal_bridge_confirmation_controls_and_export(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    portable_root = tmp_path / "portable_bridge"
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(portable_root / "data"))
    bootstrap_portable_env(ensure_dirs=True)
    cfg = AppConfig(glossary_path=str(tmp_path / "glossary.json"))
    session = TranslationSession(
        config=cfg,
        glossary=GlossaryStore(),
        translator=_StubTranslator(),
        tts=_StubTts(),
    )
    win = MainWindow(session=session)
    try:
        win.show()
        _pump_events(qt_app, 0.1)

        # Emit callbacks from a real background thread to prove QueuedConnection thread safety
        sub_caller = SubtitleRecord(
            utterance_id="utt_caller_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="မင်္ဂလာပါ ခင်ဗျာ",
            translated_text="您好。",
            duration_ms=1400.0,
            e2e_ms=320.0,
        )
        sub_you = SubtitleRecord(
            utterance_id="utt_you_1",
            direction=Direction.DIR_A_ZH_TO_MY,
            speaker="You",
            source_text="请确认一下清关费。",
            translated_text="အကောက်ခွန်ရှင်းလင်းခကို အတည်ပြုပေးပါ။",
            back_translation="请确认清关费。",
            duration_ms=1600.0,
            e2e_ms=780.0,
        )
        ev_caller = UtteranceEvent(
            utterance_id="utt_caller_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            src_text=sub_caller.source_text,
            tgt_text=sub_caller.translated_text,
            vad_ms=5.0,
            asr_ms=29.0,
            mt_ms=140.0,
            e2e_ms=320.0,
        )
        ev_you = UtteranceEvent(
            utterance_id="utt_you_1",
            direction=Direction.DIR_A_ZH_TO_MY,
            src_text=sub_you.source_text,
            tgt_text=sub_you.translated_text,
            back_translation=sub_you.back_translation,
            glossary_hits=["清关费->အကောက်ခွန်ရှင်းလင်းခ"],
            vad_ms=6.0,
            asr_ms=210.0,
            mt_ms=240.0,
            tts_ms=310.0,
            e2e_ms=780.0,
        )
        ev_echo = UtteranceEvent(
            utterance_id="utt_echo_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            src_text="အကောက်ခွန်ရှင်းလင်းခ",
            tgt_text="",
            is_echo_dropped=True,
            status="echo_dropped",
        )
        snap = TelemetrySnapshot(
            state=PipelineState.RUNNING,
            tier=ModelTier.FLAGSHIP,
            gpu_total_mib=8188,
            gpu_used_mib=6100,
            gpu_process_mib=3694,
            gpu_budget_mib=4915,
            dir_a_e2e_ms=780.0,
            dir_b_e2e_ms=320.0,
            echo_dropped_count=1,
            message="Running",
        )

        def _bg_emit() -> None:
            session._record_subtitle(sub_caller)
            session._record_subtitle(sub_you)
            session.on_state_change(PipelineState.RUNNING, "Running (flagship)")  # type: ignore[misc]
            session.on_utterance(ev_caller)  # type: ignore[misc]
            session.on_utterance(ev_you)  # type: ignore[misc]
            session.on_utterance(ev_echo)  # type: ignore[misc]
            session.on_telemetry(snap)  # type: ignore[misc]
            session.on_diagnostic("echo_dropped", "EchoGuard dropped 1 echo")  # type: ignore[misc]

        th = threading.Thread(target=_bg_emit)
        th.start()
        th.join(timeout=2.0)

        assert _wait_until(
            qt_app,
            lambda: win._feed_inner.findChild(object, "card_caller") is not None
            and win._feed_inner.findChild(object, "card_you") is not None
            and "780" in win.lbl_dir_a_latency.text(),
        )
        assert win.badge_state.text() == "翻译中"
        assert "320" in win.lbl_dir_b_latency.text()
        assert "6100 / 8188 MiB" in win.bar_vram.format()
        assert "1 条" in win.lbl_echo_status.text()
        assert win._feed_inner.findChild(object, "card_notice") is not None

        # Verify SubtitleOverlay synced both Caller & You subtitles + back-translation
        ov = win._overlay
        assert "မင်္ဂလာပါ" in ov.lbl_caller_src.text()
        assert ov.lbl_caller_tgt.text() == "您好。"
        assert "请确认一下清关费" in ov.lbl_you_src.text()
        assert "အကောက်ခွန်ရှင်းလင်းခ" in ov.lbl_you_tgt.text()
        assert "请确认清关费" in ov.lbl_you_back.text()

        # Overlay toggle, opacity slider, redesigned HUD controls (bilingual, font size, pause-caller sync, click-through), Clear, Hide
        win.chk_floating_overlay.setChecked(True)
        _pump_events(qt_app, 0.05)
        assert ov.isVisible() is True
        ov.slider_opacity.setValue(60)
        _pump_events(qt_app, 0.03)
        assert session.config.overlay_opacity == pytest.approx(0.60, abs=0.02)

        # Previous-line stays visible in multi-line flat stream on second caller subtitle
        sub_caller2 = SubtitleRecord(
            utterance_id="utt_caller_2",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="ကျေးဇူးတင်ပါတယ်",
            translated_text="谢谢您。",
            e2e_ms=260.0,
        )
        ov.update_subtitle(sub_caller2)
        assert ov.row_count >= 3
        assert ov.lbl_caller_prev.isVisible() is True
        assert "您好" in ov.lbl_caller_prev.text()

        # Overlay integrated Start/Stop button & App icon loaded
        assert ov.btn_start_stop.text() in ("▶ 开始", "⏹ 停止")
        ov.set_running_state(True)
        assert "停止" in ov.btn_start_stop.text()
        ov.set_running_state(False)
        assert "开始" in ov.btn_start_stop.text()
        assert not win.windowIcon().isNull()

        # Bilingual vs Chinese-only toggle & font size buttons
        ov.btn_bilingual.setChecked(False)
        _pump_events(qt_app, 0.02)
        assert session.config.overlay_show_source is False
        assert ov.lbl_caller_src.isVisible() is False
        ov.btn_bilingual.setChecked(True)
        assert session.config.overlay_show_source is True

        base_fs = session.config.overlay_font_size
        ov.btn_font_inc.click()
        assert session.config.overlay_font_size == base_fs + 1
        ov.btn_font_dec.click()
        assert session.config.overlay_font_size == base_fs

        # Pause Caller two-way sync between MainWindow & SubtitleOverlay
        win.btn_mute_loopback.setChecked(True)
        _pump_events(qt_app, 0.02)
        assert session.config.loopback_muted is True
        assert ov.btn_pause_caller.isChecked() is True
        assert "已暂停" in win.btn_mute_loopback.text()
        ov.btn_pause_caller.setChecked(False)
        _pump_events(qt_app, 0.02)
        assert session.config.loopback_muted is False
        assert win.btn_mute_loopback.isChecked() is False

        # Click-through lock & MainWindow 1-click unlock sync
        ov.btn_lock.click()
        _pump_events(qt_app, 0.04)
        assert ov.is_click_through is True
        assert win.btn_overlay_unlock.isVisible() is True
        win.btn_overlay_unlock.click()
        _pump_events(qt_app, 0.04)
        assert ov.is_click_through is False
        assert win.btn_overlay_unlock.isVisible() is False

        # Listen-Only mode UI switch: hides You card, dims Dir A controls, keeps Pause Caller active
        lo_idx = win.combo_mode.findData(SessionMode.LISTEN_ONLY.value)
        assert lo_idx >= 0
        win.combo_mode.setCurrentIndex(lo_idx)
        _pump_events(qt_app, 0.04)
        assert session.config.session_mode == SessionMode.LISTEN_ONLY
        assert win.btn_mute_mic.isEnabled() is False
        assert win.btn_mute_tts.isEnabled() is False
        assert win.btn_barge_in.isEnabled() is False
        assert win.btn_mute_loopback.isEnabled() is True
        assert ov._you_box.isVisible() is False
        assert "无需麦克风和虚拟声卡" in win.lbl_quick_call_hint.text()

        # Switch back to Bidirectional before testing Dir A controls below
        bi_idx = win.combo_mode.findData(SessionMode.BIDIRECTIONAL.value)
        win.combo_mode.setCurrentIndex(bi_idx)
        _pump_events(qt_app, 0.04)
        assert session.config.session_mode == SessionMode.BIDIRECTIONAL
        assert win.btn_mute_mic.isEnabled() is True
        assert ov._you_box.isVisible() is True

        ov.btn_clear.click()
        assert "等待对方说话" in ov.lbl_caller_src.text()
        ov.btn_hide.click()
        _pump_events(qt_app, 0.03)
        assert ov.isVisible() is False
        assert win.chk_floating_overlay.isChecked() is False

        # Mute Mic, Mute Virtual Mic Output, Barge-In, Local Monitor conflict guard
        win.btn_mute_mic.setChecked(True)
        assert session.config.mic_muted is True
        assert "已静音" in win.btn_mute_mic.text()

        win.btn_mute_tts.setChecked(True)
        assert session.config.tts_muted is True
        assert "已暂停" in win.btn_mute_tts.text()
        win.btn_mute_tts.setChecked(False)

        prev_epoch = session.barge_in_epoch
        win.btn_barge_in.click()
        assert session.barge_in_epoch == prev_epoch + 1

        # Force matching monitor & loopback endpoints -> verify conflict warning
        inv = session.inventory
        phys_lb = next((d for d in inv.loopbacks if not d.is_virtual_cable), None)
        if phys_lb is not None:
            phys_out = inv.find_output(phys_lb.name.replace(" [Loopback]", ""))
            if phys_out is not None:
                session.select_devices(loopback_name=phys_lb.name, monitor_name=phys_out.name)
                win._refresh_monitor_conflict_ui()
                assert win.chk_local_monitor.isEnabled() is False
                assert "冲突" in win.lbl_monitor_warn.text()

        # Critical-Scene Confirmation flow: toggle, edit & re-speak, approve, cancel
        win.chk_confirm_before_speak.setChecked(True)
        assert session.config.confirm_before_speak is True

        p1 = PendingConfirmation(
            utterance_id="conf_edit_1",
            epoch=session.barge_in_epoch,
            zh_source="总共三千五百美元。",
            en_pivot="Total 3500 USD.",
            my_translated="စုစုပေါင်း ဒေါ်လာ 3500 ပါ။",
            tts_input_text="စုစုပေါင်း သုံးထောင်ငါးရာ ဒေါ်လာ ပါ။",
            back_translation="一共3500美元。",
        )
        p2 = PendingConfirmation(
            utterance_id="conf_cancel_2",
            epoch=session.barge_in_epoch,
            zh_source="取消测试。",
            en_pivot="Cancel test.",
            my_translated="ပယ်ဖျက်စမ်းသပ်မှု။",
            tts_input_text="ပယ်ဖျက်စမ်းသပ်မှု။",
            back_translation="取消测试。",
        )
        with session._lock:
            session._pending[p1.utterance_id] = p1
            session._pending[p2.utterance_id] = p2
        session.on_pending_confirmation(p1)  # type: ignore[misc]
        session.on_pending_confirmation(p2)  # type: ignore[misc]
        assert _wait_until(qt_app, lambda: len(win._pending_cards) == 2)

        card1 = win._pending_cards["conf_edit_1"]
        card1.edit_my.setPlainText("US$3,500 ကျသင့်ပါတယ်")
        card1.btn_edit_respeak.click()
        assert _wait_until(qt_app, lambda: "conf_edit_1" not in win._pending_cards, timeout_s=3.0)
        assert session.echo_guard.is_echo("US$3,500 ကျသင့်ပါတယ်")[0] or session.echo_guard.is_echo("သုံးထောင်ငါးရာ ဒေါ်လာ ကျသင့်ပါတယ်")[0]

        card2 = win._pending_cards["conf_cancel_2"]
        card2.btn_cancel.click()
        assert _wait_until(qt_app, lambda: "conf_cancel_2" not in win._pending_cards, timeout_s=2.0)

        # Subtitle Recording toggle ON + Export (.txt / .srt / .json) + Clear Session
        assert win.chk_record_subtitles.isChecked() is False
        win.chk_record_subtitles.setChecked(True)
        assert session.config.record_subtitles is True
        assert "正在记录字幕" in win.lbl_privacy_status.text()

        for ext, filt in (
            ("txt", "Text Log (*.txt)"),
            ("srt", "SubRip Subtitles (*.srt)"),
            ("json", "JSON (*.json)"),
        ):
            out_target = tmp_path / f"ui_export.{ext}"
            monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, p=out_target, f=filt: (str(p), f))
            win.btn_export_subtitles.click()
            assert out_target.is_file() and out_target.stat().st_size > 0

        assert "-->" in (tmp_path / "ui_export.srt").read_text(encoding="utf-8")
        exported_json = json.loads((tmp_path / "ui_export.json").read_text(encoding="utf-8"))
        assert isinstance(exported_json, list) and len(exported_json) >= 2

        win.btn_clear_session.click()
        _pump_events(qt_app, 0.05)
        assert session.get_subtitles() == []
        assert win._feed_layout.count() == 1
    finally:
        win.close()
        _pump_events(qt_app, 0.05)
    assert not (fake_appdata / "CallTranslator").exists()


# ---------------------------------------------------------------------------
# 3. Dialogs Walkthrough (SetupWizard, AudioDiagnostics, GlossaryEditor)
# ---------------------------------------------------------------------------


def test_dialogs_setup_diagnostics_and_glossary_walkthrough(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(tmp_path / "data_dialogs"))
    bootstrap_portable_env(ensure_dirs=True)

    # A. SetupWizardDialog (active-pair minimal models + ModelManager button)
    inv = enumerate_devices(force_refresh=False)
    wizard = SetupWizardDialog(inventory=inv, can_reinit_audio=False)
    try:
        wizard.show()
        _pump_events(qt_app, 0.05)
        assert "Voicemod" in wizard.lbl_cable_status.text() or "虚拟声卡" in wizard.lbl_cable_status.text()
        from call_translator.languages.planner import plan_scenario

        from call_translator.core.model_paths import resolve_model_status

        expected_keys = plan_scenario("my", "bidirectional").required_model_keys
        assert wizard.tbl_models.rowCount() == len(expected_keys)
        ready_count = sum(1 for k in expected_keys if resolve_model_status(k).is_ready)
        assert f"{ready_count}/{len(expected_keys)} 已就绪" in wizard.lbl_model_summary.text()
        assert "模型管理中心" in wizard.btn_open_model_manager.text()
        wizard.chk_headphones.setChecked(True)
        wizard.chk_call_app_configured.setChecked(True)
        if ready_count == len(expected_keys) and inv.outputs:
            assert "准备就绪" in wizard.lbl_overall_ready.text()
    finally:
        wizard.close()

    # B. AudioDiagnosticsDialog
    cfg = AppConfig(glossary_path=str(tmp_path / "glossary.json"))
    session = TranslationSession(config=cfg, glossary=GlossaryStore())
    diag = AudioDiagnosticsDialog(session, auto_start_probes=bool(inv.outputs or inv.inputs))
    try:
        diag.show()
        _pump_events(qt_app, 0.20)
        if inv.inputs:
            assert diag.combo_mic.count() >= 1
        if inv.loopbacks:
            assert diag.combo_loopback.count() >= 1
        if inv.outputs:
            assert diag.combo_virtual_cable.count() >= 1
            assert diag.combo_monitor.count() >= 1

        # Select matching monitor & loopback endpoints -> verify conflict warning label
        lb_name = str(diag.combo_loopback.currentData() or "")
        base_name = lb_name.replace(" [Loopback]", "")
        mon_idx = diag.combo_monitor.findData(base_name)
        if mon_idx >= 0 and base_name:
            diag.combo_monitor.setCurrentIndex(mon_idx)
            _pump_events(qt_app, 0.03)
            assert "冲突" in diag.lbl_conflict_warning.text()

        # Refresh devices + live audio probes (only when physical/virtual audio devices exist)
        diag.btn_refresh_devices.click()
        assert _wait_until(
            qt_app,
            lambda: "已重新扫描本机声卡" in diag.txt_diag_log.toPlainText(),
            timeout_s=5.0,
        )
        if inv.outputs and inv.loopbacks:
            diag.btn_test_tone.click()
            assert _wait_until(
                qt_app,
                lambda: "测试音发送成功" in diag.txt_diag_log.toPlainText(),
                timeout_s=5.0,
            )
            _wait_until(qt_app, lambda: not diag._busy, timeout_s=2.0)

            # Dialing 2s loopback probe + waiting for idle VU probes restart cleanly with 0 Qt warnings
            qt_diag_warnings: list[str] = []

            def _diag_msg_handler(msg_type, _ctx, msg) -> None:
                if "Warning" in str(msg_type) or "Critical" in str(msg_type) or "Fatal" in str(msg_type):
                    qt_diag_warnings.append(f"{msg_type}: {msg}")

            prev_handler = qInstallMessageHandler(_diag_msg_handler)
            try:
                diag.btn_test_loopback.click()
                assert _wait_until(
                    qt_app,
                    lambda: "环回抓取正常" in diag.txt_diag_log.toPlainText(),
                    timeout_s=6.0,
                )
                _pump_events(qt_app, 0.25)
                with diag._probe_lock:
                    assert diag._probe_lb is not None or diag._probe_mic is not None, (
                        "Idle VU probes did not restart after 2s loopback probe"
                    )
                assert qt_diag_warnings == [], f"Qt thread/warning issues during loopback probe: {qt_diag_warnings}"
            finally:
                qInstallMessageHandler(prev_handler)
    finally:
        diag.accept()
        diag.close()
        session.close()
        _pump_events(qt_app, 0.05)

    # C. GlossaryEditorDialog
    g_path = tmp_path / "custom_glossary.json"
    store = GlossaryStore()
    initial_count = len(store.list_entries())
    g_dlg = GlossaryEditorDialog(store, glossary_path=g_path)
    try:
        g_dlg.show()
        _pump_events(qt_app, 0.05)
        assert g_dlg.table.rowCount() == initial_count

        # Verify default live matcher preview
        assert "命中" in g_dlg.lbl_test_output.text()

        # Add a custom zh->my rule, test live matcher, apply & save
        g_dlg.btn_add.click()
        new_row = g_dlg.table.rowCount() - 1
        g_dlg.table.item(new_row, 2).setText("提货单")
        g_dlg.table.item(new_row, 3).setText("ကုန်ထုတ်လွှာ")
        g_dlg.table.item(new_row, 4).setText("Delivery order")

        g_dlg.edit_test_input.setText("请把提货单发给我")
        _pump_events(qt_app, 0.05)
        assert "ကုန်ထုတ်လွှာ" in g_dlg.lbl_test_output.text()

        g_dlg.btn_apply_save.click()
        _pump_events(qt_app, 0.03)
    finally:
        g_dlg.close()

    assert g_path.is_file()
    zh_terms = {e.src_term: e.tgt_term for e in store.list_entries(GlossaryDirection.ZH_TO_MY)}
    assert zh_terms["提货单"] == "ကုန်ထုတ်လွှာ"
    assert not (fake_appdata / "CallTranslator").exists()


# ---------------------------------------------------------------------------
# 4. Regression: Privacy Persistence Reset & Editable ZH Confirmation Recovery
# ---------------------------------------------------------------------------


def test_record_subtitles_resets_across_close_and_editable_zh_confirm_recovery(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    portable_root = tmp_path / "portable_privacy"
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(portable_root / "data"))
    bootstrap_portable_env(ensure_dirs=True)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_kw: QMessageBox.StandardButton.Ok)

    class _RecordingTranslator(_StubTranslator):
        def __init__(self):
            self.zh_calls: list[str] = []
            self.should_fail = False

        def translate_zh_to_my(self, zh_text: str, glossary=None, beam_size: int = 2):
            self.zh_calls.append(zh_text)
            if self.should_fail:
                raise RuntimeError("simulated translator failure")
            return super().translate_zh_to_my(zh_text, glossary=glossary, beam_size=beam_size)

    rec_trans = _RecordingTranslator()
    cfg = AppConfig(glossary_path=str(tmp_path / "glossary.json"))
    session = TranslationSession(
        config=cfg,
        glossary=GlossaryStore(),
        translator=rec_trans,
        tts=_StubTts(),
    )
    win = MainWindow(session=session)
    try:
        win.show()
        _pump_events(qt_app, 0.08)

        # Toggle record_subtitles ON during session
        win.chk_record_subtitles.setChecked(True)
        assert session.config.record_subtitles is True
        assert "正在记录字幕" in win.lbl_privacy_status.text()

        # Test editable Chinese field (edit_confirm_zh) + error recovery on failure + btn_approve
        win.chk_confirm_before_speak.setChecked(True)
        p_zh = PendingConfirmation(
            utterance_id="conf_zh_err_1",
            epoch=session.barge_in_epoch,
            zh_source="原中文句子。",
            en_pivot="Original.",
            my_translated="မူလမြန်မာစာ။",
            tts_input_text="မူလမြန်မာစာ။",
            back_translation="原中文句子。",
        )
        p_zh2 = PendingConfirmation(
            utterance_id="conf_zh_ok_2",
            epoch=session.barge_in_epoch,
            zh_source="第二句原中文。",
            en_pivot="Second.",
            my_translated="ဒုတိယမြန်မာစာ။",
            tts_input_text="ဒုတိယမြန်မာစာ။",
            back_translation="第二句原中文。",
        )
        with session._lock:
            session._pending[p_zh.utterance_id] = p_zh
            session._pending[p_zh2.utterance_id] = p_zh2
        session.on_pending_confirmation(p_zh)  # type: ignore[misc]
        session.on_pending_confirmation(p_zh2)  # type: ignore[misc]
        assert _wait_until(qt_app, lambda: len(win._pending_cards) == 2)

        # Simulate failure during btn_edit_respeak -> card must remain & buttons re-enabled
        rec_trans.should_fail = True
        card_err = win._pending_cards["conf_zh_err_1"]
        card_err.edit_zh.setPlainText("修改后的中文句子。")
        card_err.btn_edit_respeak.click()
        assert _wait_until(
            qt_app,
            lambda: "conf_zh_err_1" in win._pending_cards and card_err.btn_edit_respeak.isEnabled(),
            timeout_s=3.0,
        )
        assert card_err.btn_approve.isEnabled() is True
        assert card_err.btn_cancel.isEnabled() is True
        status_err = win.lbl_status_msg.text()
        assert any(tok in status_err for tok in ("失败", "遇到意外问题", "恢复"))
        assert "RuntimeError" not in status_err and "Traceback" not in status_err
        with session._lock:
            assert "conf_zh_err_1" in session._pending

        # Recover and approve via btn_edit_respeak with edited Chinese (without manual re-insertion)
        rec_trans.should_fail = False
        card_err.btn_edit_respeak.click()
        assert _wait_until(qt_app, lambda: "conf_zh_err_1" not in win._pending_cards, timeout_s=3.0)
        assert "修改后的中文句子。" in rec_trans.zh_calls

        # Edit Chinese on p_zh2 and click btn_approve directly -> must pass edited_zh_text
        card_ok = win._pending_cards["conf_zh_ok_2"]
        card_ok.edit_zh.setPlainText("通过Approve修改的中文。")
        card_ok.btn_approve.click()
        assert _wait_until(qt_app, lambda: "conf_zh_ok_2" not in win._pending_cards, timeout_s=3.0)
        assert "通过Approve修改的中文。" in rec_trans.zh_calls
    finally:
        win.close()
        _pump_events(qt_app, 0.05)

    # Re-launch fresh MainWindow loading saved config -> record_subtitles MUST reset to False
    win2 = MainWindow()
    try:
        win2.show()
        _pump_events(qt_app, 0.08)
        assert win2.chk_record_subtitles.isChecked() is False
        assert win2._session.config.record_subtitles is False
        assert "不自动保存" in win2.lbl_privacy_status.text()
    finally:
        win2.close()
        _pump_events(qt_app, 0.05)
    assert not (fake_appdata / "CallTranslator").exists()


# ---------------------------------------------------------------------------
# 5. M6: Dynamic Language UI, Model Manager, Hot-Update & --verify-startup
# ---------------------------------------------------------------------------


def _start_local_update_server(serve_dir: Path) -> tuple[socketserver.ThreadingMixIn, str]:
    class _QuietHandler(http.server.SimpleHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    class _Srv(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    handler = functools.partial(_QuietHandler, directory=str(serve_dir))
    server = _Srv(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def test_dynamic_language_switching_overlay_glossary_model_manager_and_updater(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_appdata = tmp_path / "appdata"
    portable_root = tmp_path / "portable_m6"
    (portable_root / "app").mkdir(parents=True)
    (portable_root / "app" / "version.json").write_text(json.dumps({"version": "0.2.0"}), encoding="utf-8")
    (portable_root / "app" / "marker.txt").write_text("old", encoding="utf-8")

    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(portable_root / "data"))
    monkeypatch.setenv("CALL_TRANSLATOR_MODELS_DIR", str(portable_root / "models"))
    monkeypatch.setenv("CALL_TRANSLATOR_CACHE_DIR", str(portable_root / "cache"))
    bootstrap_portable_env(ensure_dirs=True)

    # Local HTTP server serving a valid delta patch + manifest.json
    server_dir = tmp_path / "update_server"
    server_dir.mkdir()
    patch_zip = server_dir / "app-v0.5.0.zip"
    with zipfile.ZipFile(patch_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("version.json", json.dumps({"version": "0.5.0"}))
        zf.writestr("marker.txt", "new_v0.5.0")
    patch_sha = hashlib.sha256(patch_zip.read_bytes()).hexdigest().lower()
    patch_size = patch_zip.stat().st_size

    server, base_url = _start_local_update_server(server_dir)
    manifest_payload = {
        "version": "0.5.0",
        "min_base_version": "0.1.0",
        "patch_type": "delta",
        "asset_name": "app-v0.5.0.zip",
        "download_url": f"{base_url}/app-v0.5.0.zip",
        "sha256": patch_sha,
        "size": patch_size,
        "release_notes": "支持多语种与热更新测试",
    }
    (server_dir / "manifest.json").write_text(json.dumps(manifest_payload), encoding="utf-8")

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        update_manifest_url=f"{base_url}/manifest.json",
    )
    win = MainWindow(config=cfg)
    session = win._session
    try:
        win.show()
        _pump_events(qt_app, 0.1)

        # Verify MainWindow initialized pair glossary (zh->my) without marking glossary_explicit=True
        assert session._glossary_explicit is False
        assert len(win._glossary.list_entries("zh->my")) >= 5

        # 1. Verify promoted production labels on language combos
        en_idx = win.combo_remote_lang.findData("en")
        my_idx = win.combo_remote_lang.findData("my")
        zh_idx = win.combo_local_lang.findData("zh")
        assert en_idx >= 0 and my_idx >= 0 and zh_idx >= 0
        assert "[待验证]" not in win.combo_local_lang.itemText(zh_idx)
        assert "[待验证]" not in win.combo_remote_lang.itemText(my_idx)
        assert "英语 (en)" in win.combo_remote_lang.itemText(en_idx)
        assert "[待验证]" not in win.combo_remote_lang.itemText(en_idx)

        # 2. Switch remote language to English -> updates session, glossary, window title, tooltips & overlay
        win.combo_remote_lang.setCurrentIndex(en_idx)
        _pump_events(qt_app, 0.05)
        assert session.local_lang == "zh"
        assert session.remote_lang == "en"
        assert "英语" in win.windowTitle()
        assert "英语" in win.chk_local_monitor.toolTip()
        assert "英语" in win._overlay.lbl_caller_src.text()
        assert win._glossary is session.glossary
        assert win._glossary.list_entries("zh->my") == []
        assert win._glossary.list_entries() == []

        # Emit subtitle record for zh<->en and check feed card + overlay row tags
        sub_en = SubtitleRecord(
            utterance_id="utt_en_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="Please send the invoice.",
            translated_text="请发送发票。",
            src_lang="en",
            tgt_lang="zh",
        )
        session._record_subtitle(sub_en)
        assert _wait_until(qt_app, lambda: "Please send the invoice." in win._overlay.lbl_caller_src.text())
        assert "英语→中文" in win._overlay.lbl_caller_src.text()

        # Enforce local_lang != remote_lang when picking same language
        en_loc_idx = win.combo_local_lang.findData("en")
        win.combo_local_lang.setCurrentIndex(en_loc_idx)
        _pump_events(qt_app, 0.05)
        assert session.local_lang == "en"
        assert session.remote_lang == "zh"
        assert win.combo_local_lang.currentData() != win.combo_remote_lang.currentData()

        # Switch back to zh <-> en via swap button
        win.btn_swap_langs.click()
        _pump_events(qt_app, 0.05)
        assert session.local_lang == "zh"
        assert session.remote_lang == "en"

        # 3. Pair-isolated GlossaryEditorDialog for zh <-> en
        pair_g_path = get_glossary_path_for_pair("zh", "en")
        g_dlg = GlossaryEditorDialog(
            session.glossary,
            glossary_path=pair_g_path,
            local_lang="zh",
            remote_lang="en",
        )
        try:
            g_dlg.show()
            _pump_events(qt_app, 0.04)
            assert g_dlg.table.rowCount() == 0
            g_dlg.btn_add.click()
            g_dlg.table.item(0, 2).setText("发票")
            g_dlg.table.item(0, 3).setText("invoice")
            g_dlg.btn_apply_save.click()
            _pump_events(qt_app, 0.04)
        finally:
            g_dlg.close()

        assert pair_g_path.is_file()
        assert pair_g_path.name == "glossary_en_zh.json"
        assert not (portable_root / "data" / "glossary.json").exists()

        # Dynamic set_language_pair on GlossaryEditorDialog (v0.4.0 isolates glossaries per language: glossaries/<lang>.json)
        g_dlg2 = GlossaryEditorDialog(GlossaryStore.for_language("en"), local_lang="zh", remote_lang="en")
        try:
            g_dlg2.set_language_pair("ja", "ko")
            assert "日语" in g_dlg2.windowTitle() and "韩语" in g_dlg2.windowTitle()
            assert "ko.json" in g_dlg2.lbl_path.text()
        finally:
            g_dlg2.close()

        # 4. btn_model_manager opens ModelManagerDialog showing active-pair scenario plan models
        opened_mm: list[tuple[str, ...]] = []
        orig_mm_exec = ModelManagerDialog.exec

        def _capture_mm_exec(self_mm):
            opened_mm.append(self_mm.required_keys)
            return 0

        monkeypatch.setattr(ModelManagerDialog, "exec", _capture_mm_exec)
        win.btn_model_manager.click()
        _pump_events(qt_app, 0.03)
        assert len(opened_mm) == 1
        assert "qwen3_asr_0_6b_gguf" in opened_mm[0]
        assert "piper_en_us_onnx" in opened_mm[0]
        assert any(k in opened_mm[0] for k in ("hy_mt3_7b_iq3_gguf", "hy_mt3_1_8b_gguf"))
        monkeypatch.setattr(ModelManagerDialog, "exec", orig_mm_exec)

        # 5. btn_check_update -> local HTTP manifest -> confirm -> download -> SHA-256 -> stage
        info_msgs: list[str] = []
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *_a, **_kw: QMessageBox.StandardButton.Yes,
        )
        monkeypatch.setattr(
            QMessageBox,
            "information",
            lambda _p, _t, text, *_a, **_kw: (info_msgs.append(str(text)), QMessageBox.StandardButton.Ok)[1],
        )
        win.btn_check_update.click()
        assert _wait_until(
            qt_app,
            lambda: bool(info_msgs) and (portable_root / "app_next" / "marker.txt").is_file(),
            timeout_s=5.0,
        )
        assert (portable_root / "app_next" / "marker.txt").read_text(encoding="utf-8") == "new_v0.5.0"
        pending = load_pending_update_state(portable_root=portable_root)
        assert pending is not None and pending.status == "staged"
        assert pending.target_version == "0.5.0"
        assert any("0.5.0" in m for m in info_msgs)
    finally:
        win.close()
        _pump_events(qt_app, 0.05)
        server.shutdown()
        server.server_close()

    assert not (fake_appdata / "CallTranslator").exists()


def test_cli_verify_startup_and_isolated_check(tmp_path: Path) -> None:
    root = get_app_root()
    portable_root = tmp_path / "PortableVerify"
    data_dir = portable_root / "data"
    models_dir = portable_root / "models"
    cache_dir = portable_root / "cache"
    data_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)
    cache_dir.mkdir(parents=True)

    # Configure zh <-> en (requires 3 minimal models, not all 22+)
    save_config(AppConfig(local_lang="zh", remote_lang="en"), data_dir / "config.json")
    save_pending_update_state(
        PendingUpdateState(
            status="swapped",
            previous_version="0.1.0",
            target_version="0.2.0",
            attempts=0,
            max_attempts=1,
        ),
        portable_root=portable_root,
    )

    env = os.environ.copy()
    env["CALL_TRANSLATOR_PORTABLE_ROOT"] = str(portable_root)
    env["CALL_TRANSLATOR_STRICT_PORTABLE"] = "1"
    for k in ("CALL_TRANSLATOR_DATA_DIR", "CALL_TRANSLATOR_MODELS_DIR", "CALL_TRANSLATOR_CACHE_DIR"):
        env.pop(k, None)

    proc_chk = subprocess.run(
        [sys.executable, str(root / "app.py"), "--check"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc_chk.returncode == 0, f"stderr={proc_chk.stderr}"
    chk_json = json.loads(proc_chk.stdout)
    assert chk_json["compliance_ok"] is True
    assert chk_json["portable_ok"] is True
    assert chk_json["required_models_cached"] == "0/3"

    proc_vs = subprocess.run(
        [sys.executable, str(root / "app.py"), "--verify-startup"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc_vs.returncode == 0, f"stdout={proc_vs.stdout}\nstderr={proc_vs.stderr}"
    vs_json = json.loads(proc_vs.stdout)
    assert vs_json["ok"] is True
    assert vs_json["compliance_ok"] is True
    assert vs_json["portable_ok"] is True
    assert vs_json["update_confirmed"] is True
    assert vs_json["pending_status"] == "confirmed"
    reloaded = load_pending_update_state(portable_root=portable_root)
    assert reloaded is not None and reloaded.status == "confirmed"


def test_running_session_freezes_vram_plan_and_avoids_self_subtraction(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for #47: active session must freeze plan & ignore post-load self-VRAM drop."""
    import call_translator.core.vram as vram_mod
    import call_translator.ui.main_window as mw_mod
    from call_translator.core.types import PipelineState, UsageScenario
    from call_translator.core.vram import GpuVramInfo

    fake_appdata = tmp_path / "appdata"
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(tmp_path / "data_vram_freeze"))
    bootstrap_portable_env(ensure_dirs=True)

    idle_gpu = GpuVramInfo(
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        total_mib=8188,
        free_mib=6345,  # ~6.2 GB free
        used_mib=1843,  # ~1.8 GB used
        reserved_headroom_mib=384,
        safe_budget_mib=5961,
        has_gpu=True,
        backend="nvidia-smi",
    )
    loaded_gpu = GpuVramInfo(
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        total_mib=8188,
        free_mib=1638,  # ~1.6 GB free while our own OmniASR-1B + Hy-MT2-7B are loaded
        used_mib=6319,  # ~6.2 GB total PC VRAM used
        reserved_headroom_mib=384,
        safe_budget_mib=1254,
        has_gpu=True,
        backend="nvidia-smi",
    )
    current_gpu = {"info": idle_gpu}

    def _fake_probe(*_args, **_kwargs) -> GpuVramInfo:
        return current_gpu["info"]

    monkeypatch.setattr(vram_mod, "probe_gpu_vram", _fake_probe)
    monkeypatch.setattr(mw_mod, "probe_gpu_vram", _fake_probe)

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        quality_tier="auto",
        glossary_path=str(tmp_path / "data_vram_freeze" / "my.json"),
    )
    session = TranslationSession(config=cfg, glossary=GlossaryStore.for_language("my"))
    win = MainWindow(session=session)
    try:
        win.show()
        _pump_events(qt_app, 0.08)

        # 1. Idle at 6.2 GB free -> selects ultra (旗舰极准, ~4.5 GB), no amber lock notice
        win._on_idle_vram_updated(idle_gpu.total_mib, idle_gpu.used_mib, 0, idle_gpu, True)
        _pump_events(qt_app, 0.05)
        assert win.combo_tier.currentData() == "ultra"
        assert win.lbl_vram_lock_notice.isVisible() is False
        assert win.combo_tier.isEnabled() is True
        tier_before_start = session.config.quality_tier
        active_plan_before = win._active_plan
        assert active_plan_before is not None and active_plan_before.selected_tier == "ultra"

        # 2. Start session -> GPU VRAM drops to 1.6 GB free because OUR models loaded
        stop_unload_flags: list[bool] = []

        def _fake_start(*_args, **_kwargs) -> None:
            current_gpu["info"] = loaded_gpu
            session._execution_plan = active_plan_before
            session._state = PipelineState.RUNNING
            session._running = True

        def _fake_stop(*, unload_models: bool = False) -> None:
            stop_unload_flags.append(unload_models)
            session._running = False
            session._state = PipelineState.IDLE
            current_gpu["info"] = idle_gpu

        monkeypatch.setattr(session, "start", _fake_start)
        monkeypatch.setattr(session, "stop", _fake_stop)

        win.btn_start_stop.click()
        assert _wait_until(qt_app, lambda: session.is_running and not win._is_starting, timeout_s=3.0)
        _pump_events(qt_app, 0.06)

        # 3. Trigger VRAM polls & plan refresh while running at 1.6 GB free
        win._on_idle_vram_updated(loaded_gpu.total_mib, loaded_gpu.used_mib, 0, loaded_gpu, True)
        win._refresh_execution_plan_ui(auto_select_highest_safe=True)
        win._update_running_gpu_readout(
            gpu_name=loaded_gpu.gpu_name,
            total_mib=loaded_gpu.total_mib,
            used_mib=loaded_gpu.used_mib,
            free_mib=loaded_gpu.free_mib,
            proc_mib=0,
        )
        _pump_events(qt_app, 0.05)

        # Must stay frozen on ultra, NEVER flip to lite, NEVER show false amber downgrade banner!
        assert win.combo_tier.currentData() == "ultra"
        assert "旗舰极准" in win.combo_tier.currentText()
        assert "运行中" in win.lbl_plan_recipe.text() and "旗舰极准" in win.lbl_plan_recipe.text()
        assert win.lbl_vram_lock_notice.isVisible() is False
        assert session.config.quality_tier == tier_before_start
        assert "全机显存" in win.lbl_gpu_info.text() and "本软件约" in win.lbl_gpu_info.text()
        assert win.combo_tier.isEnabled() is False
        assert win.combo_mode.isEnabled() is False

        # 4. Stop session -> unloads models, restores 6.2 GB idle free VRAM, unlocks controls cleanly
        win.btn_start_stop.click()
        assert _wait_until(qt_app, lambda: (not session.is_running) and (not win._busy_action), timeout_s=3.0)
        _pump_events(qt_app, 0.10)

        assert stop_unload_flags == [True]
        assert win._active_run_plan is None
        assert win.combo_tier.isEnabled() is True
        assert win.combo_mode.isEnabled() is True
        assert _wait_until(qt_app, lambda: "可用 6.2 GB" in win.lbl_gpu_info.text(), timeout_s=3.0)
        assert win.combo_tier.currentData() == "ultra"
        assert win.lbl_vram_lock_notice.isVisible() is False
    finally:
        win.close()
        _pump_events(qt_app, 0.05)


# ---------------------------------------------------------------------------
# 10. #85 Startup Atomic Rollback, Fast Missing-Model Preflight & F5->MMS Fallback
# ---------------------------------------------------------------------------


def test_load_models_atomic_rollback_on_mid_startup_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mid-startup failure in load_models() MUST close all already-loaded engines (0 VRAM leak)."""
    import call_translator.pipeline.session as sess_mod
    from call_translator.core.types import UsageScenario

    closed_engines: list[str] = []

    class _CountingASR:
        def __init__(self, **_kwargs) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True
            closed_engines.append("user_asr")

    class _CountingMT:
        def __init__(self, **_kwargs) -> None:
            self.n_gpu_layers = 99
            self.closed = False

        def close(self) -> None:
            self.closed = True
            closed_engines.append("translator")

    class _FailingTTS:
        def __init__(self, **_kwargs) -> None:
            raise RuntimeError("simulated F5-ONNX init crash")

    monkeypatch.setattr(sess_mod, "has_gpu_accelerator", lambda: True)
    monkeypatch.setattr(sess_mod, "can_use_qwen3_asr", lambda: True)
    monkeypatch.setattr(sess_mod, "can_use_hy_mt2", lambda **_kw: True)
    monkeypatch.setattr(sess_mod, "can_use_f5_onnx", lambda: True)
    monkeypatch.setattr(sess_mod, "Qwen3ASREngine", _CountingASR)
    monkeypatch.setattr(sess_mod, "HyMT2Translator", _CountingMT)
    monkeypatch.setattr(sess_mod, "MyanmarTTSEngine", _FailingTTS)

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.SPEAK_ONLY,
        quality_tier="ultra",
        glossary_path=str(tmp_path / "glossary.json"),
    )
    session = TranslationSession(config=cfg, glossary=GlossaryStore())

    with pytest.raises(RuntimeError, match="simulated F5-ONNX init crash"):
        session.load_models(available_vram_mib=6000)

    assert "user_asr" in closed_engines
    assert "translator" in closed_engines
    assert session._chinese_asr is None
    assert session._translator is None
    assert session._tts is None
    assert session.has_loaded_models is False


def test_start_audio_stream_failure_unloads_models_and_sets_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Audio stream open failure in start() MUST unload models before entering ERROR state."""
    from call_translator.core.types import UsageScenario

    closed_engines: list[str] = []

    class _FakeEngine:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def close(self) -> None:
            closed_engines.append(self._tag)

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        glossary_path=str(tmp_path / "glossary.json"),
    )
    session = TranslationSession(config=cfg, glossary=GlossaryStore())

    def _fake_load_models(*_args, **_kwargs):
        session._myanmar_asr = _FakeEngine("peer_asr")
        session._translator = _FakeEngine("translator")
        session._loaded_scenario = UsageScenario.LISTEN_ONLY
        return session.compute_execution_plan()

    def _boom_audio() -> None:
        raise OSError("WASAPI loopback unavailable")

    monkeypatch.setattr(session, "load_models", _fake_load_models)
    monkeypatch.setattr(session, "_open_audio_streams", _boom_audio)

    with pytest.raises(OSError, match="WASAPI loopback unavailable"):
        session.start(with_audio_io=True)

    assert "peer_asr" in closed_engines
    assert "translator" in closed_engines
    assert session._myanmar_asr is None
    assert session._translator is None
    assert session.state == PipelineState.ERROR
    assert session.is_running is False


def test_load_models_preflight_fails_fast_with_zero_gpu_engines_loaded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing required TTS model fails fast in preflight BEFORE constructing ASR or MT."""
    import call_translator.pipeline.session as sess_mod
    from call_translator.core.types import UsageScenario

    def _must_not_construct(*_args, **_kwargs):
        raise AssertionError("Engine constructor MUST NOT be called when preflight fails!")

    monkeypatch.setattr(sess_mod, "has_gpu_accelerator", lambda: True)
    monkeypatch.setattr(sess_mod, "can_use_qwen3_asr", lambda: True)
    monkeypatch.setattr(sess_mod, "can_use_hy_mt2", lambda **_kw: True)
    monkeypatch.setattr(sess_mod, "can_use_f5_onnx", lambda: False)
    monkeypatch.setattr(sess_mod, "can_use_mms_onnx", lambda *_a, **_kw: False)
    monkeypatch.setattr(sess_mod, "Qwen3ASREngine", _must_not_construct)
    monkeypatch.setattr(sess_mod, "HyMT2Translator", _must_not_construct)
    monkeypatch.setattr(sess_mod, "MyanmarTTSEngine", _must_not_construct)

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.SPEAK_ONLY,
        quality_tier="ultra",
        glossary_path=str(tmp_path / "glossary.json"),
    )
    session = TranslationSession(config=cfg, glossary=GlossaryStore())
    plan = session.compute_execution_plan(available_vram_mib=6000)

    preflight = session.check_plan_models_ready(plan)
    assert preflight.ok is False
    assert "f5_myanmar_onnx" in preflight.missing_keys
    assert preflight.use_my_mms_fallback is False

    with pytest.raises(FileNotFoundError, match="未加载任何 GPU 模型"):
        session.load_models(available_vram_mib=6000)

    assert session._chinese_asr is None
    assert session._translator is None
    assert session._tts is None


def test_myanmar_f5_missing_gracefully_falls_back_to_cached_mms_onnx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When F5-Myanmar ONNX is missing but MMS-Myanmar ONNX is cached, speak_only falls back cleanly."""
    import call_translator.pipeline.session as sess_mod
    from call_translator.core.types import UsageScenario

    tts_init_kwargs: list[dict] = []
    diags: list[tuple[str, str]] = []

    class _StubASR:
        def __init__(self, **_kwargs) -> None:
            pass

        def close(self) -> None:
            pass

    class _StubMT:
        def __init__(self, **_kwargs) -> None:
            self.n_gpu_layers = 99

        def close(self) -> None:
            pass

    class _StubMyanmarTTS:
        def __init__(self, **kwargs) -> None:
            tts_init_kwargs.append(dict(kwargs))

        def close(self) -> None:
            pass

    monkeypatch.setattr(sess_mod, "has_gpu_accelerator", lambda: True)
    monkeypatch.setattr(sess_mod, "can_use_qwen3_asr", lambda: True)
    monkeypatch.setattr(sess_mod, "can_use_hy_mt2", lambda **_kw: True)
    monkeypatch.setattr(sess_mod, "can_use_f5_onnx", lambda: False)
    monkeypatch.setattr(sess_mod, "can_use_mms_onnx", lambda *_a, **_kw: True)
    monkeypatch.setattr(sess_mod, "Qwen3ASREngine", _StubASR)
    monkeypatch.setattr(sess_mod, "HyMT2Translator", _StubMT)
    monkeypatch.setattr(sess_mod, "MyanmarTTSEngine", _StubMyanmarTTS)

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.SPEAK_ONLY,
        quality_tier="ultra",
        glossary_path=str(tmp_path / "glossary.json"),
    )
    session = TranslationSession(
        config=cfg,
        glossary=GlossaryStore(),
        on_diagnostic=lambda tag, msg: diags.append((tag, msg)),
    )
    plan = session.compute_execution_plan(available_vram_mib=6000)

    preflight = session.check_plan_models_ready(plan)
    assert preflight.ok is True
    assert preflight.use_my_mms_fallback is True
    assert any("MMS" in notice for notice in preflight.fallback_notices_zh)

    session.load_models(available_vram_mib=6000)
    try:
        assert len(tts_init_kwargs) == 1
        assert tts_init_kwargs[0]["backend"] == "mms"
        assert tts_init_kwargs[0]["device"] == "cpu"
        assert any(tag == "tts_fallback" and "MMS" in msg for tag, msg in diags)
    finally:
        session.unload_models()


def test_main_window_auto_download_on_start_cancel_error_and_vram_recovery(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """MainWindow auto-downloads missing models on Start -> auto-starts, handles cancel/error calmly, recovers VRAM."""
    import call_translator.core.model_paths as mp_mod
    import call_translator.core.vram as vram_mod
    import call_translator.ui.main_window as mw_mod
    from call_translator.core.model_paths import DownloadCancelledError, DownloadProgress
    from call_translator.core.types import UsageScenario
    from call_translator.core.vram import GpuVramInfo
    from call_translator.pipeline.session import PlanModelPreflight

    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(tmp_path / "data_preflight_ui"))
    bootstrap_portable_env(ensure_dirs=True)

    probe_calls: list[bool] = []
    healthy_gpu = GpuVramInfo(
        gpu_name="NVIDIA GeForce RTX 4060 Laptop GPU",
        total_mib=8188,
        free_mib=6345,
        used_mib=1843,
        reserved_headroom_mib=384,
        safe_budget_mib=5961,
        has_gpu=True,
        backend="nvidia-smi",
    )

    def _fake_probe(*, force_refresh: bool = False, **_kw) -> GpuVramInfo:
        probe_calls.append(bool(force_refresh))
        return healthy_gpu

    monkeypatch.setattr(vram_mod, "probe_gpu_vram", _fake_probe)
    monkeypatch.setattr(mw_mod, "probe_gpu_vram", _fake_probe)

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.SPEAK_ONLY,
        quality_tier="auto",
        glossary_path=str(tmp_path / "data_preflight_ui" / "my.json"),
    )
    session = TranslationSession(config=cfg, glossary=GlossaryStore.for_language("my"))
    win = MainWindow(session=session)
    try:
        win.show()
        _pump_events(qt_app, 0.08)

        start_calls: list[dict] = []
        error_boxes: list[tuple[str, str, str]] = []

        def _fake_start(*args, **kwargs) -> None:
            start_calls.append({"args": args, "kwargs": kwargs})
            session._running = True
            session._state = PipelineState.RUNNING

        def _fake_msg_exec(msg_box: QMessageBox) -> int:
            error_boxes.append((msg_box.windowTitle(), msg_box.text(), msg_box.detailedText()))
            return 0

        monkeypatch.setattr(session, "start", _fake_start)
        monkeypatch.setattr(QMessageBox, "exec", _fake_msg_exec)
        monkeypatch.setattr(
            session,
            "check_plan_models_ready",
            lambda *_a, **_kw: PlanModelPreflight(
                missing_keys=("omniasr_ctc_1b_v2_gguf",),
                missing_names_zh=("OmniASR-CTC-1B 多语种语音识别",),
            ),
        )

        # Flow A: Missing model -> AutoDownloadProgressDialog downloads with live speed/ETA -> auto-continues into session.start()!
        def _fake_batch_ok(keys, *, progress_cb=None, **_kw):
            assert list(keys) == ["omniasr_ctc_1b_v2_gguf"]
            if progress_cb is not None:
                progress_cb(
                    DownloadProgress(
                        model_key="omniasr_ctc_1b_v2_gguf",
                        model_name_zh="OmniASR-CTC-1B 多语种语音识别",
                        file_name="omniasr-ctc-1b-v2-q4_k.gguf",
                        item_index=1,
                        item_total=1,
                        downloaded_bytes=256 * 1024 * 1024,
                        total_bytes=659 * 1024 * 1024,
                        speed_bps=18.4 * 1024 * 1024,
                        eta_s=22.0,
                        percent=38.8,
                        status_zh="正在下载 OmniASR-CTC-1B...",
                    )
                )
                progress_cb(
                    DownloadProgress(
                        model_key="omniasr_ctc_1b_v2_gguf",
                        model_name_zh="OmniASR-CTC-1B 多语种语音识别",
                        file_name="omniasr-ctc-1b-v2-q4_k.gguf",
                        item_index=1,
                        item_total=1,
                        downloaded_bytes=659 * 1024 * 1024,
                        total_bytes=659 * 1024 * 1024,
                        speed_bps=20.0 * 1024 * 1024,
                        eta_s=0.0,
                        percent=100.0,
                        status_zh="已完成",
                    )
                )
            return []

        monkeypatch.setattr(mp_mod, "download_models_batch", _fake_batch_ok)
        win.btn_start_stop.click()
        assert _wait_until(qt_app, lambda: len(start_calls) == 1 and not win._is_starting, timeout_s=4.0)
        assert error_boxes == []

        # Reset session back to Idle for Flow B & Flow C
        session._running = False
        session._state = PipelineState.IDLE
        win._active_run_plan = None
        win._is_starting = False
        win._set_busy(False)
        start_calls.clear()

        # Flow B: User cancels download -> calm Idle ("已取消模型下载"), ZERO error popup, session.start() NOT called
        def _fake_batch_cancel(*_a, **_kw):
            raise DownloadCancelledError("已取消下载")

        monkeypatch.setattr(mp_mod, "download_models_batch", _fake_batch_cancel)
        win.btn_start_stop.click()
        _pump_events(qt_app, 0.12)
        assert start_calls == []
        assert error_boxes == []
        assert "取消" in win.lbl_status_msg.text()
        assert session.is_running is False

        # Flow C: Download fails with network error -> friendly Chinese dialog with tech details tucked away
        def _fake_batch_net_err(*_a, **_kw):
            raise ConnectionError("HTTPSConnectionPool(host='huggingface.co'): Read timed out")

        monkeypatch.setattr(mp_mod, "download_models_batch", _fake_batch_net_err)
        win.btn_start_stop.click()
        _pump_events(qt_app, 0.12)
        assert start_calls == []
        assert len(error_boxes) == 1
        _title, friendly_txt, detail_txt = error_boxes[0]
        assert "网络" in friendly_txt
        assert "HTTPSConnectionPool" not in friendly_txt
        assert "HTTPSConnectionPool" in detail_txt

        # Flow D: tts_fallback diagnostic updates status bar and adds notice card
        win._on_diagnostic_received("tts_fallback", "未下载 F5 拟真音色，已自动使用已缓存的 MMS 语音合成")
        _pump_events(qt_app, 0.05)
        assert "MMS 语音合成" in win.lbl_status_msg.text()
        assert win._feed_inner.findChild(object, "card_notice") is not None

        # Flow E: Post-failure async action recovery unlocks controls and refreshes VRAM
        probe_calls.clear()
        win._is_starting = True
        win._active_run_plan = session.compute_execution_plan(available_vram_mib=6000)
        win._on_async_action_failed("start", "RuntimeError: VK_ERROR_OUT_OF_DEVICE_MEMORY")
        assert _wait_until(qt_app, lambda: any(probe_calls), timeout_s=2.5)
        assert win._is_starting is False
        assert win._active_run_plan is None
        assert win.combo_tier.isEnabled() is True
        assert win.combo_mode.isEnabled() is True
        assert len(error_boxes) == 2
        assert "显存不足" in error_boxes[-1][1]
        assert "VK_ERROR_OUT_OF_DEVICE_MEMORY" in error_boxes[-1][2]
    finally:
        win.close()
        _pump_events(qt_app, 0.05)


def test_user_friendly_error_messages_and_auto_download_dialog_ui(qt_app: QApplication) -> None:
    """format_user_friendly_error_zh translates all technical errors cleanly & AutoDownloadProgressDialog renders live telemetry."""
    import errno
    from call_translator.core.model_paths import DownloadCancelledError, DownloadProgress
    from call_translator.ui.download_dialog import AutoDownloadProgressDialog
    from call_translator.ui.error_messages import build_friendly_error_box, format_user_friendly_error_zh

    cases = [
        (ConnectionError("Max retries exceeded with url: /resolve/main"), "网络"),
        (OSError(errno.ENOSPC, "No space left on device"), "磁盘剩余空间不足"),
        (OSError("[WinError 112] There is not enough space on the disk"), "磁盘剩余空间不足"),
        (PermissionError("[WinError 5] Access is denied"), "写入权限"),
        (RuntimeError("PortAudioError: Error opening InputStream WASAPI loopback"), "音频"),
        (RuntimeError("CUDA out of memory / VK_ERROR_OUT_OF_DEVICE_MEMORY"), "显存不足"),
        (FileNotFoundError("Missing model file: omniasr-ctc-1b-v2-q4_k.gguf"), "模型"),
        (DownloadCancelledError("cancelled by user"), "已取消"),
    ]
    for exc, expected_zh in cases:
        friendly, detail = format_user_friendly_error_zh(exc, action_zh="start")
        assert expected_zh in friendly, f"Expected {expected_zh!r} in {friendly!r}"
        assert detail, "Technical details must be preserved for collapsible section"
        assert "Traceback" not in friendly

    box = build_friendly_error_box(
        None,
        "启动失败",
        ConnectionError("getaddrinfo failed for huggingface.co"),
        action_zh="start",
    )
    assert "网络" in box.text()
    assert "getaddrinfo" not in box.text()
    assert "getaddrinfo" in box.detailedText()

    # Verify AutoDownloadProgressDialog renders live MB/s, downloaded/total MB, ETA, and progress bar
    dlg = AutoDownloadProgressDialog(
        ["omniasr_ctc_1b_v2_gguf", "hy_mt3_7b_iq3_gguf"],
        missing_names_zh=["OmniASR-CTC-1B", "Hy-MT3-7B"],
        scenario_label="仅译对方说话",
        auto_start=False,
    )
    try:
        dlg.apply_progress(
            DownloadProgress(
                model_key="omniasr_ctc_1b_v2_gguf",
                model_name_zh="OmniASR-CTC-1B",
                file_name="omniasr-ctc-1b-v2-q4_k.gguf",
                item_index=1,
                item_total=2,
                downloaded_bytes=int(245.2 * 1024 * 1024),
                total_bytes=int(659.0 * 1024 * 1024),
                speed_bps=18.4 * 1024 * 1024,
                eta_s=22.0,
                percent=37.2,
                status_zh="正在下载 OmniASR-CTC-1B...",
            )
        )
        assert "(1/2)" in dlg.lbl_current_model.text()
        assert "OmniASR-CTC-1B" in dlg.lbl_current_model.text()
        assert "omniasr-ctc-1b-v2-q4_k.gguf" in dlg.lbl_current_file.text()
        assert "18.4 MB/s" in dlg.lbl_speed.text()
        assert "245.2 MB" in dlg.lbl_size.text() and "659.0 MB" in dlg.lbl_size.text()
        assert "剩余约 22 秒" in dlg.lbl_eta.text()
        assert dlg.progress_bar.value() == 372
        assert "37.2%" in dlg.progress_bar.format()

        # Cancel button sets cancel_event
        assert dlg.cancel_event.is_set() is False
        dlg.btn_cancel.click()
        assert dlg.cancel_event.is_set() is True
    finally:
        dlg.close()


def test_v047_resplit_insert_after_ordering_badges_and_scroll_anchor(
    qt_app: QApplication, tmp_path: Path
) -> None:
    """v0.4.7: [u_1, u_2] replaced by [new_1, new_2] while u_3 exists preserves exact [new_1, new_2, u_3] order & scroll anchor."""
    from types import SimpleNamespace
    from call_translator.core.types import Direction, SubtitleRecord, UsageScenario, UtteranceEvent

    def _make_rec(
        uid: str,
        src: str,
        tgt: str,
        *,
        replaces_ids: tuple[str, ...] = (),
        insert_after_id: str = "",
        is_refined: bool = False,
    ):
        try:
            return SubtitleRecord(
                utterance_id=uid,
                direction=Direction.DIR_B_MY_TO_ZH,
                speaker="Caller",
                source_text=src,
                translated_text=tgt,
                timestamp=time.time(),
                duration_ms=1200.0,
                e2e_ms=180.0,
                src_lang="my",
                tgt_lang="zh",
                replaces_ids=replaces_ids,
                insert_after_id=insert_after_id,
                is_refined=is_refined,
            )
        except TypeError:
            return SimpleNamespace(
                utterance_id=uid,
                direction=Direction.DIR_B_MY_TO_ZH,
                speaker="Caller",
                source_text=src,
                translated_text=tgt,
                back_translation="",
                timestamp=time.time(),
                duration_ms=1200.0,
                e2e_ms=180.0,
                src_lang="my",
                tgt_lang="zh",
                replaces_ids=replaces_ids,
                insert_after_id=insert_after_id,
                is_refined=is_refined,
            )

    def _make_ev(
        uid: str,
        src: str,
        tgt: str,
        *,
        replaces_ids: tuple[str, ...] = (),
        insert_after_id: str = "",
        is_refined: bool = False,
        mt_ms: float = 320.0,
    ):
        try:
            return UtteranceEvent(
                utterance_id=uid,
                direction=Direction.DIR_B_MY_TO_ZH,
                src_text=src,
                tgt_text=tgt,
                mt_ms=mt_ms,
                e2e_ms=mt_ms,
                status="refined" if is_refined else "completed",
                src_lang="my",
                tgt_lang="zh",
                replaces_ids=replaces_ids,
                insert_after_id=insert_after_id,
                is_refined=is_refined,
            )
        except TypeError:
            return SimpleNamespace(
                utterance_id=uid,
                direction=Direction.DIR_B_MY_TO_ZH,
                src_text=src,
                tgt_text=tgt,
                glossary_hits=[],
                vad_ms=0.0,
                asr_ms=0.0,
                mt_ms=mt_ms,
                tts_ms=0.0,
                e2e_ms=mt_ms,
                is_echo_dropped=False,
                status="refined" if is_refined else "completed",
                src_lang="my",
                tgt_lang="zh",
                replaces_ids=replaces_ids,
                insert_after_id=insert_after_id,
                is_refined=is_refined,
            )

    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        quality_tier="auto",
        glossary_path=str(tmp_path / "g_v047.json"),
    )
    session = TranslationSession(config=cfg, glossary=GlossaryStore())
    win = MainWindow(session=session)
    try:
        win.resize(1240, 760)
        win.show()
        win._overlay.resize(720, 220)
        win._overlay.show()
        _pump_events(qt_app, 0.06)
        if hasattr(win, "_idle_vram_timer"):
            win._idle_vram_timer.stop()

        # 1. Emit initial live turns u_1, u_2, and a newer u_3 ALREADY rendered below
        for uid, txt in (("u_1", "第一句半截"), ("u_2", "接上第二句开头"), ("u_3", "第三句最新实时字幕")):
            win._on_subtitle_received(_make_rec(uid, f"my:{uid}", txt))
        _pump_events(qt_app, 0.04)

        # 2. Replace [u_1, u_2] with 2 re-split refined cards [new_1, new_2] while u_3 stays below!
        rec_new_1 = _make_rec(
            "new_1",
            "my:s1",
            "第一句完整精修表达。",
            replaces_ids=("u_1", "u_2"),
            is_refined=True,
        )
        rec_new_2 = _make_rec(
            "new_2",
            "my:s2",
            "第二句独立完整精修表达。",
            insert_after_id="new_1",
            is_refined=True,
        )
        win._on_subtitle_received(rec_new_1)
        win._on_utterance_received(
            _make_ev("new_1", "my:s1", "第一句完整精修表达。", replaces_ids=("u_1", "u_2"), is_refined=True)
        )
        win._on_subtitle_received(rec_new_2)
        win._on_utterance_received(
            _make_ev("new_2", "my:s2", "第二句独立完整精修表达。", insert_after_id="new_1", is_refined=True)
        )
        _pump_events(qt_app, 0.05)

        # Verify exact visual card order in MainWindow._feed_layout == [new_1, new_2, u_3]
        mw_ids = [
            str(win._feed_layout.itemAt(i).widget().property("utterance_id"))
            for i in range(win._feed_layout.count())
            if win._feed_layout.itemAt(i).widget() is not None
            and win._feed_layout.itemAt(i).widget().property("utterance_id")
        ]
        assert mw_ids == ["new_1", "new_2", "u_3"], f"Unexpected MainWindow order: {mw_ids}"

        # Verify refined meta badges (no misleading '合并 2 句' on re-split cards)
        meta_1 = win._utterance_card_meta["new_1"].text()
        meta_2 = win._utterance_card_meta["new_2"].text()
        assert "智能精修（优化 2 句）" in meta_1 and "合并 2 句" not in meta_1, meta_1
        assert "智能重分精修" in meta_2 and "合并" not in meta_2, meta_2

        # Verify exact visual row order in SubtitleOverlay._rows AND _stream_layout == [new_1, new_2, u_3]
        ov_row_ids = [r.utterance_id for r in win._overlay._rows]
        assert ov_row_ids == ["new_1", "new_2", "u_3"], f"Unexpected overlay row order: {ov_row_ids}"
        ov_layout_ids = [
            win._overlay._stream_layout.itemAt(i).widget().utterance_id
            for i in range(win._overlay._stream_layout.count())
            if hasattr(win._overlay._stream_layout.itemAt(i).widget(), "utterance_id")
        ]
        assert ov_layout_ids == ["new_1", "new_2", "u_3"], f"Unexpected overlay layout order: {ov_layout_ids}"

        # 3. Scroll stability: add enough cards to make feed & overlay scrollable, scroll UP, then re-split below
        for k in range(4, 22):
            win._on_subtitle_received(_make_rec(f"u_{k}", f"my:u_{k} " * 4, f"第 {k} 句实时字幕内容用于测试滚动锚定。"))

        sb_mw = win.feed_scroll.verticalScrollBar()
        sb_ov = win._overlay._scroll.verticalScrollBar()
        assert _wait_until(qt_app, lambda: sb_mw.maximum() > 60 and sb_ov.maximum() > 40, timeout_s=3.0), (
            f"Scrollbars did not expand: mw={sb_mw.maximum()}, ov={sb_ov.maximum()}"
        )
        sb_mw.setValue(12)
        sb_ov.setValue(10)
        _pump_events(qt_app, 0.05)

        win._on_subtitle_received(
            _make_rec("new_tail_1", "my:t1", "精修前句。", replaces_ids=("u_15", "u_16"), is_refined=True)
        )
        win._on_subtitle_received(
            _make_rec("new_tail_2", "my:t2", "精修后句。", insert_after_id="new_tail_1", is_refined=True)
        )
        _pump_events(qt_app, 0.12)

        assert sb_mw.value() < sb_mw.maximum() - 30, f"MainWindow yanked scroll to bottom: {sb_mw.value()}/{sb_mw.maximum()}"
        assert sb_ov.value() < sb_ov.maximum() - 20, f"Overlay yanked scroll to bottom: {sb_ov.value()}/{sb_ov.maximum()}"
    finally:
        win._overlay.close()
        win.close()
        _pump_events(qt_app, 0.05)
