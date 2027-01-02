"""v0.4.5 QA regression tests: relaxed 9s/12.5s VAD + 320ms preroll, gentle_low_rms_gain,
Pass-2 completeness guard, HTTP 400 safe-split fallback, idle-queue Pass-2 & atomic UI/overlay/export merge.
"""

from __future__ import annotations

import time
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from call_translator.audio.vad import TwoStageSileroVAD, gentle_low_rms_gain
from call_translator.core.config import AppConfig, load_config, save_config
from call_translator.core.portable import bootstrap_portable_env
from call_translator.core.types import Direction, SpeechSegment, SubtitleRecord, UsageScenario, UtteranceEvent
from call_translator.engines.translator import HyMT2Translator, check_refinement_completeness
from call_translator.languages.planner import plan_scenario
from call_translator.languages.registry import get_language_pack, list_language_packs
from call_translator.pipeline.session import TranslationSession, _DirBTask
from call_translator.text.glossary import GlossaryStore
from call_translator.ui.main_window import MainWindow
from call_translator.ui.theme import apply_studio_theme


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication(["call-translator-v045-test"])
    apply_studio_theme(app)
    return app


def _pump(app: QApplication, duration_s: float = 0.08) -> None:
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
# 1. Relaxed 9s/12.5s VAD Profiles + 320ms Preroll + -c 2048 Planner Check
# ---------------------------------------------------------------------------


def test_all_28_packs_relaxed_vad_profiles_320ms_preroll_and_ctx_2048() -> None:
    packs = list_language_packs()
    assert len(packs) == 63
    for p in packs:
        vp = p.vad_profile
        assert 8.5 <= vp.soft_max_s <= 9.5, f"{p.code}: unexpected soft_max_s={vp.soft_max_s}"
        assert 12.0 <= vp.hard_max_s <= 13.0, f"{p.code}: unexpected hard_max_s={vp.hard_max_s}"
        if p.code != "zh":
            plan = plan_scenario(p.code, UsageScenario.LISTEN_ONLY, available_vram_mib=6000)
            assert plan.selected_recipe.mt.ctx_size == 2048, f"{p.code}: expected ctx_size=2048"

    vad_default = TwoStageSileroVAD()
    assert vad_default.preroll_frames == 10  # 10 * 32ms = 320ms

    vad_my = TwoStageSileroVAD.from_profile(get_language_pack("my").vad_profile, preset="auto_adaptive")
    assert vad_my.preroll_frames == 10
    assert vad_my.max_utterance_ms == 12500.0
    assert vad_my.telemetry["effective_soft_max_ms"] >= 8000.0


# ---------------------------------------------------------------------------
# 2. Pure-NumPy gentle_low_rms_gain (0 VRAM, quiet speech boost, normal untouched)
# ---------------------------------------------------------------------------


def test_gentle_low_rms_gain_boosts_quiet_speech_and_leaves_normal_or_silence_untouched() -> None:
    rng = np.random.default_rng(7)
    base = rng.standard_normal(16000).astype(np.float32)
    base = base / max(1e-6, float(np.sqrt(np.mean(base ** 2))))

    # 1. Silence (rms <= 0.0005) untouched
    silence = base * 0.0002
    out_sil = gentle_low_rms_gain(silence)
    assert np.allclose(out_sil, silence)

    # 2. Normal volume (rms >= 0.015) untouched
    normal = np.clip(base * 0.05, -0.8, 0.8)
    out_norm = gentle_low_rms_gain(normal)
    assert np.allclose(out_norm, normal)

    # 3. Quiet speech (0.0005 < rms < 0.015) boosted safely with peak <= 0.85
    quiet = np.clip(base * 0.006, -0.5, 0.5)
    quiet[100] = 0.45  # transient spike to verify soft ceiling
    out_quiet = gentle_low_rms_gain(quiet)
    rms_in = float(np.sqrt(np.mean(quiet ** 2)))
    rms_out = float(np.sqrt(np.mean(out_quiet ** 2)))
    assert rms_out > rms_in * 1.8
    assert float(np.max(np.abs(out_quiet))) <= 0.85 + 1e-5


# ---------------------------------------------------------------------------
# 3. Pass-2 Completeness Guard & HTTP 400 Context-Overflow Safe-Split Fallback
# ---------------------------------------------------------------------------


def test_check_refinement_completeness_guard_rejects_omissions_digits_and_glossary() -> None:
    # Reject empty
    ok, reason = check_refinement_completeness(["请关上门祈祷。"], "")
    assert ok is False and reason

    # Reject < 65% char ratio when sum_len >= 16 (summarization / dropped sentence)
    p1 = ["圣诞节最大的祝福就是迎接主再来。", "如果你想获得这份祝福，请留言阿玛加入免费学习小组。"]
    ok_short, reason_short = check_refinement_completeness(p1, "圣诞快乐，请留言。")
    assert ok_short is False and reason_short

    # Reject dropped digits
    ok_num, reason_num = check_refinement_completeness(
        ["请确认这批货的清关费是 3500 美元。", "明天下午 2 点发货。"],
        "请确认这批货的清关费，明天下午发货。",
    )
    assert ok_num is False and reason_num

    # Reject dropped matched glossary target term
    ok_glos, reason_glos = check_refinement_completeness(
        ["请把清关费打到仰光账户。", "确认收到后立刻安排发货。"],
        "请把费用打到账户，确认收到后立刻安排发货。",
        glossary_terms=["清关费", "仰光"],
    )
    assert ok_glos is False and reason_glos

    # Accept complete faithful refinement preserving digits & glossary terms
    ok_good, reason_good = check_refinement_completeness(
        ["请确认清关费 3500 美元。", "打到仰光账户后明天 2 点发货。"],
        "请确认清关费为 3500 美元，款项打到仰光账户后将于明天 2 点安排发货。",
        glossary_terms=["清关费", "仰光"],
    )
    assert ok_good is True and reason_good == "ok"


def test_translator_http_400_context_overflow_safe_split_fallback() -> None:
    """Simulated HTTP 400 context overflow splits safely in translate() and falls back in translate_dual_asr()."""
    tr = HyMT2Translator.__new__(HyMT2Translator)
    tr._disable_thinking = True
    tr._closed = False
    tr._lock = __import__("threading").Lock()

    calls: list[str] = []

    def _fake_call(prompt: str, max_tokens: int = 256, *, system_prompt: str | None = None, repeat_penalty: float = 1.05) -> str:
        del max_tokens, system_prompt, repeat_penalty
        calls.append(prompt)
        if len(prompt) > 190:
            raise urllib.error.HTTPError("http://127.0.0.1:8080/v1/chat/completions", 400, "context size exceeded", {}, None)
        return "分片译文"

    tr._call = _fake_call  # type: ignore[method-assign]

    long_en = "This is a very long first sentence about international shipping schedules. " * 4
    res = tr.translate(long_en, "en", "zh")
    assert "分片译文" in res.tgt_text
    assert len(calls) >= 3  # initial overflow + split halves

    calls.clear()
    dual_res = tr.translate_dual_asr(long_en, long_en, src_lang="en", tgt_lang="zh")
    assert "分片译文" in dual_res.tgt_text
    assert len(calls) >= 2


# ---------------------------------------------------------------------------
# 4. Smart Scenario Defaults + Config Persistence
# ---------------------------------------------------------------------------


def test_context_refine_scenario_defaults_and_config_persistence(tmp_path: Path) -> None:
    # Smart default (None): ON in listen_only, OFF in bidirectional, OFF in speak_only
    assert AppConfig(usage_scenario=UsageScenario.LISTEN_ONLY).effective_context_refine_enabled() is True
    assert AppConfig(usage_scenario=UsageScenario.BIDIRECTIONAL).effective_context_refine_enabled() is False
    assert AppConfig(usage_scenario=UsageScenario.SPEAK_ONLY).effective_context_refine_enabled() is False

    # Explicit overrides respected in listen_only / bidirectional, always False in speak_only
    assert AppConfig(usage_scenario=UsageScenario.LISTEN_ONLY, context_refine_enabled=False).effective_context_refine_enabled() is False
    assert AppConfig(usage_scenario=UsageScenario.BIDIRECTIONAL, context_refine_enabled=True).effective_context_refine_enabled() is True
    assert AppConfig(usage_scenario=UsageScenario.SPEAK_ONLY, context_refine_enabled=True).effective_context_refine_enabled() is False

    # JSON persistence round-trip for None / True / False
    for val in (None, True, False):
        p = tmp_path / f"cfg_{val}.json"
        save_config(AppConfig(usage_scenario=UsageScenario.LISTEN_ONLY, context_refine_enabled=val), p)
        loaded = load_config(p)
        assert loaded.context_refine_enabled is val


# ---------------------------------------------------------------------------
# 5. Idle-Queue Pass-2 Refinement + Atomic MainWindow / Overlay / Export Merge
# ---------------------------------------------------------------------------


class _StubSeqASR:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self._idx = 0

    def transcribe(self, _pcm: np.ndarray, language: str = "my"):
        del language
        t = self._texts[self._idx] if self._idx < len(self._texts) else ""
        self._idx += 1
        return SimpleNamespace(text=t, merged_text=t, latency_ms=8.0)

    def close(self) -> None:
        pass


class _StubRefineMT:
    def __init__(self) -> None:
        self.refine_calls: list[tuple[list[str], list[str]]] = []

    def translate(self, text: str, src_lang: str, tgt_lang: str, **_kw):
        del src_lang, tgt_lang
        mapping = {
            "seg_one": "圣诞节最大的祝福就是",
            "seg_two": "主再来之后就能领受拯救。",
        }
        return SimpleNamespace(src_text=text, tgt_text=mapping.get(text, text), en_pivot="", glossary_hits=[], latency_ms=5.0)

    def translate_context_refine(
        self,
        group_a: list[str],
        group_b: list[str],
        pass1_outputs: list[str],
        src_lang: str,
        tgt_lang: str,
        glossary=None,
        *,
        mt_rules=None,
        post_rule_fn=None,
    ):
        del group_b, src_lang, tgt_lang, glossary, mt_rules, post_rule_fn
        self.refine_calls.append((list(group_a), list(pass1_outputs)))
        refined = "圣诞最大的恩典，就是能够迎接主的再来并领受拯救。"
        return (
            SimpleNamespace(src_text=" ".join(group_a), tgt_text=refined, en_pivot="", glossary_hits=[], latency_ms=12.0),
            True,
            "ok",
        )

    def close(self) -> None:
        pass


def test_idle_pass2_refinement_and_atomic_ui_overlay_export_merge(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(tmp_path / "data_v045_ui"))
    bootstrap_portable_env(ensure_dirs=True)

    mt = _StubRefineMT()
    asr = _StubSeqASR(["seg_one", "seg_two"])
    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        context_refine_enabled=None,
        glossary_path=str(tmp_path / "data_v045_ui" / "my.json"),
    )
    emitted: list[UtteranceEvent] = []
    session = TranslationSession(
        config=cfg,
        glossary=GlossaryStore(),
        myanmar_asr=asr,
        translator=mt,
        on_utterance=emitted.append,
    )
    win = MainWindow(session=session)
    # Chain our recorder on top of MainWindow's bridge callback
    orig_on_utt = session.on_utterance

    def _chained_on_utt(ev: UtteranceEvent) -> None:
        emitted.append(ev)
        if orig_on_utt is not None:
            orig_on_utt(ev)

    session.on_utterance = _chained_on_utt

    try:
        win.show()
        _pump(qt_app, 0.08)

        # 1. Smart scenario default checkbox sync
        assert win.chk_context_refine.isEnabled() is True
        assert win.chk_context_refine.isChecked() is True

        # Switch to bidirectional -> auto-unchecked; speak_only -> disabled
        bi_idx = win.combo_mode.findData(UsageScenario.BIDIRECTIONAL.value)
        win.combo_mode.setCurrentIndex(bi_idx)
        _pump(qt_app, 0.04)
        assert win.chk_context_refine.isChecked() is False

        sp_idx = win.combo_mode.findData(UsageScenario.SPEAK_ONLY.value)
        win.combo_mode.setCurrentIndex(sp_idx)
        _pump(qt_app, 0.04)
        assert win.chk_context_refine.isEnabled() is False

        lo_idx = win.combo_mode.findData(UsageScenario.LISTEN_ONLY.value)
        win.combo_mode.setCurrentIndex(lo_idx)
        _pump(qt_app, 0.04)
        assert win.chk_context_refine.isEnabled() is True
        assert win.chk_context_refine.isChecked() is True

        # 2. Emit two consecutive Pass-1 turns -> idle Pass-2 fires -> atomic merge in session, MainWindow & SubtitleOverlay!
        session._running = True
        session._refine_pause_s = 0.12
        for i in range(2):
            seg = SpeechSegment(
                pcm_16k=np.full(16000, 0.05, dtype=np.float32),
                duration_ms=1000.0,
                peak_rms=0.05,
                timestamp=time.time(),
            )
            session._process_dir_b_task(
                _DirBTask(utterance_id=session._next_utterance_id(), segment=seg, vad_ms=5.0, created_ts=time.perf_counter())
            )

        assert _wait_until(
            qt_app,
            lambda: any(ev.is_refined for ev in emitted)
            and len(session.get_subtitles()) == 1
            and "迎接主的再来" in win._overlay.lbl_caller_tgt.text(),
            timeout_s=3.0,
        )

        # Verify atomic replacement: 1 subtitle record (0 duplicates), 1 caller card with '已精修', clean export
        subs = session.get_subtitles()
        assert len(subs) == 1
        assert subs[0].is_refined is True
        assert "迎接主的再来" in subs[0].translated_text

        refined_ev = [e for e in emitted if e.is_refined][-1]
        assert len(refined_ev.replaces_ids) == 2

        caller_cards = win._feed_inner.findChildren(object, "card_caller")
        assert len(caller_cards) == 1, f"Expected 1 merged caller card, got {len(caller_cards)}"

        txt_path = session.export_subtitles(tmp_path / "export.txt", fmt="txt")
        exported = txt_path.read_text(encoding="utf-8")
        assert exported.count("迎接主的再来") == 1
        assert "圣诞节最大的祝福就是" not in exported
    finally:
        session._clear_refine_group()
        session._clear_peer_pending()
        session._running = False
        win.close()
        _pump(qt_app, 0.05)
