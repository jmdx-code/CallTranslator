"""Unit tests for v0.4.6 zero-VRAM narrowband phone-call ASR fix."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from call_translator.audio import is_narrowband_phone_audio
from call_translator.core.config import AppConfig
from call_translator.core.types import SpeechSegment
from call_translator.engines.crisp_asr import (
    CrispASRResult,
    CrispOmniASREngine,
    _build_crisp_env,
    _filter_wrong_script_hallucination,
)
from call_translator.engines.myanmar_asr_onnx import MyanmarASRResult
from call_translator.engines.translator import HyMT2Translator, TranslationResult
from call_translator.pipeline.session import TranslationSession, _DirBTask
from call_translator.text.glossary import GlossaryDirection, GlossaryEntry, GlossaryStore


def _make_narrowband_pcm(dur_s: float = 1.5, sr: int = 16000) -> np.ndarray:
    """Synthetic 8 kHz phone-like speech signal (energy strictly <= 3.2 kHz)."""
    t = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)
    sig = (
        0.10 * np.sin(2.0 * np.pi * 320.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 1100.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 2600.0 * t)
    )
    return sig.astype(np.float32)


def _make_wideband_pcm(dur_s: float = 1.5, sr: int = 16000) -> np.ndarray:
    """Synthetic 16 kHz wideband speech signal (low band + clear high-band harmonics 4.2-6.8 kHz)."""
    t = np.arange(int(dur_s * sr), dtype=np.float32) / float(sr)
    sig = (
        0.10 * np.sin(2.0 * np.pi * 320.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 4500.0 * t)
        + 0.015 * np.sin(2.0 * np.pi * 6200.0 * t)
    )
    return sig.astype(np.float32)


# ---------------------------------------------------------------------------
# 1. Pure-NumPy Narrowband Detector
# ---------------------------------------------------------------------------


def _make_seg(pcm: np.ndarray) -> SpeechSegment:
    dur_ms = round(len(pcm) / 16.0, 2)
    return SpeechSegment(pcm_16k=pcm, duration_ms=dur_ms, peak_rms=0.08, timestamp=0.0)


def test_is_narrowband_phone_audio_synthetic_and_guards() -> None:
    nb = _make_narrowband_pcm(2.0)
    wb = _make_wideband_pcm(2.0)

    # Warmup FFT once, then verify steady-state runtime stays lightweight (< 50ms ceiling for loaded CI runners)
    assert is_narrowband_phone_audio(nb, sample_rate=16000) is True
    t0 = time.perf_counter()
    for _ in range(5):
        assert is_narrowband_phone_audio(nb, sample_rate=16000) is True
    avg_ms = ((time.perf_counter() - t0) * 1000.0) / 5.0
    assert avg_ms < 50.0

    assert is_narrowband_phone_audio(wb, sample_rate=16000) is False

    # Silence / near-zero / constant-DC guards (AC rms < 0.003 -> False)
    assert is_narrowband_phone_audio(np.zeros(16000, dtype=np.float32)) is False
    assert is_narrowband_phone_audio(np.full(16000, 0.05, dtype=np.float32)) is False
    assert is_narrowband_phone_audio(nb * 0.005) is False

    # Short clip guard (< 1600 samples -> False)
    assert is_narrowband_phone_audio(nb[:800]) is False

    # Non-finite values handled safely
    bad = nb.copy()
    bad[10] = np.nan
    bad[20] = np.inf
    assert is_narrowband_phone_audio(bad) is True

    # Explicit 8 kHz sample rate returns True for audible speech
    assert is_narrowband_phone_audio(nb[:8000], sample_rate=8000) is True


def test_is_narrowband_phone_audio_real_segments_if_cached() -> None:
    seg_npz = Path(
        r"C:\Users\jj\.gemini\antigravity\brain\3efdd658-6738-4ba8-bf6e-e137e5d98856"
        r"\scratch\v046_mms_lab\segments.npz"
    )
    if not seg_npz.is_file():
        pytest.skip("Real lab segments.npz not present on this machine")
    npz = np.load(seg_npz)
    test2_keys = sorted(k for k in npz.files if k.startswith("test2_"))
    v1_keys = sorted(k for k in npz.files if k.startswith("v1_"))
    v2_keys = sorted(k for k in npz.files if k.startswith("v2_"))
    assert all(is_narrowband_phone_audio(npz[k]) is True for k in test2_keys)
    assert all(is_narrowband_phone_audio(npz[k]) is False for k in v1_keys)
    assert all(is_narrowband_phone_audio(npz[k]) is False for k in v2_keys)


# ---------------------------------------------------------------------------
# 2. CrispASR Script Filter, Hallucination Signal & F16 Scoping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lang_code",
    ["my", "th", "ja", "ko", "ru", "uk", "ar", "fa", "he", "hi", "bn", "ur", "ta"],
)
def test_filter_wrong_script_blocks_wolof_and_pure_latin_for_non_latin_langs(lang_code: str) -> None:
    assert _filter_wrong_script_hallucination("senegal ñi esate sutaasjla", lang_code) == ""
    assert _filter_wrong_script_hallucination("tinnosaparinamanase menetinosapea", lang_code) == ""
    assert _filter_wrong_script_hallucination("sjla", lang_code) == ""


def test_filter_wrong_script_preserves_mixed_loanwords_and_blocks_foreign_scripts() -> None:
    # Valid target-script sentences with English loanwords/brands/numbers MUST pass untouched
    assert _filter_wrong_script_hallucination("Facebook ကိုဖွင့်ပါ", "my") == "Facebook ကိုဖွင့်ပါ"
    assert _filter_wrong_script_hallucination("OK ပါ", "my") == "OK ပါ"
    assert _filter_wrong_script_hallucination("iPhone 16 ဝယ်မယ်", "my") == "iPhone 16 ဝယ်မယ်"
    assert _filter_wrong_script_hallucination("Zoom で会議します", "ja") == "Zoom で会議します"
    assert _filter_wrong_script_hallucination("API 테스트 완료", "ko") == "API 테스트 완료"

    # Foreign non-Latin scripts on Burmese remain blocked
    assert _filter_wrong_script_hallucination("ຊີລາ ງແສວປສວນນ ຊີລາ", "my") == ""
    assert _filter_wrong_script_hallucination("चाह चा", "my") == ""

    # Latin target languages remain preserved
    assert _filter_wrong_script_hallucination("hello world", "en") == "hello world"
    assert _filter_wrong_script_hallucination("bonjour ça va", "fr") == "bonjour ça va"
    assert _filter_wrong_script_hallucination("xin chào", "vi") == "xin chào"


def test_build_crisp_env_scopes_vulkan_f16_disable_to_ctc_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GGML_VK_DISABLE_F16", "1")
    env_ctc = _build_crisp_env(tmp_path, is_ctc=True)
    assert env_ctc.get("GGML_VK_DISABLE_F16") == "1"
    assert env_ctc.get("HF_HUB_OFFLINE") == "1"

    env_llm = _build_crisp_env(tmp_path, is_ctc=False)
    assert "GGML_VK_DISABLE_F16" not in env_llm
    assert env_llm.get("HF_HUB_OFFLINE") == "1"


def test_crisp_engine_sets_last_hallucination_filtered_flag(tmp_path: Path) -> None:
    eng = object.__new__(CrispOmniASREngine)
    eng.default_lang = "my"
    eng.default_lang_arg = "lang_1019"
    eng._lock = __import__("threading").Lock()
    eng._closed = False
    eng._use_server = False
    eng.last_hallucination_filtered = False

    # Case 1: Wolof hallucination gets filtered -> flag True
    eng._transcribe_via_cli_locked = MagicMock(return_value="senegal ñi esate sutaasjla")
    res1 = eng.transcribe(_make_wideband_pcm(1.0), language="my")
    assert res1.text == ""
    assert res1.hallucination_filtered is True
    assert eng.last_hallucination_filtered is True

    # Case 2: Valid Burmese -> flag reset to False
    eng._transcribe_via_cli_locked = MagicMock(return_value="ဟုတ်ကဲ့ပါ")
    res2 = eng.transcribe(_make_wideband_pcm(1.0), language="my")
    assert res2.text == "ဟုတ်ကဲ့ပါ"
    assert res2.hallucination_filtered is False
    assert eng.last_hallucination_filtered is False

    # Case 3: Genuine silence / empty ASR output -> flag False (not hallucination)
    eng._transcribe_via_cli_locked = MagicMock(return_value="")
    res3 = eng.transcribe(_make_wideband_pcm(1.0), language="my")
    assert res3.text == ""
    assert res3.hallucination_filtered is False
    assert eng.last_hallucination_filtered is False


# ---------------------------------------------------------------------------
# 3. HyMT2Translator opt-in noisy_asr_repair
# ---------------------------------------------------------------------------


def _make_stub_hymt() -> tuple[HyMT2Translator, list[str]]:
    tr = object.__new__(HyMT2Translator)
    tr._lock = __import__("threading").Lock()
    tr._closed = False
    tr._disable_thinking = True
    tr._server = MagicMock()
    captured_prompts: list[str] = []

    def fake_call(prompt: str, max_tokens: int = 256, *, system_prompt: str | None = None, repeat_penalty: float = 1.05) -> str:
        assert repeat_penalty == 1.05
        captured_prompts.append(prompt)
        return "测试译文"

    tr._call = fake_call  # type: ignore[method-assign]
    return tr, captured_prompts


def test_hymt_noisy_asr_repair_default_off_and_opt_in_p2a_prompt() -> None:
    tr, prompts = _make_stub_hymt()
    glossary = GlossaryStore()
    glossary.add_entry(GlossaryEntry(direction=GlossaryDirection.ZH_TO_MY, src_term="仰光", tgt_term="ရန်ကုန်"))

    # Default (noisy_asr_repair=False): uses standard literal prompt (0% wideband change)
    tr.translate("ရန်ကုန် ဟုတ်ကဲ့ပါ", src_lang="my", tgt_lang="zh", glossary=glossary)
    assert len(prompts) == 1
    assert "【待翻译文本】" not in prompts[0]
    assert "将以下文本翻译为中文" in prompts[0]

    # Opt-in (noisy_asr_repair=True): uses verified P2a spoken-ASR homophone-repair prompt + glossary
    tr.translate("ရန်ကုန် ဟုတ်ကဲ့ပါ", src_lang="my", tgt_lang="zh", glossary=glossary, noisy_asr_repair=True)
    assert len(prompts) == 2
    p = prompts[1]
    assert "【待翻译文本】" in p
    assert "【翻译任务】" in p
    assert "同音错字" in p
    assert "音译成不存在的人名地名" in p
    assert "ရန်ကုန် 翻译成 仰光" in p

    # Non-zh target language repair prompt
    tr.translate("ဟုတ်ကဲ့ပါ", src_lang="my", tgt_lang="en", noisy_asr_repair=True)
    assert "[Source Text]" in prompts[2]
    assert "[Translation Task]" in prompts[2]
    assert "homophone errors" in prompts[2]


def test_hymt_noisy_asr_repair_propagates_on_context_overflow_split() -> None:
    tr = object.__new__(HyMT2Translator)
    tr._lock = __import__("threading").Lock()
    tr._closed = False
    tr._disable_thinking = True
    seen: list[str] = []

    def fake_call(prompt: str, max_tokens: int = 256, *, system_prompt: str | None = None, repeat_penalty: float = 1.05) -> str:
        seen.append(prompt)
        if len(seen) == 1:
            raise RuntimeError("HTTP Error 400: exceeds the available context size")
        return "部分译文"

    tr._call = fake_call  # type: ignore[method-assign]
    long_my = "ဟုတ်ကဲ့ပါ။ " * 12
    res = tr.translate(long_my, src_lang="my", tgt_lang="zh", noisy_asr_repair=True)
    assert len(seen) == 3
    assert all("【翻译任务】" in p for p in seen)
    assert res.tgt_text == "部分译文部分译文"


# ---------------------------------------------------------------------------
# 4. Pipeline narrowband-skip & degraded-fallback gating
# ---------------------------------------------------------------------------


class _FakePrimaryASR:
    def __init__(self, text: str = "ဟုတ်ကဲ့ပါ။") -> None:
        self.text = text
        self.calls = 0

    def transcribe(self, pcm_16k: np.ndarray, **kwargs) -> MyanmarASRResult:
        self.calls += 1
        return MyanmarASRResult(raw_syllables=self.text, merged_text=self.text, latency_ms=10.0)


class _FakeSecondaryASR:
    def __init__(self, text: str = "ဟုတ်ကဲ့ပါ။", filtered: bool = False) -> None:
        self.text = text
        self.filtered = filtered
        self.last_hallucination_filtered = False
        self.calls = 0

    def transcribe(self, pcm_16k: np.ndarray, **kwargs) -> CrispASRResult:
        self.calls += 1
        self.last_hallucination_filtered = self.filtered
        return CrispASRResult(
            text=self.text,
            raw_text="senegal ñi" if self.filtered else self.text,
            language=kwargs.get("language", "my"),
            lang_arg=kwargs.get("crisp_lang_arg") or "lang_1019",
            latency_ms=25.0,
            hallucination_filtered=self.filtered,
        )


class _SpyTranslator:
    def __init__(self) -> None:
        self.translate_calls: list[dict] = []
        self.dual_calls: list[dict] = []

    def translate(self, text: str, *, src_lang: str, tgt_lang: str, noisy_asr_repair: bool = False, **kwargs) -> TranslationResult:
        self.translate_calls.append({"text": text, "src": src_lang, "tgt": tgt_lang, "noisy_asr_repair": noisy_asr_repair})
        return TranslationResult(src_lang=src_lang, tgt_lang=tgt_lang, src_text=text, tgt_text="好的。", latency_ms=12.0)

    def translate_dual_asr(self, asr_a: str, asr_b: str, *, src_lang: str, tgt_lang: str, **kwargs) -> TranslationResult:
        self.dual_calls.append({"a": asr_a, "b": asr_b, "src": src_lang, "tgt": tgt_lang})
        return TranslationResult(src_lang=src_lang, tgt_lang=tgt_lang, src_text=asr_a, tgt_text="好的（双路）。", latency_ms=15.0)


def _make_session(primary, secondary, translator, remote_lang: str = "my") -> TranslationSession:
    cfg = AppConfig(local_lang="zh", remote_lang=remote_lang)
    sess = TranslationSession(
        config=cfg,
        myanmar_asr=primary,
        peer_asr_secondary=secondary,
        translator=translator,
    )
    sess._running = True
    return sess


def test_pipeline_skips_secondary_on_my_narrowband_and_enables_noisy_repair() -> None:
    prim = _FakePrimaryASR("ဟုတ်ကဲ့ပါ။")
    sec = _FakeSecondaryASR("ဟုတ်ကဲ့ပါ။")
    tr = _SpyTranslator()
    sess = _make_session(prim, sec, tr, remote_lang="my")

    seg = _make_seg(_make_narrowband_pcm(1.5))
    sess._process_dir_b_task(_DirBTask(utterance_id="u1", segment=seg, vad_ms=5.0, created_ts=time.perf_counter()))

    assert prim.calls == 1
    assert sec.calls == 0  # Secondary GPU ASR completely skipped on 8 kHz phone call!
    assert len(tr.dual_calls) == 0
    assert len(tr.translate_calls) == 1
    assert tr.translate_calls[0]["noisy_asr_repair"] is True


def test_pipeline_wideband_dual_asr_keeps_dual_path_zero_regression() -> None:
    prim = _FakePrimaryASR("ဟုတ်ကဲ့ပါ။")
    sec = _FakeSecondaryASR("ဟုတ်ကဲ့ပါရှင့်။")
    tr = _SpyTranslator()
    sess = _make_session(prim, sec, tr, remote_lang="my")

    seg = _make_seg(_make_wideband_pcm(1.5))
    sess._process_dir_b_task(_DirBTask(utterance_id="u2", segment=seg, vad_ms=5.0, created_ts=time.perf_counter()))

    assert prim.calls == 1
    assert sec.calls == 1
    assert len(tr.dual_calls) == 1
    assert len(tr.translate_calls) == 0


def test_pipeline_wideband_hallucination_filtered_triggers_noisy_repair_fallback() -> None:
    prim = _FakePrimaryASR("ဟုတ်ကဲ့ပါ။")
    sec = _FakeSecondaryASR(text="", filtered=True)
    tr = _SpyTranslator()
    sess = _make_session(prim, sec, tr, remote_lang="my")

    seg = _make_seg(_make_wideband_pcm(1.5))
    sess._process_dir_b_task(_DirBTask(utterance_id="u3", segment=seg, vad_ms=5.0, created_ts=time.perf_counter()))

    assert prim.calls == 1
    assert sec.calls == 1
    assert len(tr.dual_calls) == 0
    assert len(tr.translate_calls) == 1
    assert tr.translate_calls[0]["noisy_asr_repair"] is True


def test_pipeline_wideband_single_asr_lite_keeps_noisy_repair_off() -> None:
    prim = _FakePrimaryASR("ဟုတ်ကဲ့ပါ။")
    tr = _SpyTranslator()
    sess = _make_session(prim, None, tr, remote_lang="my")

    seg = _make_seg(_make_wideband_pcm(1.5))
    sess._process_dir_b_task(_DirBTask(utterance_id="u4", segment=seg, vad_ms=5.0, created_ts=time.perf_counter()))

    assert prim.calls == 1
    assert len(tr.translate_calls) == 1
    assert tr.translate_calls[0]["noisy_asr_repair"] is False


def test_pipeline_non_my_language_never_skips_secondary_even_on_narrowband() -> None:
    prim = _FakePrimaryASR("こんにちは。")
    sec = _FakeSecondaryASR("こんにちは。")
    tr = _SpyTranslator()
    sess = _make_session(prim, sec, tr, remote_lang="ja")

    seg = _make_seg(_make_narrowband_pcm(1.5))
    sess._process_dir_b_task(_DirBTask(utterance_id="u5", segment=seg, vad_ms=5.0, created_ts=time.perf_counter()))

    assert prim.calls == 1
    assert sec.calls == 1  # Strictly isolated: ja pack has narrowband_skip_secondary_asr=False
    assert len(tr.dual_calls) == 1
    assert "torch" not in sys.modules
