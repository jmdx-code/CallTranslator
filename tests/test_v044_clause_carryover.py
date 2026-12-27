"""v0.4.4 QA regression tests: per-language dangling-clause splitting, VAD +1.2s grace & Direction B carry-over."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from call_translator.audio.vad import TwoStageSileroVAD
from call_translator.core.config import AppConfig
from call_translator.core.types import SpeechSegment, UsageScenario, UtteranceEvent
from call_translator.languages.registry import get_language_pack
from call_translator.pipeline.session import TranslationSession, _DirBTask
from call_translator.text.glossary import GlossaryStore


# ---------------------------------------------------------------------------
# 1. Exact User Screenshot Burmese Cases (Case 1 & Case 2) + Valid Ending Guard
# ---------------------------------------------------------------------------


def test_burmese_dangling_clause_split_exact_user_cases() -> None:
    my_pack = get_language_pack("my")

    # Case 1: "...နားလည်ထားလိုက်ပါ" + dangling "သူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်"
    case1_seg1 = (
        "ဖို့ကပိုပြီးငြိမ်းချမ်းဖို့နဲ့ပျော်ရွှင်ဖို့အတွက်နားလည်ထားလိုက်ပါ"
        "သူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်"
    )
    comp1, tail1 = my_pack.split_complete_and_dangling(case1_seg1)
    assert comp1.endswith("နားလည်ထားလိုက်ပါ")
    assert tail1 == "သူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်"
    merged1 = my_pack.join_carried_text(tail1, "အစားကိုယ့်စိတ်ကိုယ်ငြိမ်းချမ်းအောင်ထားပါ")
    assert "မယ့်အစား" in merged1
    comp1_next, tail1_next = my_pack.split_complete_and_dangling(merged1)
    assert comp1_next == merged1
    assert tail1_next == ""

    # Case 2: "...ခွင့်လွှတ်ပေးတော်မူပြီး" + dangling "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို"
    case2_seg1 = (
        "ကြီးထွားစေတော်မူခဲ့သည့်အတွက်လည်းကျေးဇူးတင်ပါတယ်"
        "ကျွန်ုပ်၏အပြစ်အမှားများကိုခွင့်လွှတ်ပေးတော်မူပြီး"
        "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို"
    )
    comp2, tail2 = my_pack.split_complete_and_dangling(case2_seg1)
    assert comp2.endswith("ခွင့်လွှတ်ပေးတော်မူပြီး")
    assert tail2 == "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို"
    merged2 = my_pack.join_carried_text(tail2, "ပျောက်ကင်းသက်သာစေတော်မူပါ")
    assert merged2 == "စိတ်နှလုံးထဲမှာနာကျင်မှုများကိုပျောက်ကင်းသက်သာစေတော်မူပါ"
    comp2_next, tail2_next = my_pack.split_complete_and_dangling(merged2)
    assert comp2_next == merged2
    assert tail2_next == ""


def test_burmese_valid_sentence_endings_have_zero_false_positives() -> None:
    my_pack = get_language_pack("my")
    valid_complete = (
        "ကျေးဇူးအများကြီးတင်ပါတယ်",
        "ဒါကမဟုတ်ပါဘူး",
        "မနက်ဖြန်သွားမယ်",
        "သတိထားလိုက်ပါ",
        "စိတ်မပူပါနဲ့",
        "ပျောက်ကင်းသက်သာစေတော်မူပါ",
        "ဘုရားသခင်ကောင်းချီးပေးပါစေ",
        "မကြောက်ပါစေနဲ့",
        "နေကောင်းလား",
        "ဟုတ်ကဲ့ပါနော်",
        "မင်္ဂလာပါ။",
    )
    for utt in valid_complete:
        comp, tail = my_pack.split_complete_and_dangling(utt)
        assert comp == utt, f"False positive dangling split on complete Burmese utterance: {utt!r} -> ({comp!r}, {tail!r})"
        assert tail == ""


def test_burmese_dual_asr_alignment_never_duplicates_or_misaligns() -> None:
    my_pack = get_language_pack("my")

    # Both A & B end in Case 1 dangling clause -> both split cleanly
    a = "နားလည်ထားလိုက်ပါသူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်"
    b = "နားလည်ထားလိုက်ပါသူတစ်ပါးရဲ့စိတ်ကိုထိန်းချုပ်ဖို့ကြိုးစားမယ့်"
    (ca, cb), (ta, tb) = my_pack.split_dual_complete_and_dangling(a, b)
    assert ca == "နားလည်ထားလိုက်ပါ" and cb == "နားလည်ထားလိုက်ပါ"
    assert ta == "သူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်"
    assert tb == "သူတစ်ပါးရဲ့စိတ်ကိုထိန်းချုပ်ဖို့ကြိုးစားမယ့်"

    # Wholly dangling short segment in A while B has no marker -> holds BOTH cleanly
    (ca2, cb2), (ta2, tb2) = my_pack.split_dual_complete_and_dangling(
        "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို",
        "စိတ်နှလုံးထဲမှာနာကျင်မှုများ",
    )
    assert ca2 == "" and cb2 == ""
    assert ta2 == "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို"
    assert tb2 == "စိတ်နှလုံးထဲမှာနာကျင်မှုများ"


# ---------------------------------------------------------------------------
# 2. Strictly Per-Language Isolation (ja / ko / en / tr / hi vs untouched packs)
# ---------------------------------------------------------------------------


def test_per_language_dangling_rules_and_strict_zero_bleed() -> None:
    # Japanese
    ja = get_language_pack("ja")
    c_ja, t_ja = ja.split_complete_and_dangling("今日は本当にありがとうございました。でも明日の会議で")
    assert c_ja.endswith("。")
    assert t_ja.endswith("で")
    assert ja.join_carried_text("明日の会議で", "話しましょう") == "明日の会議で話しましょう"

    # Korean
    ko = get_language_pack("ko")
    c_ko, t_ko = ko.split_complete_and_dangling("오늘 와주셔서 감사합니다. 그런데 내일 회의를")
    assert c_ko.endswith("감사합니다.")
    assert t_ko.endswith("를")
    assert ko.join_carried_text("내일 회의를", "준비해요") == "내일 회의를 준비해요"

    # English
    en = get_language_pack("en")
    c_en, t_en = en.split_complete_and_dangling("Thank you very much. I wanted to explain because")
    assert c_en == "Thank you very much."
    assert t_en == "I wanted to explain because"
    assert en.join_carried_text("instead of", "trying to control") == "instead of trying to control"

    # Turkish & Hindi (SOV)
    tr = get_language_pack("tr")
    c_tr, t_tr = tr.split_complete_and_dangling("Çok teşekkür ederim. Yarın toplantı için")
    assert c_tr == "Çok teşekkür ederim."
    assert t_tr == "Yarın toplantı için"

    hi = get_language_pack("hi")
    c_hi, t_hi = hi.split_complete_and_dangling("बहुत धन्यवाद। लेकिन कल बैठक के लिए")
    assert "धन्यवाद" in c_hi
    assert t_hi.endswith("के लिए")

    # Languages WITHOUT dangling rules MUST remain strict no-ops (0 cross-language bleed!)
    burmese_dangling = "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို"
    english_dangling = "I wanted to go because"
    for untouched in ("zh", "fr", "de", "es", "ru", "th", "vi", "id", "ar", "uk"):
        pack = get_language_pack(untouched)
        assert pack.split_complete_and_dangling(burmese_dangling) == (burmese_dangling, "")
        assert pack.split_complete_and_dangling(english_dangling) == (english_dangling, "")


# ---------------------------------------------------------------------------
# 3. VAD Bounded +1.2s Clause-Completion Grace Window
# ---------------------------------------------------------------------------


def test_vad_clause_completion_grace_cuts_on_dip_and_respects_hard_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    my_prof = get_language_pack("my").vad_profile
    vad = TwoStageSileroVAD.from_profile(my_prof, preset="auto_adaptive")
    assert vad.clause_grace_ms == 1200.0
    assert vad.max_utterance_ms == 12500.0

    # Synthetic 14s audio: active speech up to ~12.9s, then 160ms genuine dip, then speech
    frame_len = vad.FRAME_SAMPLES  # 512 samples = 32ms @ 16kHz
    loud_frame = np.full(frame_len, 0.08, dtype=np.float32)
    quiet_frame = np.zeros(frame_len, dtype=np.float32)

    state = {"idx": 0}

    def _fake_prob(_frame: np.ndarray) -> float:
        i = state["idx"]
        state["idx"] += 1
        # Frames 0..402 (~12.896s): high speech prob -> triggers grace at 12.5s
        # Frames 403..407 (~160ms): genuine dip -> MUST cut cleanly inside grace (< 13.7s)!
        if 403 <= i <= 407:
            return 0.05
        return 0.85

    monkeypatch.setattr(vad, "_infer_prob_locked", _fake_prob)

    emitted: list[SpeechSegment] = []
    for i in range(415):
        chunk = quiet_frame if (403 <= i <= 407) else loud_frame
        emitted.extend(vad.feed_audio(chunk))

    assert len(emitted) == 1
    dur_ms = emitted[0].duration_ms
    assert 12500.0 < dur_ms <= 13730.0, f"Expected grace dip cut in (12500, 13730] ms, got {dur_ms:.1f}ms"


# ---------------------------------------------------------------------------
# 4. Direction B Carry-Over Buffer in TranslationSession (Merge, Flush, Cap, Clear)
# ---------------------------------------------------------------------------


class _SeqASR:
    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self._idx = 0

    def transcribe(self, _pcm: np.ndarray, language: str = "my"):
        del language
        txt = self._outputs[self._idx] if self._idx < len(self._outputs) else ""
        self._idx += 1
        return SimpleNamespace(text=txt, merged_text=txt, latency_ms=10.0)

    def close(self) -> None:
        pass


class _RecordingDualMT:
    def __init__(self) -> None:
        self.dual_calls: list[tuple[str, str]] = []
        self.single_calls: list[str] = []

    def translate_dual_asr(self, a: str, b: str, *, src_lang: str = "my", tgt_lang: str = "zh", **_kw):
        del src_lang, tgt_lang
        self.dual_calls.append((a, b))
        return SimpleNamespace(src_text=a, tgt_text=f"译:{a}", glossary_hits=[], latency_ms=5.0)

    def translate(self, text: str, src_lang: str, tgt_lang: str, **_kw):
        del src_lang, tgt_lang
        self.single_calls.append(text)
        return SimpleNamespace(src_text=text, tgt_text=f"单译:{text}", en_pivot="", glossary_hits=[], latency_ms=5.0)

    def close(self) -> None:
        pass


def _make_seg(idx: int) -> SpeechSegment:
    return SpeechSegment(
        pcm_16k=np.full(16000, 0.05, dtype=np.float32),
        duration_ms=1000.0,
        peak_rms=0.05,
        timestamp=float(idx),
    )


def test_session_direction_b_carryover_case1_and_case2_dual_asr(tmp_path: Path) -> None:
    mt = _RecordingDualMT()
    asr_a = _SeqASR(
        [
            "နားလည်ထားလိုက်ပါသူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်",
            "အစားကိုယ့်စိတ်ကိုယ်ငြိမ်းချမ်းအောင်ထားပါ",
            "ကျွန်ုပ်၏အပြစ်အမှားများကိုခွင့်လွှတ်ပေးတော်မူပြီးစိတ်နှလုံးထဲမှာနာကျင်မှုများကို",
            "ပျောက်ကင်းသက်သာစေတော်မူပါ",
        ]
    )
    asr_b = _SeqASR(
        [
            "နားလည်ထားလိုက်ပါသူတစ်ပါးရဲ့စိတ်ကိုထိန်းချုပ်ဖို့ကြိုးစားမယ့်",
            "အစားကိုယ့်စိတ်ကိုယ်ငြိမ်းချမ်းအောင်ထားပါ",
            "ကျွန်ုပ်၏အပြစ်အမှားများကိုခွင့်လွှတ်ပေးတော်မူပြီးစိတ်နှလုံးထဲမှာနာကျင်မှုများကို",
            "ပျောက်ကင်းသက်သာစေတော်မူပါ",
        ]
    )
    events: list[UtteranceEvent] = []
    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        glossary_path=str(tmp_path / "my.json"),
    )
    session = TranslationSession(
        config=cfg,
        glossary=GlossaryStore(),
        myanmar_asr=asr_a,
        peer_asr_secondary=asr_b,
        translator=mt,
        on_utterance=events.append,
    )
    session._running = True
    try:
        for i in range(4):
            session._process_dir_b_task(
                _DirBTask(utterance_id=f"u{i}", segment=_make_seg(i), vad_ms=5.0, created_ts=time.perf_counter())
            )
        assert len(mt.dual_calls) == 4
        # Case 1: completed prefix emitted immediately; dangling "မယ့်" merged with "အစား..."!
        assert mt.dual_calls[0][0] == "နားလည်ထားလိုက်ပါ"
        assert mt.dual_calls[1][0] == "သူတစ်ပါးရဲ့စိတ်ကိုနားလည်ပြီးထိန်းချုပ်ဖို့ကြိုးစားမယ့်အစားကိုယ့်စိတ်ကိုယ်ငြိမ်းချမ်းအောင်ထားပါ"
        # Case 2: completed prayer clause emitted immediately; dangling "ကို" merged with "ပျောက်ကင်းသက်သာစေတော်မူပါ"!
        assert mt.dual_calls[2][0] == "ကျွန်ုပ်၏အပြစ်အမှားများကိုခွင့်လွှတ်ပေးတော်မူပြီး"
        assert mt.dual_calls[3][0] == "စိတ်နှလုံးထဲမှာနာကျင်မှုများကိုပျောက်ကင်းသက်သာစေတော်မူပါ"
        assert len(events) == 4
    finally:
        session._clear_peer_pending()
        session._running = False


def test_session_direction_b_timeout_auto_flush_max_hop_and_clear(tmp_path: Path) -> None:
    mt = _RecordingDualMT()
    asr_a = _SeqASR(
        [
            "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို",  # wholly dangling -> held, then auto-flushed!
            "ပထမအပိုင်းကို",                      # hop 1 held
            "ဒုတိယအပိုင်းကို",                    # hop 2 held
            "တတိယအပိုင်းကို",                     # hop 3 exceeds max_hops=2 -> force-emits!
            "နောက်ဆုံးအပိုင်းကို",                 # held then cleared by mute/stop -> NEVER emitted!
        ]
    )
    events: list[UtteranceEvent] = []
    diags: list[tuple[str, str]] = []
    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        glossary_path=str(tmp_path / "my.json"),
    )
    session = TranslationSession(
        config=cfg,
        glossary=GlossaryStore(),
        myanmar_asr=asr_a,
        translator=mt,
        on_utterance=events.append,
        on_diagnostic=lambda tag, msg: diags.append((tag, msg)),
    )
    session._peer_pending_flush_s = 0.15
    session._running = True
    try:
        # 1. Timeout auto-flush
        session._process_dir_b_task(
            _DirBTask(utterance_id="f0", segment=_make_seg(0), vad_ms=5.0, created_ts=time.perf_counter())
        )
        assert len(mt.single_calls) == 0, "Wholly dangling clause should be held briefly"

        deadline = time.monotonic() + 1.5
        while time.monotonic() < deadline and len(mt.single_calls) == 0:
            time.sleep(0.02)
        assert len(mt.single_calls) == 1
        assert mt.single_calls[0] == "စိတ်နှလုံးထဲမှာနာကျင်မှုများကို"
        assert any(tag == "clause_flush" for tag, _ in diags)

        # 2. Max-hop cap (max_hops=2) forces emission on 2nd consecutive dangling segment instead of stalling
        session._peer_pending_flush_s = 5.0
        mt.single_calls.clear()
        for idx in (1, 2):
            session._process_dir_b_task(
                _DirBTask(utterance_id=f"h{idx}", segment=_make_seg(idx), vad_ms=5.0, created_ts=time.perf_counter())
            )
        assert len(mt.single_calls) == 1
        assert "ပထမအပိုင်းကို" in mt.single_calls[0] and "ဒုတိယအပိုင်းကို" in mt.single_calls[0]
        assert session._peer_pending_a == ""

        # 3. Mute / language switch clears pending buffer cleanly (zero bleed)
        session._peer_pending_flush_s = 0.15
        mt.single_calls.clear()
        session._process_dir_b_task(
            _DirBTask(utterance_id="m3", segment=_make_seg(3), vad_ms=5.0, created_ts=time.perf_counter())
        )
        assert session._peer_pending_a != ""
        session.set_loopback_muted(True)
        assert session._peer_pending_a == ""
        assert session._peer_pending_timer is None
        time.sleep(0.25)
        assert mt.single_calls == [], "Cleared pending clause must NEVER flush after mute"
    finally:
        session._clear_peer_pending()
        session._running = False
