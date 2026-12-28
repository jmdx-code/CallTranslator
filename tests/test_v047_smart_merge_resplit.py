"""Comprehensive unit tests for v0.4.7 Commit-and-Tail + Smart Merge + Smart Re-Split."""

from __future__ import annotations

import sys
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from call_translator.core.config import AppConfig
from call_translator.core.types import Direction, SpeechSegment, SubtitleRecord, UsageScenario, UtteranceEvent
from call_translator.engines.translator import HyMT2Translator, TranslationResult
from call_translator.pipeline.session import TranslationSession, _DirBTask
from call_translator.pipeline.smart_segment import (
    has_terminal_punctuation,
    plan_smart_resplit,
    split_into_sentences_and_tail,
    split_overlong_pass1,
    split_source_proportionally,
    strip_locked_prefix_duplication,
)


# ---------------------------------------------------------------------------
# 1. smart_segment.py pure-Python unit tests (0ms, zero torch)
# ---------------------------------------------------------------------------


def test_has_terminal_punctuation_edge_cases() -> None:
    assert has_terminal_punctuation("明天见。") is True
    assert has_terminal_punctuation("真的吗？") is True
    assert has_terminal_punctuation("太好了！") is True
    assert has_terminal_punctuation("他说：“明天见。”") is True
    assert has_terminal_punctuation("「没问题！」") is True
    assert has_terminal_punctuation("Hello world.") is True
    assert has_terminal_punctuation("မင်္ဂလာပါ။") is True

    # Non-terminal & guarded forms (trailing ellipsis … / …… / ... indicates unfinished thought!)
    assert has_terminal_punctuation("") is False
    assert has_terminal_punctuation("   ") is False
    assert has_terminal_punctuation("圣诞最大的祝福就是……") is False
    assert has_terminal_punctuation("继续说…") is False
    assert has_terminal_punctuation("Wait...") is False
    assert has_terminal_punctuation("关于明天上午") is False
    assert has_terminal_punctuation("因为下雨，") is False
    assert has_terminal_punctuation("Mr.") is False
    assert has_terminal_punctuation("Dr.") is False
    assert has_terminal_punctuation("e.g.") is False
    assert has_terminal_punctuation("版本 3.14") is False
    assert has_terminal_punctuation("第 1.") is False


def test_split_into_sentences_and_tail_quotes_decimals_abbrevs_and_tiny_shards() -> None:
    # Quotes protection: NEVER split inside paired quotes
    sents, tail = split_into_sentences_and_tail("他说：“你好吗？明天见。”我回答说没问题。", min_sentence_chars=6)
    assert sents == ["他说：“你好吗？明天见。”", "我回答说没问题。"]
    assert tail == ""

    # Decimals & abbreviations
    sents2, tail2 = split_into_sentences_and_tail(
        "Dr. Smith tested v3.14 today. Everything worked cleanly! Next we will",
        min_sentence_chars=10,
    )
    assert sents2 == ["Dr. Smith tested v3.14 today.", "Everything worked cleanly!"]
    assert tail2 == "Next we will"

    # Tiny leading & trailing shards merge into neighbors
    sents3, tail3 = split_into_sentences_and_tail("嗯。我明天上午九点准时联系你。好！", min_sentence_chars=10)
    assert sents3 == ["嗯。我明天上午九点准时联系你。好！"]
    assert tail3 == ""

    # Pure unfinished text
    sents4, tail4 = split_into_sentences_and_tail("圣诞节最大的祝福就是")
    assert sents4 == []
    assert tail4 == "圣诞节最大的祝福就是"


def test_plan_smart_resplit_all_cases() -> None:
    # Single compact complete sentence -> 1 locked card, no tail
    c, t = plan_smart_resplit("圣诞最大的恩典就是迎接主再来。")
    assert c == ["圣诞最大的恩典就是迎接主再来。"]
    assert t == ""

    # User Case 1: [S1。, S2半截] -> S1 commits & locks, ONLY S2半截 slides
    c1, t1 = plan_smart_resplit("那件事已经跟老师说清楚了。关于明天上午的安排")
    assert c1 == ["那件事已经跟老师说清楚了。"]
    assert t1 == "关于明天上午的安排"

    # User Case 2: [S1。, S2。, S3开头] (>38 chars complete) -> S1 & S2 commit cleanly, ONLY S3开头 slides
    c2, t2 = plan_smart_resplit(
        "第一件事我们已经跟仰光那边的客户全部确认清楚了。第二件事仓库那边今天下午也已经按时发出去了。至于第三件事",
        single_card_max_chars=38,
    )
    assert c2 == ["第一件事我们已经跟仰光那边的客户全部确认清楚了。", "第二件事仓库那边今天下午也已经按时发出去了。"]
    assert t2 == "至于第三件事"

    # 2+ complete sentences >38 chars, no tail -> crisp balanced committed cards, no tail
    c3, t3 = plan_smart_resplit(
        "实际上让我们关上的并不是那些普通的房门。而是那些会分散我们注意力的手机消息和压力。",
        single_card_max_chars=38,
    )
    assert len(c3) == 2
    assert c3[0] == "实际上让我们关上的并不是那些普通的房门。"
    assert c3[1] == "而是那些会分散我们注意力的手机消息和压力。"
    assert t3 == ""

    # Tiny 1-2 char tail folds safely onto last complete sentence
    c4, t4 = plan_smart_resplit("我们已经跟老师确认清楚了。嗯")
    assert c4 == ["我们已经跟老师确认清楚了。嗯"]
    assert t4 == ""

    # Trailing ellipsis (…) stays as sliding tail so Commit-and-Tail fuses it with next turn (real V2 case!)
    c5, t5 = plan_smart_resplit("基督徒们先别走呀，来领取这美好的圣诞祝福吧。圣诞最大的祝福就是……")
    assert c5 == ["基督徒们先别走呀，来领取这美好的圣诞祝福吧。"]
    assert t5 == "圣诞最大的祝福就是……"


def test_split_overlong_pass1() -> None:
    # Short text -> untouched
    c, t = split_overlong_pass1("今天天气不错。我们出去走走吧。")
    assert c == ["今天天气不错。我们出去走走吧。"]
    assert t == ""

    # Single long sentence (>48 chars) -> NEVER split mid-sentence
    one_long = "这是一句非常长但是中间没有任何句号问号感叹号所以不应该被强行从中间切开的完整中文长句子用来测试边界情况。"
    c1, t1 = split_overlong_pass1(one_long)
    assert c1 == [one_long]
    assert t1 == ""

    # Overlong multi-sentence monologue (>48 chars complete) -> clean split into balanced cards + optional tail
    mono = (
        "那件事我们已经全部核实清楚了，消息确实是从仰光那边发过来的。"
        "老师也说了明天上午会给大家重新详细解释一遍。"
        "至于下午的行程安排"
    )
    c2, t2 = split_overlong_pass1(mono, max_chars=48)
    assert c2 == [
        "那件事我们已经全部核实清楚了，消息确实是从仰光那边发过来的。",
        "老师也说了明天上午会给大家重新详细解释一遍。",
    ]
    assert t2 == "至于下午的行程安排"


def test_split_source_proportionally_preserves_words_and_burmese_clusters() -> None:
    # Spaced language: never split mid-word
    en_parts = split_source_proportionally("We confirmed the order yesterday and shipped it today", ["昨天确认了订单。", "今天已经发货了。"], "en")
    assert len(en_parts) == 2
    assert " ".join(en_parts) == "We confirmed the order yesterday and shipped it today"
    for p in en_parts:
        assert not p.startswith(" ") and not p.endswith(" ")

    # Burmese with combining marks & stacked virama clusters (\u1039): ZERO broken clusters!
    my_src = "မင်္ဂလာပါသမ္မာကျမ်းစာကိုအတူတူလေ့လာပြီးဝိညာဉ်ရေးရာအသက်တာကြီးထွားလာကြဖို့ဖိတ်ခေါ်ပါတယ်"
    my_parts = split_source_proportionally(my_src, ["你好，一起学习圣经。", "邀请大家在属灵生命中成长。"], "my")
    assert len(my_parts) == 2
    assert "".join(my_parts) == my_src
    # Second chunk MUST NOT begin with a Myanmar dependent vowel, medial, asat, or virama, nor right after virama
    assert not my_parts[0].endswith("\u1039")
    first_ch = my_parts[1][0]
    assert not (0x102B <= ord(first_ch) <= 0x103F), f"Split broke Myanmar cluster at {first_ch!r}"


def test_strip_locked_prefix_duplication() -> None:
    locked = "第一件事我们已经全部说清楚了。"

    # Exact full prefix repeat
    cleaned, stripped = strip_locked_prefix_duplication("第一件事我们已经全部说清楚了。接下来我们讨论明天的计划。", locked)
    assert stripped is True
    assert cleaned == "接下来我们讨论明天的计划。"

    # Suffix overlap (>=6 chars)
    cleaned2, stripped2 = strip_locked_prefix_duplication("已经全部说清楚了，接下来我们讨论明天的计划。", locked)
    assert stripped2 is True
    assert cleaned2 == "接下来我们讨论明天的计划。"

    # High-similarity (>=0.85) leading sentence echo
    cleaned3, stripped3 = strip_locked_prefix_duplication("第一件事我们都已经全部说清楚了。接下来看第二步。", locked)
    assert stripped3 is True
    assert cleaned3 == "接下来看第二步。"

    # Unrelated continuation -> untouched
    cleaned4, stripped4 = strip_locked_prefix_duplication("明天上午九点准时开会。", locked)
    assert stripped4 is False
    assert cleaned4 == "明天上午九点准时开会。"


# ---------------------------------------------------------------------------
# 2. HyMT2Translator.translate_context_refine (noisy_asr_repair + locked_prev_context)
# ---------------------------------------------------------------------------


def test_translator_context_refine_noisy_repair_and_locked_prefix_dedup() -> None:
    tr = object.__new__(HyMT2Translator)
    tr._lock = threading.Lock()
    tr._closed = False
    tr._disable_thinking = True
    prompts: list[str] = []
    responses = [
        "这些小小的考验都在神明的掌管之下，大家不要害怕。",
        "第一件事已经确认清楚了。接下来我们安排明天的会议。",
    ]

    def fake_call(prompt: str, max_tokens: int = 256, *, system_prompt: str | None = None, repeat_penalty: float = 1.05) -> str:
        prompts.append(prompt)
        return responses[len(prompts) - 1]

    tr._call = fake_call  # type: ignore[method-assign]

    # 1. Single-ASR narrowband fallback with noisy_asr_repair=True
    res1, ok1, reason1 = tr.translate_context_refine(
        ["ဖျားခင်ရဲ့အုပ်ချုပ်မှု", "မကြောက်ပါနဲ့"],
        [],
        ["这些小小的考验都在神明的掌管之下", "大家不要害怕。"],
        src_lang="my",
        tgt_lang="zh",
        noisy_asr_repair=True,
    )
    assert ok1 is True and reason1 == "ok" and res1 is not None
    assert "同音错字" in prompts[0]
    assert "音译成不存在的人名地名" in prompts[0]

    # 2. locked_prev_context prompt injection + automatic prefix-echo stripping BEFORE completeness check
    res2, ok2, reason2 = tr.translate_context_refine(
        ["နောက်တစ်ခုက", "မနက်ဖြန်အစည်းအဝေး"],
        [],
        ["接下来我们安排", "明天的会议。"],
        src_lang="my",
        tgt_lang="zh",
        locked_prev_context="第一件事已经确认清楚了。",
    )
    assert ok2 is True and reason2 == "ok" and res2 is not None
    assert "【已输出前文（仅供语义衔接参考，严禁重复翻译或输出）】" in prompts[1]
    assert "第一件事已经确认清楚了。" in prompts[1]
    # Accidental echo of locked prefix MUST be stripped cleanly!
    assert res2.tgt_text == "接下来我们安排明天的会议。"


# ---------------------------------------------------------------------------
# 3. TranslationSession v0.4.7 Commit-and-Tail, Smart Merge Gate & Overlong Pass-1
# ---------------------------------------------------------------------------


def _make_wb_seg(dur_ms: float = 2000.0) -> SpeechSegment:
    n = max(1600, int(dur_ms * 16.0))
    t = np.arange(n, dtype=np.float32) / 16000.0
    pcm = (0.10 * np.sin(2.0 * np.pi * 400.0 * t) + 0.03 * np.sin(2.0 * np.pi * 5000.0 * t)).astype(np.float32)
    return SpeechSegment(pcm_16k=pcm, duration_ms=dur_ms, peak_rms=0.1, timestamp=time.time())


def _make_nb_seg(dur_ms: float = 2000.0) -> SpeechSegment:
    n = max(1600, int(dur_ms * 16.0))
    t = np.arange(n, dtype=np.float32) / 16000.0
    pcm = (0.10 * np.sin(2.0 * np.pi * 400.0 * t) + 0.06 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)
    return SpeechSegment(pcm_16k=pcm, duration_ms=dur_ms, peak_rms=0.1, timestamp=time.time())


class _SeqASR:
    def __init__(self, texts: list[str]) -> None:
        self._texts = list(texts)
        self._idx = 0
        self.calls = 0

    def transcribe(self, _pcm: np.ndarray, **kwargs):
        self.calls += 1
        t = self._texts[self._idx] if self._idx < len(self._texts) else ""
        self._idx += 1
        return SimpleNamespace(text=t, merged_text=t, latency_ms=5.0)


class _ScriptedRefineMT:
    def __init__(self, pass1_map: dict[str, str], refine_outputs: list[str]) -> None:
        self.pass1_map = pass1_map
        self.refine_outputs = list(refine_outputs)
        self.refine_calls: list[dict] = []

    def translate(self, text: str, src_lang: str, tgt_lang: str, noisy_asr_repair: bool = False, **_kw):
        return TranslationResult(
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            src_text=text,
            tgt_text=self.pass1_map.get(text, text),
            latency_ms=5.0,
        )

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
        noisy_asr_repair: bool = False,
        locked_prev_context: str = "",
    ):
        idx = len(self.refine_calls)
        self.refine_calls.append(
            {
                "group_a": list(group_a),
                "pass1": list(pass1_outputs),
                "noisy_asr_repair": noisy_asr_repair,
                "locked_prev_context": locked_prev_context,
            }
        )
        out = self.refine_outputs[idx] if idx < len(self.refine_outputs) else "".join(pass1_outputs)
        if locked_prev_context:
            out, _ = strip_locked_prefix_duplication(out, locked_prev_context)
        return (
            TranslationResult(src_lang=src_lang, tgt_lang=tgt_lang, src_text="".join(group_a), tgt_text=out, latency_ms=10.0),
            True,
            "ok",
        )


def _new_listen_session(asr, mt, secondary=None) -> tuple[TranslationSession, list[UtteranceEvent]]:
    events: list[UtteranceEvent] = []
    cfg = AppConfig(
        local_lang="zh",
        remote_lang="my",
        usage_scenario=UsageScenario.LISTEN_ONLY,
        context_refine_enabled=True,
    )
    sess = TranslationSession(
        config=cfg,
        myanmar_asr=asr,
        peer_asr_secondary=secondary,
        translator=mt,
        on_utterance=events.append,
    )
    sess._running = True
    return sess, events


def test_session_v047_restrained_caps() -> None:
    sess, _ = _new_listen_session(_SeqASR([]), _ScriptedRefineMT({}, []))
    assert sess._refine_max_turns == 2
    assert sess._refine_max_audio_s == pytest.approx(11.0)
    assert sess._refine_max_chars == 220
    assert sess._refine_max_gap_s == pytest.approx(0.45)
    assert sess._refine_pause_s == pytest.approx(0.65)
    assert sess._refine_max_hops == 2


def test_session_commit_and_tail_user_case1_with_echo_dedup() -> None:
    """Case 1: u1+u2 -> [S1。 (locked), S2半截 (tail)] + u3 -> merges ONLY S2半截+u3, dedups echoed S1。."""
    asr = _SeqASR(["src1", "src2", "src3"])
    mt = _ScriptedRefineMT(
        pass1_map={
            "src1": "第一件事已经讲完了，关于",
            "src2": "明天上午的",
            "src3": "具体会议安排都定好了。",
        },
        refine_outputs=[
            # Refine #1 (u1+u2): commits S1。, leaves S2半截 as sliding tail
            "第一件事已经全部讲清楚了。关于明天上午的安排",
            # Refine #2 (tail + u3): LLM accidentally echoes S1。 -> MUST be stripped cleanly!
            "第一件事已经全部讲清楚了。关于明天上午的具体会议安排都已经确定好了。",
        ],
    )
    sess, events = _new_listen_session(asr, mt)
    base = time.perf_counter()
    for i in range(3):
        sess._process_dir_b_task(
            _DirBTask(utterance_id=sess._next_utterance_id(), segment=_make_wb_seg(1800.0), vad_ms=5.0, created_ts=base + i * 2.0)
        )

    assert len(mt.refine_calls) == 2
    # Refine #2 MUST receive locked_prev_context = S1。 and MUST NOT include S1。 in pass1
    assert mt.refine_calls[1]["locked_prev_context"] == "第一件事已经全部讲清楚了。"
    assert mt.refine_calls[1]["pass1"] == ["关于明天上午的安排", "具体会议安排都定好了。"]

    subs = sess.get_subtitles()
    assert [s.translated_text for s in subs] == [
        "第一件事已经全部讲清楚了。",
        "关于明天上午的具体会议安排都已经确定好了。",
    ]


def test_session_commit_and_tail_user_case2_multi_commit_plus_tail() -> None:
    """Case 2: u1+u2 -> [S1。, S2。 (both locked), S3开头 (tail)] + u3 -> [S1。, S2。, S3完整。]."""
    asr = _SeqASR(["src1", "src2", "src3"])
    mt = _ScriptedRefineMT(
        pass1_map={
            "src1": "第一件事确认了，第二件事",
            "src2": "也安排好了，至于第三件事",
            "src3": "明天下午再通知大家。",
        },
        refine_outputs=[
            "第一件事我们已经跟仰光那边的客户确认清楚了。第二件事仓库那边今天下午也已经按时发出了。至于第三件事",
            "至于第三件事，明天下午再统一通知大家。",
        ],
    )
    sess, _ = _new_listen_session(asr, mt)
    base = time.perf_counter()
    for i in range(3):
        sess._process_dir_b_task(
            _DirBTask(utterance_id=sess._next_utterance_id(), segment=_make_wb_seg(1800.0), vad_ms=5.0, created_ts=base + i * 2.0)
        )

    assert len(mt.refine_calls) == 2
    assert mt.refine_calls[1]["locked_prev_context"] == "第二件事仓库那边今天下午也已经按时发出了。"
    subs = sess.get_subtitles()
    assert [s.translated_text for s in subs] == [
        "第一件事我们已经跟仰光那边的客户确认清楚了。",
        "第二件事仓库那边今天下午也已经按时发出了。",
        "至于第三件事，明天下午再统一通知大家。",
    ]


def test_session_commit_and_tail_respects_max_hops_cap() -> None:
    """Tail slides at most _refine_max_hops=2 times and stops looping afterward."""
    asr = _SeqASR(["a1", "a2", "a3", "a4"])
    mt = _ScriptedRefineMT(
        pass1_map={"a1": "第一半截", "a2": "第二半截", "a3": "第三半截", "a4": "第四完成。"},
        refine_outputs=[
            "第一句完整确认了。关于第二部分",  # hop 1 -> slides
            "第二句也完整确认了。关于第三部分",  # hop 2 -> reaches cap (2), next merge still allowed only while prev.refine_hops < 2
            "绝不应该再次被滑窗合并。",
        ],
    )
    sess, _ = _new_listen_session(asr, mt)
    base = time.perf_counter()
    for i in range(4):
        sess._process_dir_b_task(
            _DirBTask(utterance_id=sess._next_utterance_id(), segment=_make_wb_seg(1500.0), vad_ms=5.0, created_ts=base + i * 2.0)
        )
    # Hop 1 (a1+a2 -> tail hop=1), Hop 2 (tail+a3 -> tail hop=2). On a4, prev.refine_hops==2 -> strictly capped!
    assert len(mt.refine_calls) == 2


def test_session_smart_merge_gate_locks_long_and_two_medium_complete_turns() -> None:
    # 1. Already-long complete turn (>=6.5s, ends with 。) NEVER merges
    asr = _SeqASR(["s1", "s2"])
    mt = _ScriptedRefineMT(
        pass1_map={
            "s1": "短残句开头",
            "s2": "这是一句持续七秒钟且表达完整的独立句子。",
        },
        refine_outputs=["不应该合并。"],
    )
    sess, _ = _new_listen_session(asr, mt)
    base = time.perf_counter()
    sess._process_dir_b_task(_DirBTask(utterance_id="u1", segment=_make_wb_seg(1500.0), vad_ms=5.0, created_ts=base))
    sess._process_dir_b_task(_DirBTask(utterance_id="u2", segment=_make_wb_seg(7000.0), vad_ms=5.0, created_ts=base + 7.2))
    assert len(mt.refine_calls) == 0
    assert len(sess.get_subtitles()) == 2

    # 2. Two medium complete turns (4.5s each, >18 tgt chars, both end with 。) NEVER merge
    asr2 = _SeqASR(["m1", "m2"])
    mt2 = _ScriptedRefineMT(
        pass1_map={
            "m1": "我们昨天已经把所有样品全部寄往仰光分公司了。",
            "m2": "客户收到之后表示对这次包装质量非常满意。",
        },
        refine_outputs=["不应该合并。"],
    )
    sess2, _ = _new_listen_session(asr2, mt2)
    sess2._process_dir_b_task(_DirBTask(utterance_id="u1", segment=_make_wb_seg(4500.0), vad_ms=5.0, created_ts=base))
    sess2._process_dir_b_task(_DirBTask(utterance_id="u2", segment=_make_wb_seg(4500.0), vad_ms=5.0, created_ts=base + 4.7))
    assert len(mt2.refine_calls) == 0
    assert len(sess2.get_subtitles()) == 2


def test_session_narrowband_preserves_noisy_asr_repair_in_pass2() -> None:
    """v0.4.7: Narrowband degraded_fallback=True MUST pass noisy_asr_repair=True into Pass-2 refine!"""
    prim = _SeqASR(["nb1", "nb2"])
    sec = _SeqASR(["should_never_run", "should_never_run"])
    mt = _ScriptedRefineMT(
        pass1_map={"nb1": "这些小小的考验", "nb2": "都在神明的掌管之下。"},
        refine_outputs=["这些小小的考验都在神明的掌管之下。"],
    )
    sess, _ = _new_listen_session(prim, mt, secondary=sec)
    base = time.perf_counter()
    for i in range(2):
        sess._process_dir_b_task(
            _DirBTask(utterance_id=sess._next_utterance_id(), segment=_make_nb_seg(2000.0), vad_ms=5.0, created_ts=base + i * 2.1)
        )

    assert sec.calls == 0  # Narrowband skip still active
    assert len(mt.refine_calls) == 1
    assert mt.refine_calls[0]["noisy_asr_repair"] is True


def test_session_pass1_overlong_auto_resplit_and_chronological_insert_after() -> None:
    overlong = (
        "那件事我们已经全部核实清楚了，消息确实是从仰光那边发过来的。"
        "老师也说了明天上午会给大家重新详细解释一遍。"
        "至于下午的具体安排"
    )
    asr = _SeqASR(["long_my_src", "next_my_src"])
    mt = _ScriptedRefineMT(
        pass1_map={
            "long_my_src": overlong,
            "next_my_src": "大家准时到场就行。",
        },
        refine_outputs=["至于下午的具体安排，大家准时到场就行。"],
    )
    sess, events = _new_listen_session(asr, mt)
    base = time.perf_counter()

    # Turn 1 (>48 chars): Pass-1 auto-splits into 3 cards (2 locked + 1 sliding tail) in 0ms!
    sess._process_dir_b_task(
        _DirBTask(utterance_id=sess._next_utterance_id(), segment=_make_wb_seg(8500.0), vad_ms=5.0, created_ts=base)
    )
    subs_after_1 = sess.get_subtitles()
    assert [s.translated_text for s in subs_after_1] == [
        "那件事我们已经全部核实清楚了，消息确实是从仰光那边发过来的。",
        "老师也说了明天上午会给大家重新详细解释一遍。",
        "至于下午的具体安排",
    ]
    # Earlier 2 split cards are LOCKED; only tail card enters Pass-2 when Turn 2 arrives!
    sess._process_dir_b_task(
        _DirBTask(utterance_id=sess._next_utterance_id(), segment=_make_wb_seg(1800.0), vad_ms=5.0, created_ts=base + 2.0)
    )
    assert len(mt.refine_calls) == 1
    assert mt.refine_calls[0]["pass1"] == ["至于下午的具体安排", "大家准时到场就行。"]
    assert mt.refine_calls[0]["locked_prev_context"] == "老师也说了明天上午会给大家重新详细解释一遍。"
    assert [s.translated_text for s in sess.get_subtitles()] == [
        "那件事我们已经全部核实清楚了，消息确实是从仰光那边发过来的。",
        "老师也说了明天上午会给大家重新详细解释一遍。",
        "至于下午的具体安排，大家准时到场就行。",
    ]


def test_record_subtitle_insert_after_id_preserves_chronological_order_with_live_u3() -> None:
    """Replacing [u_1, u_2] with [new_1, new_2] while u_3 already exists yields exact [new_1, new_2, u_3]."""
    sess, _ = _new_listen_session(_SeqASR([]), _ScriptedRefineMT({}, []))
    for uid, txt in (("u_1", "一"), ("u_2", "二"), ("u_3", "三")):
        sess._record_subtitle(
            SubtitleRecord(
                utterance_id=uid,
                direction=Direction.DIR_B_MY_TO_ZH,
                speaker="Caller",
                source_text=txt,
                translated_text=txt,
            )
        )

    # Atomic replace u_1, u_2 -> new_1, then insert_after_id=new_1 -> new_2
    sess._record_subtitle(
        SubtitleRecord(
            utterance_id="new_1",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="新1",
            translated_text="新1。",
            replaces_ids=("u_1", "u_2"),
            is_refined=True,
        )
    )
    sess._record_subtitle(
        SubtitleRecord(
            utterance_id="new_2",
            direction=Direction.DIR_B_MY_TO_ZH,
            speaker="Caller",
            source_text="新2",
            translated_text="新2",
            is_refined=True,
            insert_after_id="new_1",
        )
    )
    assert [s.utterance_id for s in sess.get_subtitles()] == ["new_1", "new_2", "u_3"]
    assert "torch" not in sys.modules
