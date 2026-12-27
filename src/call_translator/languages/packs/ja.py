"""Isolated LanguagePack for Japanese (ja).

High-resource SOV language: single Qwen3-ASR-0.6B (no Dual-ASR waste), SOV clause-final
VAD protection to prevent cutting before sentence-final verbs/negations, and Kokoro CPU TTS.
"""

from __future__ import annotations

import re
import unicodedata

from ...core.types import QualityTier, UsageScenario
from ..base import (
    LanguageMtRules,
    LanguagePack,
    LanguageProfile,
    LanguageRulePack,
    LanguageTtsSpec,
    LanguageVadProfile,
)
from ._common import (
    SPACE_COLLAPSE_RE,
    VRAM_CPU_TTS_MIB,
    ZERO_WIDTH_RE,
    build_high_resource_recipes,
    make_qwen3_asr_spec,
)

_CJK_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])")
_JA_COMPLETE_ENDINGS: tuple[str, ...] = (
    "。",
    "！",
    "？",
    "!",
    "?",
    "お願いします",
    "ください",
    "ませんでした",
    "ました",
    "でした",
    "ません",
    "ですよ",
    "ますよ",
    "ですね",
    "ますね",
    "です",
    "ます",
    "ない",
    "たい",
    "だよ",
    "だね",
)
_JA_DANGLING_SUFFIXES: tuple[str, ...] = (
    "けれども",
    "けれど",
    "ので",
    "のに",
    "て",
    "が",
    "を",
    "は",
    "に",
    "で",
    "と",
    "、",
)
_JA_INTERNAL_TERM_RE = re.compile(r"(?:。|！|？|!|\?|ください|ませんでした|ました|でした|ません|です|ます)")


def _ja_is_dangling(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 2:
        return False
    if any(s.endswith(end) for end in _JA_COMPLETE_ENDINGS):
        return False
    return any(s.endswith(suf) for suf in _JA_DANGLING_SUFFIXES)


def _ja_split_last_boundary(text: str) -> tuple[str, str] | None:
    s = (text or "").strip()
    best: tuple[str, str] | None = None
    for m in _JA_INTERNAL_TERM_RE.finditer(s):
        cut = m.end()
        left = s[:cut].strip()
        right = s[cut:].strip()
        if len(left) >= 4 and len(right) >= 6:
            best = (left, right)
    return best


class JapaneseRulePack(LanguageRulePack):
    """Isolated rules for Japanese (JA) — SOV-friendly fullwidth punctuation & pause normalization."""

    lang_code = "ja"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = (text or "").strip()
        if not s:
            return []
        parts = [p.strip() for p in _CJK_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def join_carried_text(self, prefix: str, next_text: str) -> str:
        p = (prefix or "").strip()
        n = (next_text or "").strip()
        if not p:
            return n
        if not n:
            return p
        return f"{p}{n}"

    def split_at_clause_boundary(self, text: str) -> tuple[str, str] | None:
        return _ja_split_last_boundary(text)

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        s = (text or "").strip()
        if not s:
            return ("", "")
        if not _ja_is_dangling(s):
            return (s, "")
        boundary = _ja_split_last_boundary(s)
        if boundary is not None:
            return boundary
        return ("", s)

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", text or ""))
        s = s.replace("\u3000", " ")
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()


_JA_ASR = make_qwen3_asr_spec("Japanese")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_JA_TTS = LanguageTtsSpec(
    backend="kokoro_onnx",
    model_key="kokoro_82m_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
    voice_id="jf_alpha",
)

LANGUAGE_PACK = LanguagePack(
    code="ja",
    name_zh="日语",
    native_name="日本語",
    profile=LanguageProfile(
        code="ja",
        name_zh="日语",
        native_name="日本語",
        hy_mt2_name="Japanese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="kokoro_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("kokoro_82m_onnx",),
        qwen3_asr_lang="Japanese",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8000,
        status="production",
        notes="高资源 SOV 语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Kokoro CPU 0显存日语人声",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=500,
        fast_hangover_ms=340,
        slow_hangover_ms=600,
        soft_max_s=9.2,
        hard_max_s=12.5,
        backtrack_window_s=2.2,
        min_speech_ms=360,
        sov_clause_guard=True,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="日语 SOV 语序谓语与否定词在句尾，开启句尾保护窗口防止提前切句",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Japanese",
        hy_mt2_lang_zh="日语",
        nllb_code="jpn_Jpan",
        system_hint="",
        user_prompt_hint="注意日语敬语、省略主语及句尾否定表达，译为自然口语中文或得体日语。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:ご視聴ありがとうございました|チャンネル登録お願いします|お疲れ様でした)[。！!.]*$",
        ),
        filler_tokens=("えーと", "あのー", "えっと"),
    ),
    rule_pack=JapaneseRulePack(),
    crisp_flores_code="jpn_jpan",
    crisp_flores_id=632,
    crisp_lang_arg="lang_631",
    glossary_filename="ja.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="日语",
        peer_asr=_JA_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_JA_TTS,
        tts_label="Kokoro-CPU",
    ),
)
