"""Isolated LanguagePack for Korean (ko).

High-resource SOV language: single Qwen3-ASR-0.6B (no Dual-ASR waste), SOV clause-final
VAD protection, and MMS-ONNX CPU TTS (0 VRAM).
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
    clean_tts_punctuation,
    make_qwen3_asr_spec,
)

_KO_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s*")
_KO_COMPLETE_ENDINGS: tuple[str, ...] = (
    ".",
    "!",
    "?",
    "。",
    "！",
    "？",
    "습니다",
    "ㅂ니다",
    "이에요",
    "해요",
    "예요",
    "어요",
    "아요",
    "세요",
    "지요",
    "네요",
    "군요",
    "까요",
    "나요",
    "죠",
    "요",
    "다",
)
_KO_DANGLING_SUFFIXES: tuple[str, ...] = (
    "는데",
    "지만",
    "에서",
    "고",
    "면",
    "을",
    "를",
    "은",
    "는",
    "에",
    ",",
)
_KO_INTERNAL_TERM_RE = re.compile(
    r"(?:[.!?。！？]|(?:습니다|이에요|해요|예요|어요|아요|세요)(?=\s+))"
)


def _ko_is_dangling(text: str) -> bool:
    s = unicodedata.normalize("NFC", (text or "").strip())
    if len(s) < 2:
        return False
    if any(s.endswith(end) for end in _KO_COMPLETE_ENDINGS):
        return False
    return any(s.endswith(suf) for suf in _KO_DANGLING_SUFFIXES)


def _ko_split_last_boundary(text: str) -> tuple[str, str] | None:
    s = unicodedata.normalize("NFC", (text or "").strip())
    best: tuple[str, str] | None = None
    for m in _KO_INTERNAL_TERM_RE.finditer(s):
        cut = m.end()
        left = s[:cut].strip()
        right = s[cut:].strip()
        if len(left) >= 4 and len(right) >= 6:
            best = (left, right)
    return best


class KoreanRulePack(LanguageRulePack):
    """Isolated rules for Korean (KO) — NFC Hangul syllable normalization & SOV splitting."""

    lang_code = "ko"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _KO_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def split_at_clause_boundary(self, text: str) -> tuple[str, str] | None:
        return _ko_split_last_boundary(text)

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        s = unicodedata.normalize("NFC", (text or "").strip())
        if not s:
            return ("", "")
        if not _ko_is_dangling(s):
            return (s, "")
        boundary = _ko_split_last_boundary(s)
        if boundary is not None:
            return boundary
        return ("", s)

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_KO_ASR = make_qwen3_asr_spec("Korean")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_KO_TTS = LanguageTtsSpec(
    backend="mms_onnx",
    model_key="mms_tts_kor_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="ko",
    name_zh="韩语",
    native_name="한국어",
    profile=LanguageProfile(
        code="ko",
        name_zh="韩语",
        native_name="한국어",
        hy_mt2_name="Korean",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="mms_tts",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("mms_tts_kor_onnx",),
        qwen3_asr_lang="Korean",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8000,
        status="production",
        notes="高资源 SOV 语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + MMS-ONNX CPU 0显存韩语发音",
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
        notes_zh="韩语 SOV 语序终结词尾与否定词位于句末，开启句尾保护防止截断",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Korean",
        hy_mt2_lang_zh="韩语",
        nllb_code="kor_Hang",
        system_hint="",
        user_prompt_hint="准确传达韩语敬语与句尾语气，保持口语通顺自然。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:시청해\s*주셔서\s*감사합니다|구독과\s*좋아요\s*부탁드립니다)[.!?\s]*$",
        ),
        filler_tokens=("음", "어", "그"),
    ),
    rule_pack=KoreanRulePack(),
    crisp_flores_code="kor_hang",
    crisp_flores_id=734,
    crisp_lang_arg="lang_733",
    glossary_filename="ko.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="韩语",
        peer_asr=_KO_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_KO_TTS,
        tts_label="MMS-CPU",
    ),
)
