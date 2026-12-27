"""Isolated LanguagePack for Arabic (ar)."""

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

_AR_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u061f\u061b])\s+")


class ArabicRulePack(LanguageRulePack):
    """Isolated rules for Arabic (AR) — NFC normalization, Arabic question mark split & tatweel cleanup."""

    lang_code = "ar"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _AR_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "").replace("\u0640", "")
        return clean_tts_punctuation(s)


_AR_ASR = make_qwen3_asr_spec("Arabic")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_AR_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_ar_jo_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="ar",
    name_zh="阿拉伯语",
    native_name="العربية",
    profile=LanguageProfile(
        code="ar",
        name_zh="阿拉伯语",
        native_name="العربية",
        hy_mt2_name="Arabic",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_ar_jo_onnx",),
        qwen3_asr_lang="Arabic",
        word_order="VSO",
        vad_hangover_silence_ms=460,
        vad_max_utterance_ms=7800,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存阿拉伯语人声",
        espeak_lang="ar",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=460,
        fast_hangover_ms=300,
        slow_hangover_ms=560,
        soft_max_s=9.0,
        hard_max_s=12.5,
        backtrack_window_s=2.1,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="阿拉伯语兼容现代标准语与日常口语，保留清晰断句与 RTL 标点分句",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Arabic",
        hy_mt2_lang_zh="阿拉伯语",
        nllb_code="arb_Arab",
        system_hint="",
        user_prompt_hint="兼顾现代标准阿拉伯语及口语表达，译文自然准确。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:شكرا للمشاهدة|شكراً للمشاهدة|لا تنسوا الاشتراك في القناة)[.!؟\s]*$",
        ),
        filler_tokens=("يعني", "آه", "ممم"),
    ),
    rule_pack=ArabicRulePack(),
    crisp_flores_code="arb_arab",
    crisp_flores_id=73,
    crisp_lang_arg="lang_72",
    glossary_filename="ar.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="阿拉伯语",
        peer_asr=_AR_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_AR_TTS,
        tts_label="Piper-CPU",
    ),
)
