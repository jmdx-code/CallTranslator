"""Isolated LanguagePack for Hindi (hi) — SOV clause-final VAD guard enabled."""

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

_HI_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u0964\u0965])\s*")


class HindiRulePack(LanguageRulePack):
    """Isolated rules for Hindi (HI) — Devanagari NFC & danda (।) sentence splitting."""

    lang_code = "hi"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _HI_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_HI_ASR = make_qwen3_asr_spec("Hindi")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_HI_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_hi_in_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="hi",
    name_zh="印地语",
    native_name="हिन्दी",
    profile=LanguageProfile(
        code="hi",
        name_zh="印地语",
        native_name="हिन्दी",
        hy_mt2_name="Hindi",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_hi_in_onnx",),
        qwen3_asr_lang="Hindi",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes="SOV 语种：单路 Qwen3-ASR + SOV句尾保护 + Hy-MT2-7B/1.8B + Piper CPU 印地语人声",
        espeak_lang="hi",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=500,
        fast_hangover_ms=340,
        slow_hangover_ms=600,
        soft_max_s=5.5,
        hard_max_s=8.2,
        backtrack_window_s=2.2,
        min_speech_ms=360,
        sov_clause_guard=True,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="印地语属 SOV 语序，助动词与否定词位于句尾，开启句尾保护窗口",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Hindi",
        hy_mt2_lang_zh="印地语",
        nllb_code="hin_Deva",
        system_hint="",
        user_prompt_hint="注意印地语 SOV 语序与常见英语借词（Hinglish），译文自然通顺。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:देखने के लिए धन्यवाद|चैनल को सब्सक्राइब करें)[.!?\u0964\s]*$",
        ),
        filler_tokens=("उम्म", "अरे", "मतलब"),
    ),
    rule_pack=HindiRulePack(),
    crisp_flores_code="hin_deva",
    crisp_flores_id=549,
    crisp_lang_arg="lang_548",
    glossary_filename="hi.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="印地语",
        peer_asr=_HI_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_HI_TTS,
        tts_label="Piper-CPU",
    ),
)
