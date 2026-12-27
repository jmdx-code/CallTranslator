"""Isolated LanguagePack for Bengali (bn) — SOV guard + OmniASR-1B Vulkan + Piper CPU."""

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
    build_omniasr_primary_recipes,
    clean_tts_punctuation,
    make_crisp_omniasr_spec,
    make_qwen3_asr_spec,
)

_BN_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u0964\u0965])\s*")


class BengaliRulePack(LanguageRulePack):
    """Isolated rules for Bengali (BN) — NFC & Bengali dari (।) sentence splitting."""

    lang_code = "bn"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _BN_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_BN_CRISP_ARG = "lang_140"  # ben_beng (FLORES id=141 -> CrispASR idx=140)
_BN_OMNI_1B = make_crisp_omniasr_spec(_BN_CRISP_ARG, size="1b")
_BN_OMNI_300M = make_crisp_omniasr_spec(_BN_CRISP_ARG, size="300m")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_BN_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_bn_bd_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="bn",
    name_zh="孟加拉语",
    native_name="বাংলা",
    profile=LanguageProfile(
        code="bn",
        name_zh="孟加拉语",
        native_name="বাংলা",
        hy_mt2_name="Bengali",
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_llm_1b_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_bn_bd_onnx",),
        qwen3_asr_lang=None,
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes="SOV 语种：OmniASR-1B Vulkan 识别 + SOV句尾保护 + Hy-MT3-7B/1.8B + Piper CPU 人声",
        espeak_lang="bn",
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
        notes_zh="孟加拉语属 SOV 语序，动词与否定词位于句尾，开启句尾保护窗口",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Bengali",
        hy_mt2_lang_zh="孟加拉语",
        nllb_code="ben_Beng",
        system_hint="",
        user_prompt_hint="注意孟加拉语 SOV 语序及口语敬称，译文自然通顺。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:দেখার জন্য ধন্যবাদ|চ্যানেলটি সাবস্ক্রাইব করুন)[.!?\u0964\s]*$",
        ),
        filler_tokens=("আচ্ছা", "মানে", "হুম"),
    ),
    rule_pack=BengaliRulePack(),
    crisp_flores_code="ben_beng",
    crisp_flores_id=141,
    crisp_lang_arg=_BN_CRISP_ARG,
    glossary_filename="bn.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh="孟加拉语",
        peer_omni_1b=_BN_OMNI_1B,
        peer_omni_300m=_BN_OMNI_300M,
        user_asr=_ZH_USER_ASR,
        tts=_BN_TTS,
        tts_label="Piper-CPU",
    ),
)
