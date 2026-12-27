"""Isolated LanguagePack for Ukrainian (uk) — OmniASR-1B Vulkan + Hy-MT2 + Piper CPU."""

from __future__ import annotations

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
    split_latin_sentences,
)


class UkrainianRulePack(LanguageRulePack):
    """Isolated rules for Ukrainian (UK) — Cyrillic NFC & guillemet cleanup."""

    lang_code = "uk"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_UK_CRISP_ARG = "lang_1527"  # ukr_cyrl (FLORES id=1528 -> CrispASR idx=1527)
_UK_OMNI_1B = make_crisp_omniasr_spec(_UK_CRISP_ARG, size="1b")
_UK_OMNI_300M = make_crisp_omniasr_spec(_UK_CRISP_ARG, size="300m")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_UK_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_uk_ua_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="uk",
    name_zh="乌克兰语",
    native_name="Українська",
    profile=LanguageProfile(
        code="uk",
        name_zh="乌克兰语",
        native_name="Українська",
        hy_mt2_name="Ukrainian",
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_llm_1b_gguf"),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_uk_ua_onnx",),
        qwen3_asr_lang=None,
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7600,
        status="production",
        notes="OmniASR-1B Vulkan 识别 + Hy-MT2-7B/1.8B 直译 + Piper CPU 高清乌克兰语人声",
        espeak_lang="uk",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=450,
        fast_hangover_ms=300,
        slow_hangover_ms=550,
        soft_max_s=5.2,
        hard_max_s=7.8,
        backtrack_window_s=2.1,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="乌克兰语 SVO 语序清晰，适配自然对话与快语速播客新闻",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Ukrainian",
        hy_mt2_lang_zh="乌克兰语",
        nllb_code="ukr_Cyrl",
        system_hint="",
        user_prompt_hint="准确传达乌克兰语称谓与日常口语语气，译文自然流畅。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:дякую за перегляд|підписуйтесь на канал)[.!?\s]*$",
        ),
        filler_tokens=("ну", "еее", "ммм"),
    ),
    rule_pack=UkrainianRulePack(),
    crisp_flores_code="ukr_cyrl",
    crisp_flores_id=1528,
    crisp_lang_arg=_UK_CRISP_ARG,
    glossary_filename="uk.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh="乌克兰语",
        peer_omni_1b=_UK_OMNI_1B,
        peer_omni_300m=_UK_OMNI_300M,
        user_asr=_ZH_USER_ASR,
        tts=_UK_TTS,
        tts_label="Piper-CPU",
    ),
)
