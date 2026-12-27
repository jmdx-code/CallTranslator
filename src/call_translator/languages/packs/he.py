"""Isolated LanguagePack for Hebrew (he) — OmniASR-1B Vulkan + Hy-MT2 + Piper CPU."""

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


class HebrewRulePack(LanguageRulePack):
    """Isolated rules for Hebrew (HE) — NFC normalization & clean RTL punctuation."""

    lang_code = "he"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_HE_CRISP_ARG = "lang_541"  # heb_hebr (FLORES id=542 -> CrispASR idx=541)
_HE_OMNI_1B = make_crisp_omniasr_spec(_HE_CRISP_ARG, size="1b")
_HE_OMNI_300M = make_crisp_omniasr_spec(_HE_CRISP_ARG, size="300m")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_HE_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_he_il_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="he",
    name_zh="希伯来语",
    native_name="עברית",
    profile=LanguageProfile(
        code="he",
        name_zh="希伯来语",
        native_name="עברית",
        hy_mt2_name="Hebrew",
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_llm_1b_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_he_il_onnx",),
        qwen3_asr_lang=None,
        word_order="SVO",
        vad_hangover_silence_ms=440,
        vad_max_utterance_ms=7500,
        status="production",
        notes="OmniASR-1B Vulkan 识别 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存希伯来语人声",
        espeak_lang="he",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=440,
        fast_hangover_ms=300,
        slow_hangover_ms=540,
        soft_max_s=5.1,
        hard_max_s=7.6,
        backtrack_window_s=2.0,
        min_speech_ms=350,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="希伯来语 SVO 语序紧凑，采用平稳自适应断句",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Hebrew",
        hy_mt2_lang_zh="希伯来语",
        nllb_code="heb_Hebr",
        system_hint="",
        user_prompt_hint="准确把握现代希伯来语口语与时态表达，译文自然准确。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:תודה שצפיתם|הירשמו לערוץ)[.!?\s]*$",
        ),
        filler_tokens=("אממ", "כאילו", "אז"),
    ),
    rule_pack=HebrewRulePack(),
    crisp_flores_code="heb_hebr",
    crisp_flores_id=542,
    crisp_lang_arg=_HE_CRISP_ARG,
    glossary_filename="he.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh="希伯来语",
        peer_omni_1b=_HE_OMNI_1B,
        peer_omni_300m=_HE_OMNI_300M,
        user_asr=_ZH_USER_ASR,
        tts=_HE_TTS,
        tts_label="Piper-CPU",
    ),
)
