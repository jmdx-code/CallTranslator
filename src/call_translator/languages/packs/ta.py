"""Isolated LanguagePack for Tamil (ta) — SOV guard + OmniASR-1B Vulkan + Piper CPU."""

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


class TamilRulePack(LanguageRulePack):
    """Isolated rules for Tamil (TA) — NFC vowel-sign preservation & SOV splitting."""

    lang_code = "ta"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_TA_CRISP_ARG = "lang_1391"  # tam_taml (FLORES id=1392 -> CrispASR idx=1391)
_TA_OMNI_1B = make_crisp_omniasr_spec(_TA_CRISP_ARG, size="1b")
_TA_OMNI_300M = make_crisp_omniasr_spec(_TA_CRISP_ARG, size="300m")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_TA_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_ta_in_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="ta",
    name_zh="泰米尔语",
    native_name="தமிழ்",
    profile=LanguageProfile(
        code="ta",
        name_zh="泰米尔语",
        native_name="தமிழ்",
        hy_mt2_name="Tamil",
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_llm_1b_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_ta_in_onnx",),
        qwen3_asr_lang=None,
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes="SOV 语种：OmniASR-1B Vulkan 识别 + SOV句尾保护 + Hy-MT3-7B/1.8B + Piper CPU 人声",
        espeak_lang="ta",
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
        notes_zh="泰米尔语属严格 SOV 语序，动词与人称否定词尾在句末，开启句尾保护窗口",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Tamil",
        hy_mt2_lang_zh="泰米尔语",
        nllb_code="tam_Taml",
        system_hint="",
        user_prompt_hint="注意泰米尔语 SOV 语序及日常口语与书面语差异，译文自然准确。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:பார்த்ததற்கு நன்றி|சேனலை சப்ஸ்கிரைப் செய்யுங்கள்)[.!?\s]*$",
        ),
        filler_tokens=("அதாவது", "சரி"),
    ),
    rule_pack=TamilRulePack(),
    crisp_flores_code="tam_taml",
    crisp_flores_id=1392,
    crisp_lang_arg=_TA_CRISP_ARG,
    glossary_filename="ta.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh="泰米尔语",
        peer_omni_1b=_TA_OMNI_1B,
        peer_omni_300m=_TA_OMNI_300M,
        user_asr=_ZH_USER_ASR,
        tts=_TA_TTS,
        tts_label="Piper-CPU",
    ),
)
