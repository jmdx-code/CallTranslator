"""Isolated LanguagePack for French (fr)."""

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
    build_high_resource_recipes,
    clean_tts_punctuation,
    make_qwen3_asr_spec,
    split_latin_sentences,
)


class FrenchRulePack(LanguageRulePack):
    """Isolated rules for French (FR) — NFC diacritics & guillemet cleanup."""

    lang_code = "fr"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u00ab", '"').replace("\u00bb", '"').replace("\u202f", " ").replace("\u00a0", " ")
        return clean_tts_punctuation(s)


_FR_ASR = make_qwen3_asr_spec("French")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_FR_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_fr_fr_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="fr",
    name_zh="法语",
    native_name="Français",
    profile=LanguageProfile(
        code="fr",
        name_zh="法语",
        native_name="Français",
        hy_mt2_name="French",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_fr_fr_onnx",),
        qwen3_asr_lang="French",
        word_order="SVO",
        vad_hangover_silence_ms=430,
        vad_max_utterance_ms=7200,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存法语人声",
        espeak_lang="fr",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=430,
        fast_hangover_ms=290,
        slow_hangover_ms=530,
        soft_max_s=8.8,
        hard_max_s=12.5,
        backtrack_window_s=2.0,
        min_speech_ms=350,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="法语连诵平滑、语速偏快，采用紧凑自适应断句与 NFC 重音规整",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="French",
        hy_mt2_lang_zh="法语",
        nllb_code="fra_Latn",
        system_hint="",
        user_prompt_hint="保留法语敬称（vous/tu）与日常口语语气，译文自然地道。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:merci d['’]avoir regardé|n['’]oubliez pas de vous abonner)[.!?\s]*$",
        ),
        filler_tokens=("euh", "ben", "bah"),
    ),
    rule_pack=FrenchRulePack(),
    crisp_flores_code="fra_latn",
    crisp_flores_id=448,
    crisp_lang_arg="lang_447",
    glossary_filename="fr.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="法语",
        peer_asr=_FR_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_FR_TTS,
        tts_label="Piper-CPU",
    ),
)
