"""Isolated LanguagePack for Russian (ru).

High-resource language: single Qwen3-ASR-0.6B (no Dual-ASR waste), Cyrillic NFC &
guillemet normalization, and Piper ONNX CPU TTS (0 VRAM).
"""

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


class RussianRulePack(LanguageRulePack):
    """Isolated rules for Russian (RU) — NFC Cyrillic normalization & guillemet cleanup."""

    lang_code = "ru"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("«", '"').replace("»", '"')
        return clean_tts_punctuation(s)


_RU_ASR = make_qwen3_asr_spec("Russian")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_RU_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_ru_ru_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="ru",
    name_zh="俄语",
    native_name="Русский",
    profile=LanguageProfile(
        code="ru",
        name_zh="俄语",
        native_name="Русский",
        hy_mt2_name="Russian",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_ru_ru_onnx",),
        qwen3_asr_lang="Russian",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7500,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存俄语人声",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=450,
        fast_hangover_ms=300,
        slow_hangover_ms=550,
        soft_max_s=9.0,
        hard_max_s=12.5,
        backtrack_window_s=2.1,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="俄语词长偏长且重音变化明显，保持稳定切句与西里尔 NFC 规整",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Russian",
        hy_mt2_lang_zh="俄语",
        nllb_code="rus_Cyrl",
        system_hint="",
        user_prompt_hint="准确传达俄语称谓与商务/日常口语语气，译文简洁流畅。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:спасибо за просмотр|подписывайтесь на канал)[.!?\s]*$",
        ),
        filler_tokens=("ну", "ээ", "мм"),
    ),
    rule_pack=RussianRulePack(),
    crisp_flores_code="rus_cyrl",
    crisp_flores_id=1288,
    crisp_lang_arg="lang_1287",
    glossary_filename="ru.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="俄语",
        peer_asr=_RU_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_RU_TTS,
        tts_label="Piper-CPU",
    ),
)
