"""Isolated LanguagePack for Malay (ms) — SEA Qwen3-ASR + Dual-ASR + MMS-ONNX CPU."""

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
    build_sea_dual_asr_recipes,
    clean_tts_punctuation,
    make_crisp_omniasr_spec,
    make_qwen3_asr_spec,
    split_latin_sentences,
)


class MalayRulePack(LanguageRulePack):
    """Isolated rules for Malay (MS)."""

    lang_code = "ms"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_MS_CRISP_ARG = "lang_1681"  # zsm_latn (FLORES id=1682 -> CrispASR idx=1681)
_MS_ASR = make_qwen3_asr_spec("Malay")
_MS_OMNI_1B = make_crisp_omniasr_spec(_MS_CRISP_ARG, size="1b")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_MS_TTS = LanguageTtsSpec(
    backend="mms_onnx",
    model_key="mms_tts_zlm_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="ms",
    name_zh="马来语",
    native_name="Bahasa Melayu",
    profile=LanguageProfile(
        code="ms",
        name_zh="马来语",
        native_name="Bahasa Melayu",
        hy_mt2_name="Malay",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="mms_tts",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("mms_tts_zlm_onnx",),
        qwen3_asr_lang="Malay",
        word_order="SVO",
        vad_hangover_silence_ms=440,
        vad_max_utterance_ms=7200,
        status="production",
        notes="东南亚语种：Qwen3-ASR（旗舰支持双路 OmniASR-1B 融合）+ Hy-MT2-7B + MMS-ONNX 0显存发音",
        espeak_lang="ms",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=440,
        fast_hangover_ms=290,
        slow_hangover_ms=530,
        soft_max_s=5.0,
        hard_max_s=7.5,
        backtrack_window_s=2.0,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.75,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="马来语 SVO 语序清晰，兼容马来西亚口语缩略词与英语混说",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Malay",
        hy_mt2_lang_zh="马来语",
        nllb_code="zsm_Latn",
        system_hint="",
        user_prompt_hint="兼容马来语口语缩略词（如 tak、nak、dah）与英语混说，译文自然准确。",
        dual_asr_fusion_eligible=True,
        hallucination_patterns=(
            r"^(?:terima kasih kerana menonton|jangan lupa subscribe)[.!?\s]*$",
        ),
        filler_tokens=("eh", "em", "hmm"),
    ),
    rule_pack=MalayRulePack(),
    crisp_flores_code="zsm_latn",
    crisp_flores_id=1682,
    crisp_lang_arg=_MS_CRISP_ARG,
    glossary_filename="ms.json",
    default_glossary_entries=(),
    recipes=build_sea_dual_asr_recipes(
        lang_zh="马来语",
        peer_asr=_MS_ASR,
        peer_omni_1b=_MS_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_MS_TTS,
        tts_label="MMS-CPU",
    ),
)
