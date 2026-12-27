"""Isolated LanguagePack for Filipino / Tagalog (tl) — SEA Qwen3-ASR + Dual-ASR + MMS-ONNX CPU."""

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


class FilipinoRulePack(LanguageRulePack):
    """Isolated rules for Filipino / Tagalog (TL)."""

    lang_code = "tl"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_TL_CRISP_ARG = "lang_1429"  # tgl_latn (FLORES id=1430 -> CrispASR idx=1429)
_TL_ASR = make_qwen3_asr_spec("Filipino")
_TL_OMNI_1B = make_crisp_omniasr_spec(_TL_CRISP_ARG, size="1b")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_TL_TTS = LanguageTtsSpec(
    backend="mms_onnx",
    model_key="mms_tts_tgl_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="tl",
    name_zh="菲律宾语",
    native_name="Filipino / Tagalog",
    profile=LanguageProfile(
        code="tl",
        name_zh="菲律宾语",
        native_name="Filipino / Tagalog",
        hy_mt2_name="Filipino",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="mms_tts",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("mms_tts_tgl_onnx",),
        qwen3_asr_lang="Filipino",
        word_order="VSO",
        vad_hangover_silence_ms=440,
        vad_max_utterance_ms=7200,
        status="production",
        notes="东南亚语种：Qwen3-ASR（旗舰支持双路 OmniASR-1B 融合）+ Hy-MT3-7B + MMS-ONNX 0显存发音",
        espeak_lang="tl",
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
        notes_zh="菲律宾语兼容他加禄语与英菲混说（Taglish），语速明快",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Filipino",
        hy_mt2_lang_zh="菲律宾语",
        nllb_code="tgl_Latn",
        system_hint="",
        user_prompt_hint="兼容菲律宾语（Tagalog）与英语混说（Taglish）及敬语词 po/opo，译文自然通顺。",
        dual_asr_fusion_eligible=True,
        hallucination_patterns=(
            r"^(?:maraming salamat sa panonood|huwag kalimutang mag-subscribe)[.!?\s]*$",
        ),
        filler_tokens=("ano", "eh", "parang"),
    ),
    rule_pack=FilipinoRulePack(),
    crisp_flores_code="tgl_latn",
    crisp_flores_id=1430,
    crisp_lang_arg=_TL_CRISP_ARG,
    glossary_filename="tl.json",
    default_glossary_entries=(),
    recipes=build_sea_dual_asr_recipes(
        lang_zh="菲律宾语",
        peer_asr=_TL_ASR,
        peer_omni_1b=_TL_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_TL_TTS,
        tts_label="MMS-CPU",
    ),
)
