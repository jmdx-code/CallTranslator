"""Isolated LanguagePack for Dutch (nl)."""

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


class DutchRulePack(LanguageRulePack):
    """Isolated rules for Dutch (NL)."""

    lang_code = "nl"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u201e", '"')
        return clean_tts_punctuation(s)


_NL_ASR = make_qwen3_asr_spec("Dutch")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_NL_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_nl_nl_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="nl",
    name_zh="荷兰语",
    native_name="Nederlands",
    profile=LanguageProfile(
        code="nl",
        name_zh="荷兰语",
        native_name="Nederlands",
        hy_mt2_name="Dutch",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_nl_nl_onnx",),
        qwen3_asr_lang="Dutch",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7600,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存荷兰语人声",
        espeak_lang="nl",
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
        notes_zh="荷兰语从句常采用 V2/动词后置，保留适度断句缓冲",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Dutch",
        hy_mt2_lang_zh="荷兰语",
        nllb_code="nld_Latn",
        system_hint="",
        user_prompt_hint="准确把握荷兰语从句动词与口语习惯，译文通顺自然。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:bedankt voor het kijken|abonneer je op het kanaal|ondertiteling door .+)[.!?\s]*$",
        ),
        filler_tokens=("eh", "uhm", "nou"),
    ),
    rule_pack=DutchRulePack(),
    crisp_flores_code="nld_latn",
    crisp_flores_id=1084,
    crisp_lang_arg="lang_1083",
    glossary_filename="nl.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="荷兰语",
        peer_asr=_NL_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_NL_TTS,
        tts_label="Piper-CPU",
    ),
)
