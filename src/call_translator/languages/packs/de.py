"""Isolated LanguagePack for German (de)."""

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


class GermanRulePack(LanguageRulePack):
    """Isolated rules for German (DE) — NFC umlaut/eszett preservation & German quote cleanup."""

    lang_code = "de"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u201e", '"').replace("\u201a", "'").replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_DE_ASR = make_qwen3_asr_spec("German")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_DE_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_de_de_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="de",
    name_zh="德语",
    native_name="Deutsch",
    profile=LanguageProfile(
        code="de",
        name_zh="德语",
        native_name="Deutsch",
        hy_mt2_name="German",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_de_de_onnx",),
        qwen3_asr_lang="German",
        word_order="SVO",
        vad_hangover_silence_ms=460,
        vad_max_utterance_ms=7800,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 高清德语人声",
        espeak_lang="de",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=460,
        fast_hangover_ms=310,
        slow_hangover_ms=560,
        soft_max_s=9.0,
        hard_max_s=12.5,
        backtrack_window_s=2.2,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="德语从句及可分动词常居句尾，略微放宽断句缓冲避免截断框型结构",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="German",
        hy_mt2_lang_zh="德语",
        nllb_code="deu_Latn",
        system_hint="",
        user_prompt_hint="注意德语框型结构与句尾可分动词/否定词，准确译出完整句意。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:vielen dank fürs zuschauen|danke fürs zuschauen|untertitel von .+)[.!?\s]*$",
        ),
        filler_tokens=("äh", "ähm", "hm"),
    ),
    rule_pack=GermanRulePack(),
    crisp_flores_code="deu_latn",
    crisp_flores_id=367,
    crisp_lang_arg="lang_366",
    glossary_filename="de.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="德语",
        peer_asr=_DE_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_DE_TTS,
        tts_label="Piper-CPU",
    ),
)
