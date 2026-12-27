"""Isolated LanguagePack for Spanish (es)."""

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


class SpanishRulePack(LanguageRulePack):
    """Isolated rules for Spanish (ES) — NFC diacritics & inverted punctuation cleanup."""

    lang_code = "es"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_ES_ASR = make_qwen3_asr_spec("Spanish")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_ES_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_es_es_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="es",
    name_zh="西班牙语",
    native_name="Español",
    profile=LanguageProfile(
        code="es",
        name_zh="西班牙语",
        native_name="Español",
        hy_mt2_name="Spanish",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_es_es_onnx",),
        qwen3_asr_lang="Spanish",
        word_order="SVO",
        vad_hangover_silence_ms=420,
        vad_max_utterance_ms=7200,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存西班牙语人声",
        espeak_lang="es",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=420,
        fast_hangover_ms=280,
        slow_hangover_ms=520,
        soft_max_s=8.8,
        hard_max_s=12.5,
        backtrack_window_s=2.0,
        min_speech_ms=350,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="西班牙语音节速率较快，采用快速自适应回溯断句避免长句积压",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Spanish",
        hy_mt2_lang_zh="西班牙语",
        nllb_code="spa_Latn",
        system_hint="",
        user_prompt_hint="兼顾拉美与西班牙口语习惯，译文准确流畅。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:gracias por ver el v[íi]deo|suscr[íi]bete al canal|subt[íi]tulos por .+)[.!?\s]*$",
        ),
        filler_tokens=("eh", "este", "mmm"),
    ),
    rule_pack=SpanishRulePack(),
    crisp_flores_code="spa_latn",
    crisp_flores_id=1355,
    crisp_lang_arg="lang_1354",
    glossary_filename="es.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="西班牙语",
        peer_asr=_ES_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_ES_TTS,
        tts_label="Piper-CPU",
    ),
)
