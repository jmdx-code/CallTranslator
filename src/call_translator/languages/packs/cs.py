"""Isolated LanguagePack for Czech (cs)."""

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


class CzechRulePack(LanguageRulePack):
    """Isolated rules for Czech (CS) — NFC háček/čárka preservation & quote cleanup."""

    lang_code = "cs"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u201e", '"').replace("\u201a", "'")
        return clean_tts_punctuation(s)


_CS_ASR = make_qwen3_asr_spec("Czech")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_CS_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_cs_cz_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="cs",
    name_zh="捷克语",
    native_name="Čeština",
    profile=LanguageProfile(
        code="cs",
        name_zh="捷克语",
        native_name="Čeština",
        hy_mt2_name="Czech",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_cs_cz_onnx",),
        qwen3_asr_lang="Czech",
        word_order="SVO",
        vad_hangover_silence_ms=440,
        vad_max_utterance_ms=7500,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存捷克语人声",
        espeak_lang="cs",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=440,
        fast_hangover_ms=300,
        slow_hangover_ms=540,
        soft_max_s=8.8,
        hard_max_s=12.5,
        backtrack_window_s=2.0,
        min_speech_ms=350,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="捷克语 SVO 语序清晰，自适应断句兼顾新闻与日常口语",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Czech",
        hy_mt2_lang_zh="捷克语",
        nllb_code="ces_Latn",
        system_hint="",
        user_prompt_hint="保留捷克语礼貌敬称与自然口语表达，译文通顺简洁。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:děkuji za sledování|děkujeme za pozornost|titulky vytvořil .+)[.!?\s]*$",
        ),
        filler_tokens=("ehm", "no", "jako"),
    ),
    rule_pack=CzechRulePack(),
    crisp_flores_code="ces_latn",
    crisp_flores_id=282,
    crisp_lang_arg="lang_281",
    glossary_filename="cs.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="捷克语",
        peer_asr=_CS_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_CS_TTS,
        tts_label="Piper-CPU",
    ),
)
