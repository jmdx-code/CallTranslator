"""Isolated LanguagePack for Italian (it)."""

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


class ItalianRulePack(LanguageRulePack):
    """Isolated rules for Italian (IT) — NFC accent & guillemet cleanup."""

    lang_code = "it"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_IT_ASR = make_qwen3_asr_spec("Italian")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_IT_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_it_it_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="it",
    name_zh="意大利语",
    native_name="Italiano",
    profile=LanguageProfile(
        code="it",
        name_zh="意大利语",
        native_name="Italiano",
        hy_mt2_name="Italian",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_it_it_onnx",),
        qwen3_asr_lang="Italian",
        word_order="SVO",
        vad_hangover_silence_ms=420,
        vad_max_utterance_ms=7200,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存意大利语人声",
        espeak_lang="it",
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
        notes_zh="意大利语元音清晰、语速明快，自适应断句流畅切分长句",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Italian",
        hy_mt2_lang_zh="意大利语",
        nllb_code="ita_Latn",
        system_hint="",
        user_prompt_hint="保留意大利语口语语气与礼貌称谓，译文自然地道。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:grazie per la visione|iscriviti al canale|sottotitoli a cura di .+)[.!?\s]*$",
        ),
        filler_tokens=("ehm", "allora", "cioè"),
    ),
    rule_pack=ItalianRulePack(),
    crisp_flores_code="ita_latn",
    crisp_flores_id=611,
    crisp_lang_arg="lang_610",
    glossary_filename="it.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="意大利语",
        peer_asr=_IT_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_IT_TTS,
        tts_label="Piper-CPU",
    ),
)
