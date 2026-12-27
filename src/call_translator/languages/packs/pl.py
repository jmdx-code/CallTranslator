"""Isolated LanguagePack for Polish (pl)."""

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


class PolishRulePack(LanguageRulePack):
    """Isolated rules for Polish (PL) — NFC diacritics & quote cleanup."""

    lang_code = "pl"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u201e", '"').replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_PL_ASR = make_qwen3_asr_spec("Polish")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_PL_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_pl_pl_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="pl",
    name_zh="波兰语",
    native_name="Polski",
    profile=LanguageProfile(
        code="pl",
        name_zh="波兰语",
        native_name="Polski",
        hy_mt2_name="Polish",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_pl_pl_onnx",),
        qwen3_asr_lang="Polish",
        word_order="SVO",
        vad_hangover_silence_ms=440,
        vad_max_utterance_ms=7500,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存波兰语人声",
        espeak_lang="pl",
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
        notes_zh="波兰语辅音丛丰富，保持稳定切句与拉丁扩展字符 NFC 规整",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Polish",
        hy_mt2_lang_zh="波兰语",
        nllb_code="pol_Latn",
        system_hint="",
        user_prompt_hint="准确把握波兰语敬称（Pan/Pani）与动词时态，译文通顺自然。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:dziękuję za uwagę|dziękujemy za oglądanie|subskrybuj kanał|napisy stworzone przez .+)[.!?\s]*$",
        ),
        filler_tokens=("yyy", "eee", "no"),
    ),
    rule_pack=PolishRulePack(),
    crisp_flores_code="pol_latn",
    crisp_flores_id=1187,
    crisp_lang_arg="lang_1186",
    glossary_filename="pl.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="波兰语",
        peer_asr=_PL_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_PL_TTS,
        tts_label="Piper-CPU",
    ),
)
