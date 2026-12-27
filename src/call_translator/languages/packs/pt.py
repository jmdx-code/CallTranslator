"""Isolated LanguagePack for Portuguese (pt)."""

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


class PortugueseRulePack(LanguageRulePack):
    """Isolated rules for Portuguese (PT) — NFC diacritic & punctuation normalization."""

    lang_code = "pt"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_PT_ASR = make_qwen3_asr_spec("Portuguese")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_PT_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_pt_br_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="pt",
    name_zh="葡萄牙语",
    native_name="Português",
    profile=LanguageProfile(
        code="pt",
        name_zh="葡萄牙语",
        native_name="Português",
        hy_mt2_name="Portuguese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_pt_br_onnx",),
        qwen3_asr_lang="Portuguese",
        word_order="SVO",
        vad_hangover_silence_ms=430,
        vad_max_utterance_ms=7200,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存葡萄牙语人声",
        espeak_lang="pt-br",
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
        notes_zh="葡萄牙语 SVO 语序连读自然，适配巴西与欧洲葡语口语节奏",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Portuguese",
        hy_mt2_lang_zh="葡萄牙语",
        nllb_code="por_Latn",
        system_hint="",
        user_prompt_hint="兼顾巴西与欧洲葡萄牙语口语表达，译文准确自然。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:obrigado por assistir|inscreva-se no canal|legendas por .+)[.!?\s]*$",
        ),
        filler_tokens=("é", "hm", "tipo"),
    ),
    rule_pack=PortugueseRulePack(),
    crisp_flores_code="por_latn",
    crisp_flores_id=1188,
    crisp_lang_arg="lang_1187",
    glossary_filename="pt.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="葡萄牙语",
        peer_asr=_PT_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_PT_TTS,
        tts_label="Piper-CPU",
    ),
)
