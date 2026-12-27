"""Isolated LanguagePack for Vietnamese (vi).

SEA mid-resource language: ultra tier enables Dual-ASR (Qwen3-ASR + OmniASR-CTC-1B) +
Hy-MT3-7B-IQ3 fusion; lite uses Qwen3-ASR + Hy-MT3-1.8B; Piper ONNX CPU TTS (0 VRAM).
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
    build_sea_dual_asr_recipes,
    clean_tts_punctuation,
    make_crisp_omniasr_spec,
    make_qwen3_asr_spec,
    split_latin_sentences,
)


class VietnameseRulePack(LanguageRulePack):
    """Isolated rules for Vietnamese (VI) — NFC tone diacritic preservation."""

    lang_code = "vi"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_VI_CRISP_ARG = "lang_1552"  # vie_latn (FLORES id=1553 -> CrispASR idx=1552)
_VI_ASR = make_qwen3_asr_spec("Vietnamese")
_VI_OMNI_1B = make_crisp_omniasr_spec(_VI_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_VI_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_vi_vn_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="vi",
    name_zh="越南语",
    native_name="Tiếng Việt",
    profile=LanguageProfile(
        code="vi",
        name_zh="越南语",
        native_name="Tiếng Việt",
        hy_mt2_name="Vietnamese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_vi_vn_onnx",),
        qwen3_asr_lang="Vietnamese",
        word_order="SVO",
        vad_hangover_silence_ms=440,
        vad_max_utterance_ms=7200,
        status="production",
        notes="东南亚中资源语种：旗舰档双路 ASR (OmniASR-CTC-1B) 融合 + Hy-MT3-7B，Piper CPU 0显存自然发音",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=440,
        fast_hangover_ms=290,
        slow_hangover_ms=530,
        soft_max_s=8.8,
        hard_max_s=12.5,
        backtrack_window_s=2.0,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.75,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="越南语声调密集且口语节奏明快，保持清晰切句与 NFC 声调字符规整",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Vietnamese",
        hy_mt2_lang_zh="越南语",
        nllb_code="vie_Latn",
        system_hint="",
        user_prompt_hint="注意越南语人称称谓与声调区分词义，译为自然通顺的口语。",
        dual_asr_fusion_eligible=True,
        hallucination_patterns=(
            r"^(?:cảm ơn các bạn đã theo dõi|hãy đăng ký kênh)[.!?\s]*$",
        ),
        filler_tokens=("ờ", "ừm", "à"),
    ),
    rule_pack=VietnameseRulePack(),
    crisp_flores_code="vie_latn",
    crisp_flores_id=1553,
    crisp_lang_arg=_VI_CRISP_ARG,
    glossary_filename="vi.json",
    default_glossary_entries=(),
    recipes=build_sea_dual_asr_recipes(
        lang_zh="越南语",
        peer_asr=_VI_ASR,
        peer_omni_1b=_VI_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_VI_TTS,
        tts_label="Piper-CPU",
    ),
)
