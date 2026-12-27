"""Isolated LanguagePack for English (en).

High-resource language: single Qwen3-ASR-0.6B already achieves ~95%+, so Dual-ASR is
intentionally disabled to preserve VRAM and latency.
"""

from __future__ import annotations

import re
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


_EN_DANGLING_RE = re.compile(
    r"(?:,\s*$|\b(?:instead\s+of|because\s+of|in\s+order\s+to|and|but|or|because|that|to|of|in|for|with|if)\s*$)",
    re.IGNORECASE,
)


def _en_is_dangling(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 2:
        return False
    if s.endswith((".", "!", "?")):
        return False
    return bool(_EN_DANGLING_RE.search(s))


def _en_split_last_boundary(text: str) -> tuple[str, str] | None:
    parts = split_latin_sentences(text)
    if len(parts) < 2:
        return None
    tail = parts[-1].strip()
    comp = " ".join(parts[:-1]).strip()
    if len(comp) >= 4 and len(tail) >= 4:
        return (comp, tail)
    return None


class EnglishRulePack(LanguageRulePack):
    """Isolated rules for English (EN)."""

    lang_code = "en"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(text)

    def split_at_clause_boundary(self, text: str) -> tuple[str, str] | None:
        return _en_split_last_boundary(text)

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        s = (text or "").strip()
        if not s:
            return ("", "")
        if not _en_is_dangling(s):
            return (s, "")
        boundary = _en_split_last_boundary(s)
        if boundary is not None:
            return boundary
        return ("", s)

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_EN_ASR = make_qwen3_asr_spec("English")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_EN_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_en_us_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="en",
    name_zh="英语",
    native_name="English",
    profile=LanguageProfile(
        code="en",
        name_zh="英语",
        native_name="English",
        hy_mt2_name="English",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_en_us_onnx",),
        qwen3_asr_lang="English",
        word_order="SVO",
        vad_hangover_silence_ms=420,
        vad_max_utterance_ms=7000,
        status="production",
        notes="高资源语种：单路 Qwen3-ASR + Hy-MT3-7B/1.8B + Piper CPU 0显存自然发音",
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
        notes_zh="英语 SVO 语序连读较多，适度快速自适应断句兼顾快语速新闻与自然对话",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="English",
        hy_mt2_lang_zh="英语",
        nllb_code="eng_Latn",
        system_hint="",
        user_prompt_hint="保留专有名词、数字与口语语气，译文简洁地道。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:thank you(?: very much)? for watching|thanks for watching|please subscribe)[.!?\s]*$",
            r"^(?:subtitles by .+|captioned by .+)[.!?\s]*$",
        ),
        filler_tokens=("uh", "um", "hmm"),
    ),
    rule_pack=EnglishRulePack(),
    crisp_flores_code="eng_latn",
    crisp_flores_id=417,
    crisp_lang_arg="lang_416",
    glossary_filename="en.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="英语",
        peer_asr=_EN_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_EN_TTS,
        tts_label="Piper-CPU",
    ),
)
