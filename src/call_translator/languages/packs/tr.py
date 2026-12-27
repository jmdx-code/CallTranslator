"""Isolated LanguagePack for Turkish (tr) — SOV clause-final VAD guard enabled."""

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


_TR_DANGLING_RE = re.compile(
    r"(?:,\s*$|\b(?:ya\s+da|ve|ama|fakat|ancak|çünkü|için|ile|gibi|kadar|eğer|ki|veya|yerine|rağmen)\s*$)",
    re.IGNORECASE,
)


def _tr_is_dangling(text: str) -> bool:
    s = unicodedata.normalize("NFC", (text or "").strip())
    if len(s) < 2:
        return False
    if s.endswith((".", "!", "?")):
        return False
    return bool(_TR_DANGLING_RE.search(s))


def _tr_split_last_boundary(text: str) -> tuple[str, str] | None:
    parts = split_latin_sentences(unicodedata.normalize("NFC", text or ""))
    if len(parts) < 2:
        return None
    tail = parts[-1].strip()
    comp = " ".join(parts[:-1]).strip()
    if len(comp) >= 4 and len(tail) >= 4:
        return (comp, tail)
    return None


class TurkishRulePack(LanguageRulePack):
    """Isolated rules for Turkish (TR) — preserves dotted/dotless İ/ı NFC & SOV clauses."""

    lang_code = "tr"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def split_at_clause_boundary(self, text: str) -> tuple[str, str] | None:
        return _tr_split_last_boundary(text)

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        s = unicodedata.normalize("NFC", (text or "").strip())
        if not s:
            return ("", "")
        if not _tr_is_dangling(s):
            return (s, "")
        boundary = _tr_split_last_boundary(s)
        if boundary is not None:
            return boundary
        return ("", s)

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_TR_ASR = make_qwen3_asr_spec("Turkish")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_TR_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_tr_tr_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="tr",
    name_zh="土耳其语",
    native_name="Türkçe",
    profile=LanguageProfile(
        code="tr",
        name_zh="土耳其语",
        native_name="Türkçe",
        hy_mt2_name="Turkish",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_tr_tr_onnx",),
        qwen3_asr_lang="Turkish",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes="SOV 黏着语种：单路 Qwen3-ASR + SOV句尾保护 + Hy-MT3-7B/1.8B + Piper CPU 人声",
        espeak_lang="tr",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=500,
        fast_hangover_ms=340,
        slow_hangover_ms=600,
        soft_max_s=9.2,
        hard_max_s=12.5,
        backtrack_window_s=2.2,
        min_speech_ms=360,
        sov_clause_guard=True,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="土耳其语属严格 SOV 语序，动词否定与时态后缀位于句尾，开启句尾保护窗口",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Turkish",
        hy_mt2_lang_zh="土耳其语",
        nllb_code="tur_Latn",
        system_hint="",
        user_prompt_hint="注意土耳其语 SOV 语序及句尾动词否定/人称后缀，译文准确自然。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:izlediğiniz için teşekkürler|kanala abone olmayı unutmayın|altyazı .+)[.!?\s]*$",
        ),
        filler_tokens=("şey", "yani", "eee"),
    ),
    rule_pack=TurkishRulePack(),
    crisp_flores_code="tur_latn",
    crisp_flores_id=1501,
    crisp_lang_arg="lang_1500",
    glossary_filename="tr.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="土耳其语",
        peer_asr=_TR_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_TR_TTS,
        tts_label="Piper-CPU",
    ),
)
