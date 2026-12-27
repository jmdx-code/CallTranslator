"""Isolated LanguagePack for Urdu (ur) — SOV guard + OmniASR-1B Vulkan + Piper CPU."""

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
    build_omniasr_primary_recipes,
    make_crisp_omniasr_spec,
    make_qwen3_asr_spec,
)

# Preserve ZWNJ (\u200c) inside Urdu compounds while removing stray ZWSP/BOM/tatweel
_UR_BAD_ZW_RE = re.compile(r"[\u200b\u200d\ufeff]")
_UR_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u06d4\u061f\u061b])\s+")


class UrduRulePack(LanguageRulePack):
    """Isolated rules for Urdu (UR) — Nastaliq full-stop (۔) & question mark (؟) splitting."""

    lang_code = "ur"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _UR_BAD_ZW_RE.sub("", raw_text or "")).replace("\u0640", "")
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = self.postprocess_asr(text)
        if not s:
            return []
        parts = [p.strip() for p in _UR_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return self.postprocess_asr(text)


_UR_CRISP_ARG = "lang_1534"  # urd_arab (FLORES id=1535 -> CrispASR idx=1534)
_UR_OMNI_1B = make_crisp_omniasr_spec(_UR_CRISP_ARG, size="1b")
_UR_OMNI_300M = make_crisp_omniasr_spec(_UR_CRISP_ARG, size="300m")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_UR_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_ur_pk_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="ur",
    name_zh="乌尔都语",
    native_name="اردو",
    profile=LanguageProfile(
        code="ur",
        name_zh="乌尔都语",
        native_name="اردو",
        hy_mt2_name="Urdu",
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_llm_1b_gguf"),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_ur_pk_onnx",),
        qwen3_asr_lang=None,
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes="SOV 语种：OmniASR-1B Vulkan 识别 + SOV句尾保护 + Hy-MT2-7B/1.8B + Piper CPU 人声",
        espeak_lang="ur",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=500,
        fast_hangover_ms=340,
        slow_hangover_ms=600,
        soft_max_s=5.5,
        hard_max_s=8.2,
        backtrack_window_s=2.2,
        min_speech_ms=360,
        sov_clause_guard=True,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="乌尔都语属 SOV 语序，助动词与否定词位于句尾，开启句尾保护窗口",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Urdu",
        hy_mt2_lang_zh="乌尔都语",
        nllb_code="urd_Arab",
        system_hint="",
        user_prompt_hint="注意乌尔都语 SOV 语序、礼貌称谓及常见英语借词，译文自然准确。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:دیکھنے کا شکریہ|چینل کو سبسکرائب کریں)[.!؟\u06d4\s]*$",
        ),
        filler_tokens=("یعنی", "جی", "ہاں"),
    ),
    rule_pack=UrduRulePack(),
    crisp_flores_code="urd_arab",
    crisp_flores_id=1535,
    crisp_lang_arg=_UR_CRISP_ARG,
    glossary_filename="ur.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh="乌尔都语",
        peer_omni_1b=_UR_OMNI_1B,
        peer_omni_300m=_UR_OMNI_300M,
        user_asr=_ZH_USER_ASR,
        tts=_UR_TTS,
        tts_label="Piper-CPU",
    ),
)
