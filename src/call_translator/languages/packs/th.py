"""Isolated LanguagePack for Thai (th).

SEA mid-resource language: ultra tier enables Dual-ASR (Qwen3-ASR + OmniASR-1B) +
Hy-MT2-7B-IQ3 fusion for noisy/fast Thai speech; balanced uses single Qwen3-ASR + 7B;
TTS uses MMS-ONNX CPU (0 VRAM).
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
    build_sea_dual_asr_recipes,
    make_crisp_omniasr_spec,
    make_qwen3_asr_spec,
)

_TH_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?ฯ])\s+|\n+")


class ThaiRulePack(LanguageRulePack):
    """Isolated rules for Thai (TH) — preserves Thai script & repetition mark 'ๆ'."""

    lang_code = "th"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        s = re.sub(r"\s+ๆ", "ๆ", s)
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = (text or "").strip()
        if not s:
            return []
        parts = [p.strip() for p in _TH_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", text or ""))
        s = re.sub(r"\s+ๆ", "ๆ", s)
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()


_TH_CRISP_ARG = "lang_1432"  # tha_thai (FLORES id=1433 -> CrispASR idx=1432)
_TH_ASR = make_qwen3_asr_spec("Thai")
_TH_OMNI_1B = make_crisp_omniasr_spec(_TH_CRISP_ARG, size="1b")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_TH_TTS = LanguageTtsSpec(
    backend="mms_onnx",
    model_key="mms_tts_tha_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="th",
    name_zh="泰语",
    native_name="ภาษาไทย",
    profile=LanguageProfile(
        code="th",
        name_zh="泰语",
        native_name="ภาษาไทย",
        hy_mt2_name="Thai",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="mms_tts",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("mms_tts_tha_onnx",),
        qwen3_asr_lang="Thai",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7500,
        status="production",
        notes="东南亚中资源语种：旗舰档支持双路 ASR (Qwen3 + OmniASR-1B) 融合，均衡档单路高性价比",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=440,
        fast_hangover_ms=290,
        slow_hangover_ms=540,
        soft_max_s=5.0,
        hard_max_s=7.8,
        backtrack_window_s=2.1,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.75,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="泰语无空格连写且口语语速较快，采用适中动态底噪门限与软回溯切句",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Thai",
        hy_mt2_lang_zh="泰语",
        nllb_code="tha_Thai",
        system_hint="",
        user_prompt_hint="注意泰语句末敬语词（ครับ/ค่ะ）与口语省略主语，译文通顺自然。",
        dual_asr_fusion_eligible=True,
        hallucination_patterns=(
            r"^(?:ขอบคุณที่รับชม|อย่าลืมกดติดตาม)[.!?\s]*$",
        ),
        filler_tokens=("เอ่อ", "อืม"),
    ),
    rule_pack=ThaiRulePack(),
    crisp_flores_code="tha_thai",
    crisp_flores_id=1433,
    crisp_lang_arg=_TH_CRISP_ARG,
    glossary_filename="th.json",
    default_glossary_entries=(),
    recipes=build_sea_dual_asr_recipes(
        lang_zh="泰语",
        peer_asr=_TH_ASR,
        peer_omni_1b=_TH_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_TH_TTS,
        tts_label="MMS-CPU",
    ),
)
