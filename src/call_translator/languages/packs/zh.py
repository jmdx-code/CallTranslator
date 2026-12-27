"""Isolated LanguagePack for Simplified Chinese (zh)."""

from __future__ import annotations

import re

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
    VRAM_CPU_TTS_MIB,
    build_high_resource_recipes,
    make_qwen3_asr_spec,
)

_ZH_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])")
_ZH_FILLER_DEHUA_RE = re.compile(r"(这个|那个|这样|这里|这方面|这边|那边)的话[，,\s]*")
_ZH_COLLOQUIAL_XING_RE = re.compile(r"(^|[。！？!?\s])行([，,。！？!?]|$)")
_ZH_SHORT_MEITINGQING_RE = re.compile(r"^没听清([？?]?)$")


class ChineseRulePack(LanguageRulePack):
    """Isolated rules for Simplified Chinese (ZH)."""

    lang_code = "zh"

    def split_clauses(self, text: str) -> list[str]:
        s = (text or "").strip()
        if not s:
            return []
        parts = [p.strip() for p in _ZH_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def preprocess_for_mt(self, text: str, protected_terms: set[str] | None = None) -> str:
        s = (text or "").strip()
        if not s:
            return ""
        protected = protected_terms or set()
        s = _ZH_FILLER_DEHUA_RE.sub(r"\1", s)
        s = _ZH_COLLOQUIAL_XING_RE.sub(r"\1好的\2", s)
        s = _ZH_SHORT_MEITINGQING_RE.sub("你没有听清楚吗？", s)
        if "纯本地" not in protected:
            s = s.replace("纯本地", "完全本地运行")
        if "缅文" not in protected:
            s = s.replace("缅文", "缅甸语文字")
        return s


_ZH_ASR = make_qwen3_asr_spec("Chinese")
_ZH_TTS = LanguageTtsSpec(
    backend="kokoro_onnx",
    model_key="kokoro_82m_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
    voice_id="zf_xiaobei",
)

LANGUAGE_PACK = LanguagePack(
    code="zh",
    name_zh="中文（普通话）",
    native_name="简体中文",
    profile=LanguageProfile(
        code="zh",
        name_zh="中文（普通话）",
        native_name="简体中文",
        hy_mt2_name="Chinese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="kokoro_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("kokoro_82m_onnx",),
        qwen3_asr_lang="Chinese",
        word_order="SVO",
        vad_hangover_silence_ms=650,
        vad_max_utterance_ms=9000,
        status="production",
        notes="主力母语：Qwen3-ASR-0.6B-Q8_0 + Hy-MT3-7B/1.8B 已真机验证",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=600,
        fast_hangover_ms=380,
        slow_hangover_ms=700,
        soft_max_s=9.2,
        hard_max_s=12.8,
        backtrack_window_s=2.2,
        min_speech_ms=350,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh="中文麦克风自然停顿偏长，保留较宽松尾音缓冲避免提前截断",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Chinese",
        hy_mt2_lang_zh="中文",
        nllb_code="zho_Hans",
        system_hint="",
        user_prompt_hint="",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:谢谢观看|感谢收看|请订阅点赞|字幕由.*提供)[。！!.]*$",
        ),
        filler_tokens=("嗯", "啊", "呃"),
    ),
    rule_pack=ChineseRulePack(),
    crisp_flores_code="cmn_hans",
    crisp_flores_id=306,
    crisp_lang_arg="lang_305",
    glossary_filename="zh.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="中文",
        peer_asr=_ZH_ASR,
        user_asr=_ZH_ASR,
        tts=_ZH_TTS,
        tts_label="Kokoro-CPU",
    ),
)
