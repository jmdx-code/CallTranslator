"""Isolated LanguagePack for Persian (fa) — SOV guard + ZWNJ preservation."""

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
    build_high_resource_recipes,
    make_qwen3_asr_spec,
)

# Preserve ZWNJ (\u200c) which is orthographically mandatory in Persian (e.g. "می‌خواهم")!
_FA_BAD_ZW_RE = re.compile(r"[\u200b\u200d\ufeff]")
_FA_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u061f\u061b])\s+")


def _normalize_persian_script(text: str) -> str:
    s = unicodedata.normalize("NFC", _FA_BAD_ZW_RE.sub("", text or ""))
    s = s.replace("\u064a", "\u06cc").replace("\u0643", "\u06a9").replace("\u0640", "")
    return SPACE_COLLAPSE_RE.sub(" ", s).strip()


class PersianRulePack(LanguageRulePack):
    """Isolated rules for Persian (FA) — preserves ZWNJ, normalizes Arabic yeh/kaf."""

    lang_code = "fa"

    def postprocess_asr(self, raw_text: str) -> str:
        return _normalize_persian_script(raw_text)

    def split_clauses(self, text: str) -> list[str]:
        s = _normalize_persian_script(text)
        if not s:
            return []
        parts = [p.strip() for p in _FA_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        s = _normalize_persian_script(text)
        s = (
            s.replace("\u00ab", '"')
            .replace("\u00bb", '"')
            .replace("\u201c", '"')
            .replace("\u201d", '"')
        )
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()


_FA_ASR = make_qwen3_asr_spec("Persian")
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_FA_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key="piper_fa_ir_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code="fa",
    name_zh="波斯语",
    native_name="فارسی",
    profile=LanguageProfile(
        code="fa",
        name_zh="波斯语",
        native_name="فارسی",
        hy_mt2_name="Persian",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("piper_fa_ir_onnx",),
        qwen3_asr_lang="Persian",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes="SOV 语种：单路 Qwen3-ASR + SOV句尾保护 + Hy-MT3-7B/1.8B + Piper CPU 波斯语人声",
        espeak_lang="fa",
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
        notes_zh="波斯语属 SOV 语序，复合动词结尾位于句末，开启句尾保护并保留半空格 ZWNJ",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Persian",
        hy_mt2_lang_zh="波斯语",
        nllb_code="pes_Arab",
        system_hint="",
        user_prompt_hint="注意波斯语 SOV 语序及口语缩略表达，译文自然准确。",
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            r"^(?:ممنون از تماشای شما|سپاس از همراهی شما|کانال را سابسکرایب کنید)[.!؟\s]*$",
        ),
        filler_tokens=("خب", "یعنی", "آره"),
    ),
    rule_pack=PersianRulePack(),
    crisp_flores_code="fas_arab",
    crisp_flores_id=436,
    crisp_lang_arg="lang_435",
    glossary_filename="fa.json",
    default_glossary_entries=(),
    recipes=build_high_resource_recipes(
        lang_zh="波斯语",
        peer_asr=_FA_ASR,
        user_asr=_ZH_USER_ASR,
        tts=_FA_TTS,
        tts_label="Piper-CPU",
    ),
)
