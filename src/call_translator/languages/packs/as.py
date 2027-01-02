"""Isolated LanguagePack for Assamese (as) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

from __future__ import annotations

import re
import unicodedata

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
    build_omniasr_primary_recipes,
    clean_tts_punctuation,
    make_crisp_omniasr_spec,
    make_qwen3_asr_spec,
)

_AS_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u0964\u0965])\s*")


class AssameseRulePack(LanguageRulePack):
    """Isolated rules for Assamese (AS)."""

    lang_code = 'as'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _AS_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_AS_CRISP_ARG = 'lang_81'  # asm_beng (FLORES id=82 -> CrispASR idx=81)
_AS_OMNI_1B = make_crisp_omniasr_spec(_AS_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_AS_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_as_in_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='as',
    name_zh='阿萨姆语',
    native_name='অসমীয়া',
    profile=LanguageProfile(
        code='as',
        name_zh='阿萨姆语',
        native_name='অসমীয়া',
        hy_mt2_name='Assamese',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_as_in_onnx',),
        qwen3_asr_lang=None,
        word_order='SOV',
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes='SOV 语种：OmniASR-CTC-1B Vulkan 极速识别 + SOV句尾保护 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='as',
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
        notes_zh='阿萨姆语属严格 SOV 语序并使用孟加拉-阿萨姆文句号（।），兼顾印英混说，开启 SOV 句尾保护',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Assamese',
        hy_mt2_lang_zh='阿萨姆语',
        nllb_code='asm_Beng',
        system_hint="",
        user_prompt_hint='注意阿萨姆语 SOV 语序及口语常见英语借词，译文准确流畅。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:চোৱাৰ বাবে ধন্যবাদ|চেনেলটো চাবস্ক্ৰাইব কৰক)[.!?\\u0964\\s]*$',
        ),
        filler_tokens=('মানে', 'হয়', 'বাৰু'),
    ),
    rule_pack=AssameseRulePack(),
    crisp_flores_code='asm_beng',
    crisp_flores_id=82,
    crisp_lang_arg=_AS_CRISP_ARG,
    glossary_filename="as.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='阿萨姆语',
        peer_omni_1b=_AS_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_AS_TTS,
        tts_label="Piper-CPU",
    ),
)
