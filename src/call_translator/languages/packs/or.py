"""Isolated LanguagePack for Odia (or) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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

_OR_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\u0964\u0965])\s*")


class OdiaRulePack(LanguageRulePack):
    """Isolated rules for Odia (OR)."""

    lang_code = 'or'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _OR_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_OR_CRISP_ARG = 'lang_1136'  # ory_orya (FLORES id=1137 -> CrispASR idx=1136)
_OR_OMNI_1B = make_crisp_omniasr_spec(_OR_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_OR_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_or_in_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='or',
    name_zh='奥里亚语',
    native_name='ଓଡ଼ିଆ',
    profile=LanguageProfile(
        code='or',
        name_zh='奥里亚语',
        native_name='ଓଡ଼ିଆ',
        hy_mt2_name='Odia',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_or_in_onnx',),
        qwen3_asr_lang=None,
        word_order='SOV',
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes='SOV 语种：OmniASR-CTC-1B Vulkan 极速识别 + SOV句尾保护 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='or',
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
        notes_zh='奥里亚语属严格 SOV 语序并使用句号（।），动词与否定词尾位于句末，开启 SOV 句尾保护',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Odia',
        hy_mt2_lang_zh='奥里亚语',
        nllb_code='ory_Orya',
        system_hint="",
        user_prompt_hint='注意奥里亚语 SOV 语序与日常敬语，译文准确自然。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:ଦେଖିଥିବାରୁ ଧନ୍ୟବାଦ|ଚ୍ୟାନେଲକୁ ସବସ୍କ୍ରାଇବ କରନ୍ତୁ)[.!?\\u0964\\s]*$',
        ),
        filler_tokens=('ମାନେ', 'ହଁ', 'ଆଚ୍ଛା'),
    ),
    rule_pack=OdiaRulePack(),
    crisp_flores_code='ory_orya',
    crisp_flores_id=1137,
    crisp_lang_arg=_OR_CRISP_ARG,
    glossary_filename="or.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='奥里亚语',
        peer_omni_1b=_OR_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_OR_TTS,
        tts_label="Piper-CPU",
    ),
)
