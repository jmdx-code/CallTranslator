"""Isolated LanguagePack for Greek (el) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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

_EL_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;;])\s+")


class GreekRulePack(LanguageRulePack):
    """Isolated rules for Greek (EL)."""

    lang_code = 'el'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _EL_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_EL_CRISP_ARG = 'lang_411'  # ell_grek (FLORES id=412 -> CrispASR idx=411)
_EL_OMNI_1B = make_crisp_omniasr_spec(_EL_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_EL_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_el_gr_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='el',
    name_zh='希腊语',
    native_name='Ελληνικά',
    profile=LanguageProfile(
        code='el',
        name_zh='希腊语',
        native_name='Ελληνικά',
        hy_mt2_name='Greek',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_el_gr_onnx',),
        qwen3_asr_lang=None,
        word_order='SVO',
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7600,
        status="production",
        notes='OmniASR-CTC-1B Vulkan 极速识别 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='el',
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=450,
        fast_hangover_ms=300,
        slow_hangover_ms=550,
        soft_max_s=9.0,
        hard_max_s=12.5,
        backtrack_window_s=2.1,
        min_speech_ms=360,
        sov_clause_guard=False,
        noise_floor_margin=1.8,
        vad_speech_threshold=0.45,
        vad_neg_threshold=0.30,
        notes_zh='希腊语语速较快、使用希腊分号问号（;/;），适配自然口语切分',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Greek',
        hy_mt2_lang_zh='希腊语',
        nllb_code='ell_Grek',
        system_hint="",
        user_prompt_hint='准确传达希腊语口语称谓与疑问语气，译文自然流畅。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:ευχαριστώ που παρακολουθήσατε|κάντε εγγραφή)[.!?;;\\s]*$',
        ),
        filler_tokens=('ε', 'λοιπόν', 'δηλαδή'),
    ),
    rule_pack=GreekRulePack(),
    crisp_flores_code='ell_grek',
    crisp_flores_id=412,
    crisp_lang_arg=_EL_CRISP_ARG,
    glossary_filename="el.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='希腊语',
        peer_omni_1b=_EL_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_EL_TTS,
        tts_label="Piper-CPU",
    ),
)
