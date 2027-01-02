"""Isolated LanguagePack for Afrikaans (af) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

from __future__ import annotations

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
    split_latin_sentences,
)


class AfrikaansRulePack(LanguageRulePack):
    """Isolated rules for Afrikaans (AF)."""

    lang_code = 'af'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_AF_CRISP_ARG = 'lang_29'  # afr_latn (FLORES id=30 -> CrispASR idx=29)
_AF_OMNI_1B = make_crisp_omniasr_spec(_AF_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_AF_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_af_za_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='af',
    name_zh='南非荷兰语',
    native_name='Afrikaans',
    profile=LanguageProfile(
        code='af',
        name_zh='南非荷兰语',
        native_name='Afrikaans',
        hy_mt2_name='Afrikaans',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_af_za_onnx',),
        qwen3_asr_lang=None,
        word_order='V2',
        vad_hangover_silence_ms=460,
        vad_max_utterance_ms=7600,
        status="production",
        notes='OmniASR-CTC-1B Vulkan 极速识别 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='af',
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=460,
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
        notes_zh='南非荷兰语采用 V2 及双重否定（nie...nie）句末收尾结构，保留适度句尾缓冲',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Afrikaans',
        hy_mt2_lang_zh='南非荷兰语',
        nllb_code='afr_Latn',
        system_hint="",
        user_prompt_hint='准确理解南非荷兰语双重否定（nie...nie）及口语习惯，译文自然通顺。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:dankie dat jy gekyk het|onthou om in te teken)[.!?\\s]*$',
        ),
        filler_tokens=('uhm', 'mos', 'né'),
    ),
    rule_pack=AfrikaansRulePack(),
    crisp_flores_code='afr_latn',
    crisp_flores_id=30,
    crisp_lang_arg=_AF_CRISP_ARG,
    glossary_filename="af.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='南非荷兰语',
        peer_omni_1b=_AF_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_AF_TTS,
        tts_label="Piper-CPU",
    ),
)
