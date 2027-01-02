"""Isolated LanguagePack for Swedish (sv) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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


class SwedishRulePack(LanguageRulePack):
    """Isolated rules for Swedish (SV)."""

    lang_code = 'sv'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_SV_CRISP_ARG = 'lang_1380'  # swe_latn (FLORES id=1381 -> CrispASR idx=1380)
_SV_OMNI_1B = make_crisp_omniasr_spec(_SV_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_SV_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_sv_se_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='sv',
    name_zh='瑞典语',
    native_name='Svenska',
    profile=LanguageProfile(
        code='sv',
        name_zh='瑞典语',
        native_name='Svenska',
        hy_mt2_name='Swedish',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_sv_se_onnx',),
        qwen3_asr_lang=None,
        word_order='SVO',
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7600,
        status="production",
        notes='OmniASR-CTC-1B Vulkan 极速识别 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='sv',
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
        notes_zh='瑞典语 SVO 语序清晰，音节节奏平稳，适配日常通话与新闻播报',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Swedish',
        hy_mt2_lang_zh='瑞典语',
        nllb_code='swe_Latn',
        system_hint="",
        user_prompt_hint='准确把握瑞典语复合词与日常口语习惯，译文自然流畅。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:tack för att ni tittade|glöm inte att prenumerera)[.!?\\s]*$',
        ),
        filler_tokens=('eh', 'alltså', 'liksom'),
    ),
    rule_pack=SwedishRulePack(),
    crisp_flores_code='swe_latn',
    crisp_flores_id=1381,
    crisp_lang_arg=_SV_CRISP_ARG,
    glossary_filename="sv.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='瑞典语',
        peer_omni_1b=_SV_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_SV_TTS,
        tts_label="Piper-CPU",
    ),
)
