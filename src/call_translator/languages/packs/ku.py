"""Isolated LanguagePack for Kurmanji Kurdish (ku) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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


class KurdishRulePack(LanguageRulePack):
    """Isolated rules for Kurmanji Kurdish (KU)."""

    lang_code = 'ku'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_KU_CRISP_ARG = 'lang_718'  # kmr_latn (FLORES id=719 -> CrispASR idx=718)
_KU_OMNI_1B = make_crisp_omniasr_spec(_KU_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_KU_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_ku_tr_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='ku',
    name_zh='库尔德语(北)',
    native_name='Kurmancî',
    profile=LanguageProfile(
        code='ku',
        name_zh='库尔德语(北)',
        native_name='Kurmancî',
        hy_mt2_name='Kurmanji Kurdish',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_ku_tr_onnx',),
        qwen3_asr_lang=None,
        word_order='SOV',
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes='SOV 语种：OmniASR-CTC-1B Vulkan 极速识别 + SOV句尾保护 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='ku',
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
        notes_zh='北库尔德语（Kurmancî）属伊朗语支 SOV 语序，动词居句尾，开启 SOV 句尾保护',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Kurmanji Kurdish',
        hy_mt2_lang_zh='库尔德语',
        nllb_code='kmr_Latn',
        system_hint="",
        user_prompt_hint='注意库尔德语（Kurmancî）SOV 语序与日常口语，译文准确自然。',
        target_only_prompt_hint='请严格使用拉丁字母（Kurmancî）输出库尔德语，不要使用阿拉伯字母。',
        target_only_prompt_hint_en='Output Kurmanji Kurdish strictly in Latin script (Kurmancî); do not use Arabic script.',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:spas ji bo temaşekirinê|bibin endam)[.!?\\s]*$',
        ),
        filler_tokens=('yanî', 'baş e', 'ê'),
    ),
    rule_pack=KurdishRulePack(),
    crisp_flores_code='kmr_latn',
    crisp_flores_id=719,
    crisp_lang_arg=_KU_CRISP_ARG,
    glossary_filename="ku.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='库尔德语(北)',
        peer_omni_1b=_KU_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_KU_TTS,
        tts_label="Piper-CPU",
    ),
)
