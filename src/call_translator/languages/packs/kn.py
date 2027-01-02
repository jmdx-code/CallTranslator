"""Isolated LanguagePack for Kannada (kn) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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


class KannadaRulePack(LanguageRulePack):
    """Isolated rules for Kannada (KN)."""

    lang_code = 'kn'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


_KN_CRISP_ARG = 'lang_645'  # kan_knda (FLORES id=646 -> CrispASR idx=645)
_KN_OMNI_1B = make_crisp_omniasr_spec(_KN_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_KN_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_kn_in_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='kn',
    name_zh='卡纳达语',
    native_name='ಕನ್ನಡ',
    profile=LanguageProfile(
        code='kn',
        name_zh='卡纳达语',
        native_name='ಕನ್ನಡ',
        hy_mt2_name='Kannada',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_kn_in_onnx',),
        qwen3_asr_lang=None,
        word_order='SOV',
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes='SOV 语种：OmniASR-CTC-1B Vulkan 极速识别 + SOV句尾保护 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='kn',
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
        notes_zh='卡纳达语属达罗毗荼语系严格 SOV 语序，动词否定尾位于句末，开启 SOV 句尾保护',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Kannada',
        hy_mt2_lang_zh='卡纳达语',
        nllb_code='kan_Knda',
        system_hint="",
        user_prompt_hint='注意卡纳达语 SOV 语序及日常口语敬称，译文准确流畅。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:ನೋಡಿದಕ್ಕಾಗಿ ಧನ್ಯವಾದಗಳು|ಚಾನಲ್\u200cಗೆ ಸಬ್\u200cಸ್ಕ್ರೈಬ್ ಮಾಡಿ)[.!?\\s]*$',
        ),
        filler_tokens=('ಅಂದ್ರೆ', 'ಸರಿ', 'ಹೌದು'),
    ),
    rule_pack=KannadaRulePack(),
    crisp_flores_code='kan_knda',
    crisp_flores_id=646,
    crisp_lang_arg=_KN_CRISP_ARG,
    glossary_filename="kn.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='卡纳达语',
        peer_omni_1b=_KN_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_KN_TTS,
        tts_label="Piper-CPU",
    ),
)
