"""Isolated LanguagePack for Georgian (ka) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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


class GeorgianRulePack(LanguageRulePack):
    """Isolated rules for Georgian (KA)."""

    lang_code = 'ka'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u201e", '"').replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_KA_CRISP_ARG = 'lang_649'  # kat_geor (FLORES id=650 -> CrispASR idx=649)
_KA_OMNI_1B = make_crisp_omniasr_spec(_KA_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_KA_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_ka_ge_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='ka',
    name_zh='格鲁吉亚语',
    native_name='ქართული',
    profile=LanguageProfile(
        code='ka',
        name_zh='格鲁吉亚语',
        native_name='ქართული',
        hy_mt2_name='Georgian',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_ka_ge_onnx',),
        qwen3_asr_lang=None,
        word_order='SOV',
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8200,
        status="production",
        notes='SOV 语种：OmniASR-CTC-1B Vulkan 极速识别 + SOV句尾保护 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='ka',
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
        notes_zh='格鲁吉亚语属南高加索语系 SOV 语序，复辅音密集，开启 SOV 句尾保护',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Georgian',
        hy_mt2_lang_zh='格鲁吉亚语',
        nllb_code='kat_Geor',
        system_hint="",
        user_prompt_hint='注意格鲁吉亚语 SOV 语序，并严格准确翻译数字、星期与时间表达（不可混淆日期或钟点）。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:მადლობა ყურებისთვის|გამოიწერეთ არხი)[.!?\\s]*$',
        ),
        filler_tokens=('ანუ', 'ხო', 'რა'),
    ),
    rule_pack=GeorgianRulePack(),
    crisp_flores_code='kat_geor',
    crisp_flores_id=650,
    crisp_lang_arg=_KA_CRISP_ARG,
    glossary_filename="ka.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='格鲁吉亚语',
        peer_omni_1b=_KA_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_KA_TTS,
        tts_label="Piper-CPU",
    ),
)
