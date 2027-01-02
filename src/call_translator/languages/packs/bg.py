"""Isolated LanguagePack for Bulgarian (bg) — OmniASR-CTC-1B Vulkan + Hy-MT3 + Piper CPU."""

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


class BulgarianRulePack(LanguageRulePack):
    """Isolated rules for Bulgarian (BG)."""

    lang_code = 'bg'

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", ZERO_WIDTH_RE.sub("", raw_text or ""))
        return SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("\u201e", '"').replace("\u00ab", '"').replace("\u00bb", '"')
        return clean_tts_punctuation(s)


_BG_CRISP_ARG = 'lang_234'  # bul_cyrl (FLORES id=235 -> CrispASR idx=234)
_BG_OMNI_1B = make_crisp_omniasr_spec(_BG_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")
_BG_TTS = LanguageTtsSpec(
    backend="piper_onnx",
    model_key='piper_bg_bg_onnx',
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

LANGUAGE_PACK = LanguagePack(
    code='bg',
    name_zh='保加利亚语',
    native_name='Български',
    profile=LanguageProfile(
        code='bg',
        name_zh='保加利亚语',
        native_name='Български',
        hy_mt2_name='Bulgarian',
        asr_backend="crisp_omniasr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("crispasr_runtime", "omniasr_ctc_1b_v2_gguf"),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=('piper_bg_bg_onnx',),
        qwen3_asr_lang=None,
        word_order='SVO',
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7600,
        status="production",
        notes='OmniASR-CTC-1B Vulkan 极速识别 + Hy-MT3-7B/1.8B 直译 + Piper CPU 0显存人声',
        espeak_lang='bg',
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
        notes_zh='保加利亚语西里尔字母 SVO 语序，适配新闻与日常通话',
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name='Bulgarian',
        hy_mt2_lang_zh='保加利亚语',
        nllb_code='bul_Cyrl',
        system_hint="",
        user_prompt_hint='准确传达保加利亚语称谓与日常口语表达，译文流畅自然。',
        dual_asr_fusion_eligible=False,
        hallucination_patterns=(
            '^(?:благодаря за гледането|абонирайте се за канала)[.!?\\s]*$',
        ),
        filler_tokens=('ами', 'значи', 'ъъ'),
    ),
    rule_pack=BulgarianRulePack(),
    crisp_flores_code='bul_cyrl',
    crisp_flores_id=235,
    crisp_lang_arg=_BG_CRISP_ARG,
    glossary_filename="bg.json",
    default_glossary_entries=(),
    recipes=build_omniasr_primary_recipes(
        lang_zh='保加利亚语',
        peer_omni_1b=_BG_OMNI_1B,
        user_asr=_ZH_USER_ASR,
        tts=_BG_TTS,
        tts_label="Piper-CPU",
    ),
)
