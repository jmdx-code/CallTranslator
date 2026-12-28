"""Isolated LanguagePack for Burmese / Myanmar (my).

All Burmese-specific rules (burmese_numbers TTS verbalization, syllable merging,
SOV clause splitting, Burmese default glossary entries, and Dual-ASR freococo +
OmniASR-CTC-1B recipes) live strictly in this pack and never affect any other language.
"""

from __future__ import annotations

import re

from ...core.types import GlossaryDirection, QualityTier, UsageScenario
from ...text.burmese_numbers import (
    expand_burmese_numbers_and_tags,
    merge_burmese_syllables,
    split_burmese_clauses,
)
from ..base import (
    LanguageAsrSpec,
    LanguageMtRules,
    LanguagePack,
    LanguageProfile,
    LanguageRulePack,
    LanguageTtsSpec,
    LanguageVadProfile,
)
from ._common import (
    VRAM_CPU_TTS_MIB,
    VRAM_F5_MYANMAR_ONNX_GPU_MIB,
    VRAM_FREOCOCO_CPU_MIB,
    build_recipe,
    make_crisp_omniasr_spec,
    make_mt_1_8b,
    make_mt_7b_iq3,
    make_qwen3_asr_spec,
)


# Valid Burmese sentence-final endings that MUST NOT be treated as dangling tails
_MY_COMPLETE_ENDINGS: tuple[str, ...] = (
    "မဟုတ်ပါဘူး",
    "ပါစေနဲ့",
    "တော်မူပါ",
    "လိုက်ပါ",
    "ပါတယ်",
    "ပါဘူး",
    "ပါစေ",
    "ပေးပါ",
    "စေနဲ့",
    "ပါနဲ့",
    "ပါ့မယ်",
    "မှာပါ",
    "တာပါ",
    "တယ်",
    "ဘူး",
    "လား",
    "မယ်",
    "နော်",
    "ဗျာ",
    "ရှင်",
    "ပါ",
    "။",
)

# Burmese clause-medial/dangling suffixes that CANNOT terminate a complete sentence (longest-first)
_MY_DANGLING_SUFFIXES: tuple[str, ...] = (
    "ဆိုတာကို",
    "သော်လည်း",
    "ပေမယ့်",
    "ကြောင့်",
    "အတွက်",
    "ဆိုရင်",
    "မယ့်",
    "မည့်",
    "သည့်",
    "လျှင်",
    "နှင့်",
    "ပြီး",
    "တဲ့",
    "သော",
    "တွင်",
    "ကို",
    "မှာ",
    "နဲ့",
    "ရင်",
    "လို့",
    "ဖို့",
    "ရန်",
    "က",
    "၌",
    "မှ",
    "၍",
    "၊",
)

# Clear Burmese internal sentence/clause terminators (longest-first) for splitting long glued utterances
_MY_INTERNAL_TERMINATORS: tuple[str, ...] = (
    "မဟုတ်ပါဘူး",
    "ပေးတော်မူပြီး",
    "တော်မူပြီး",
    "တော်မူပါ",
    "ပါစေနဲ့",
    "ပါတယ်",
    "ပါဘူး",
    "ပါစေ",
    "လိုက်ပါ",
    "။",
    "၊",
)

_MY_INTERNAL_TERM_RE = re.compile(
    "|".join(re.escape(tok) for tok in _MY_INTERNAL_TERMINATORS)
)
_MY_MIN_COMP_CHARS = 4
_MY_MIN_DANGLING_TAIL_CHARS = 8


def _my_is_dangling(text: str) -> bool:
    s = (text or "").strip()
    if len(s) < 2:
        return False
    for valid_end in _MY_COMPLETE_ENDINGS:
        if s.endswith(valid_end):
            return False
    for suffix in _MY_DANGLING_SUFFIXES:
        if s.endswith(suffix):
            # Guard against matching a lone 1-char particle as the entire string
            if len(suffix) == 1 and len(s) < 2:
                return False
            return True
    return False


def _my_split_last_clause_boundary(text: str) -> tuple[str, str] | None:
    s = (text or "").strip()
    if not s:
        return None
    best: tuple[str, str] | None = None
    for m in _MY_INTERNAL_TERM_RE.finditer(s):
        cut = m.end()
        left = s[:cut].strip()
        right = s[cut:].strip()
        if len(left) >= _MY_MIN_COMP_CHARS and len(right) >= _MY_MIN_DANGLING_TAIL_CHARS:
            best = (left, right)
    return best


class BurmeseRulePack(LanguageRulePack):
    """Isolated rules for Burmese / Myanmar (MY) — SOV-safe splitting & number verbalization."""

    lang_code = "my"

    def postprocess_asr(self, raw_text: str) -> str:
        return merge_burmese_syllables(raw_text)

    def split_clauses(self, text: str) -> list[str]:
        return split_burmese_clauses(text)

    def join_carried_text(self, prefix: str, next_text: str) -> str:
        p = (prefix or "").strip()
        n = (next_text or "").strip()
        if not p:
            return n
        if not n:
            return p
        return f"{p}{n}"

    def split_at_clause_boundary(self, text: str) -> tuple[str, str] | None:
        return _my_split_last_clause_boundary(text)

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        s = (text or "").strip()
        if not s:
            return ("", "")
        if not _my_is_dangling(s):
            return (s, "")
        boundary = _my_split_last_clause_boundary(s)
        if boundary is not None:
            return boundary
        return ("", s)

    def prepare_for_tts(self, text: str) -> str:
        return expand_burmese_numbers_and_tags(text)


_MY_CRISP_ARG = "lang_1019"  # mya_mymr (FLORES id=1020 -> CrispASR idx=1019)

_MY_FREOCOCO_CPU = LanguageAsrSpec(
    backend="myanmar_asr_onnx",
    model_key="myanmar_asr_onnx",
    device="cpu",
    vram_mib=VRAM_FREOCOCO_CPU_MIB,
)
_MY_OMNI_CTC_1B = make_crisp_omniasr_spec(_MY_CRISP_ARG)
_ZH_USER_ASR = make_qwen3_asr_spec("Chinese")

_MY_F5_TTS = LanguageTtsSpec(
    backend="f5_myanmar_onnx",
    model_key="f5_myanmar_onnx",
    device="gpu",
    vram_mib=VRAM_F5_MYANMAR_ONNX_GPU_MIB,
)
_MY_MMS_CPU_TTS = LanguageTtsSpec(
    backend="mms_onnx",
    model_key="mms_tts_mya_onnx",
    device="cpu",
    vram_mib=VRAM_CPU_TTS_MIB,
)

_MY_DEFAULT_GLOSSARY: tuple[tuple[str, str, str, bool, str], ...] = (
    ("清关费", "အကောက်ခွန်ရှင်းလင်းခ", GlossaryDirection.ZH_TO_MY.value, True, "清关费用"),
    ("确认单", "အတည်ပြုစာရွက်", GlossaryDirection.ZH_TO_MY.value, True, "确认单据"),
    ("型号A200", "မော်ဒယ် A200", GlossaryDirection.ZH_TO_MY.value, True, "型号 A200"),
    ("仰光", "ရန်ကုန်", GlossaryDirection.ZH_TO_MY.value, True, "仰光"),
    ("曼德勒", "မန္တလေး", GlossaryDirection.ZH_TO_MY.value, True, "曼德勒"),
    ("Yangon", "ရန်ကုန်", GlossaryDirection.EN_TO_MY.value, True, "仰光"),
    ("Mandalay", "မန္တလေး", GlossaryDirection.EN_TO_MY.value, True, "曼德勒"),
    ("Myanmar", "မြန်မာ", GlossaryDirection.EN_TO_MY.value, True, "缅甸"),
    ("China", "တရုတ်", GlossaryDirection.EN_TO_MY.value, True, "中国"),
    ("customs clearance", "အကောက်ခွန်ရှင်းလင်းခ", GlossaryDirection.EN_TO_MY.value, True, "清关"),
)

LANGUAGE_PACK = LanguagePack(
    code="my",
    name_zh="缅甸语",
    native_name="မြန်မာဘာသာ",
    profile=LanguageProfile(
        code="my",
        name_zh="缅甸语",
        native_name="မြန်မာဘာသာ",
        hy_mt2_name="Burmese",
        asr_backend="myanmar_conformer_ctc",
        mt_backend="hy_mt2",
        tts_backend="f5_myanmar",
        asr_model_keys=("myanmar_asr_onnx",),
        mt_model_keys=("hy_mt3_1_8b_gguf",),
        tts_model_keys=("f5_myanmar_onnx",),
        qwen3_asr_lang=None,
        word_order="SOV",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=9000,
        status="production",
        notes="旗舰双路互补 ASR (freococo CPU + OmniASR-CTC-1B 极速) + Hy-MT3-7B-IQ3 融合直译 + F5/MMS 发音",
    ),
    vad_profile=LanguageVadProfile(
        base_hangover_ms=460,
        fast_hangover_ms=300,
        slow_hangover_ms=540,
        soft_max_s=9.0,
        hard_max_s=12.5,
        backtrack_window_s=2.2,
        min_speech_ms=380,
        sov_clause_guard=True,
        noise_floor_margin=1.75,
        vad_speech_threshold=0.44,
        vad_neg_threshold=0.29,
        notes_zh="缅甸语属 SOV 语序且快语速视频常带配乐，开启句尾否定/动词保护与动态底噪跟踪",
    ),
    mt_rules=LanguageMtRules(
        hy_mt2_lang_name="Burmese",
        hy_mt2_lang_zh="缅甸语",
        nllb_code="mya_Mymr",
        system_hint="",
        user_prompt_hint="注意缅甸语为 SOV 语序，准确还原句尾否定词与敬语语气，保持口语自然。",
        dual_asr_fusion_eligible=True,
        hallucination_patterns=(
            r"^[\s၊။.,!?\-—]+$",
        ),
        filler_tokens=(),
    ),
    rule_pack=BurmeseRulePack(),
    crisp_flores_code="mya_mymr",
    crisp_flores_id=1020,
    crisp_lang_arg=_MY_CRISP_ARG,
    glossary_filename="my.json",
    default_glossary_entries=_MY_DEFAULT_GLOSSARY,
    narrowband_skip_secondary_asr=True,
    recipes={
        UsageScenario.LISTEN_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="双路互补识别 (freococo CPU + OmniASR-CTC-1B 极速) + Hy-MT3-7B-IQ3 (ngl=99) 全显存融合直译",
                summary_formula="freococo(CPU) + OmniASR-CTC-1B + Hy-MT3-7B-IQ3 (ngl=99)",
                peer_asr_primary=_MY_FREOCOCO_CPU,
                peer_asr_secondary=_MY_OMNI_CTC_1B,
                mt=make_mt_7b_iq3(n_gpu_layers=99, enable_dual_asr_fusion=True),
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="freococo(CPU 0显存) + Hy-MT3-1.8B (ngl=99) 轻量直译，低显存显卡也流畅",
                summary_formula="freococo(CPU) + Hy-MT3-1.8B (ngl=99)",
                peer_asr_primary=_MY_FREOCOCO_CPU,
                mt=make_mt_1_8b(n_gpu_layers=99),
            ),
        ),
        UsageScenario.BIDIRECTIONAL: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh="双路缅语识别 (freococo + OmniASR-CTC-1B) + Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + MMS-CPU 0显存发音",
                summary_formula="Qwen3-ASR(CPU) + freococo(CPU) + OmniASR-CTC-1B + Hy-MT3-7B-IQ3 (ngl=99) + MMS-CPU",
                peer_asr_primary=_MY_FREOCOCO_CPU,
                peer_asr_secondary=_MY_OMNI_CTC_1B,
                user_asr=_ZH_USER_ASR,
                mt=make_mt_7b_iq3(n_gpu_layers=99, enable_dual_asr_fusion=True),
                tts=_MY_MMS_CPU_TTS,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh="Qwen3-ASR(CPU) + freococo(CPU) + Hy-MT3-1.8B (ngl=99) + MMS-CPU 0显存发音",
                summary_formula="Qwen3-ASR(CPU) + freococo(CPU) + Hy-MT3-1.8B (ngl=99) + MMS-CPU",
                peer_asr_primary=_MY_FREOCOCO_CPU,
                user_asr=_ZH_USER_ASR,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=_MY_MMS_CPU_TTS,
            ),
        ),
        UsageScenario.SPEAK_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh="只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) 全显存 + F5-ONNX（显存<4.5G自动切 MMS-CPU）",
                summary_formula="Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + F5-ONNX",
                user_asr=_ZH_USER_ASR,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=_MY_F5_TTS,
                low_vram_tts_fallback=_MY_MMS_CPU_TTS,
                low_vram_tts_threshold_mib=4680,  # ~4.57 GiB (4645 MiB with F5 -> 3295 MiB with MMS-CPU, still ngl=99!)
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh="只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) + MMS-CPU 0显存发音",
                summary_formula="Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99) + MMS-CPU",
                user_asr=_ZH_USER_ASR,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=_MY_MMS_CPU_TTS,
            ),
        ),
    },
)
