"""Per-language isolated rule packs and minimal-model language registry."""

from __future__ import annotations

import re
import unicodedata

from ..text.burmese_numbers import (
    expand_burmese_numbers_and_tags,
    merge_burmese_syllables,
    split_burmese_clauses,
)
from .base import LanguageProfile, LanguageRulePack, ModelDownloadPlan


class ChineseRulePack(LanguageRulePack):
    """Isolated rules for Simplified Chinese (ZH)."""

    lang_code = "zh"

    def split_clauses(self, text: str) -> list[str]:
        from ..engines.translator import split_zh_sentences

        return split_zh_sentences(text)

    def preprocess_for_mt(self, text: str, protected_terms: set[str] | None = None) -> str:
        from ..engines.translator import normalize_colloquial_zh

        return normalize_colloquial_zh(text, protected_terms=protected_terms)


class BurmeseRulePack(LanguageRulePack):
    """Isolated rules for Burmese / Myanmar (MY) — SOV-safe splitting & number verbalization."""

    lang_code = "my"

    def postprocess_asr(self, raw_text: str) -> str:
        return merge_burmese_syllables(raw_text)

    def split_clauses(self, text: str) -> list[str]:
        return split_burmese_clauses(text)

    def prepare_for_tts(self, text: str) -> str:
        return expand_burmese_numbers_and_tags(text)


class DefaultRulePack(LanguageRulePack):
    """Safe, non-interfering rule pack for any generic / unspecialized language."""

    def __init__(self, lang_code: str):
        self.lang_code = lang_code


_SPACE_COLLAPSE_RE = re.compile(r"\s+")
_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
_BASIC_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ABBREV_END_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_CJK_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])")
_KO_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s*")
_TH_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?ฯ])\s+|\n+")


def _split_latin_sentences(text: str) -> list[str]:
    s = _SPACE_COLLAPSE_RE.sub(" ", (text or "")).strip()
    if not s:
        return []
    raw_parts = [p.strip() for p in _BASIC_SENTENCE_SPLIT_RE.split(s) if p.strip()]
    merged: list[str] = []
    for part in raw_parts:
        if merged and _ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged or [s]


def _clean_tts_punctuation(text: str) -> str:
    """Strip zero-width characters and normalize curly quotes/dashes without altering numbers/currencies."""
    s = _ZERO_WIDTH_RE.sub("", text or "")
    s = (
        s.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("\u2026", "...")
    )
    return _SPACE_COLLAPSE_RE.sub(" ", s).strip()


class EnglishRulePack(LanguageRulePack):
    """Isolated rules for English (EN)."""

    lang_code = "en"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return _split_latin_sentences(text)

    def prepare_for_tts(self, text: str) -> str:
        return _clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


class ThaiRulePack(LanguageRulePack):
    """Isolated rules for Thai (TH) — preserves Thai script & repetition mark 'ๆ'."""

    lang_code = "th"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        s = re.sub(r"\s+ๆ", "ๆ", s)
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = (text or "").strip()
        if not s:
            return []
        parts = [p.strip() for p in _TH_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", text or ""))
        s = re.sub(r"\s+ๆ", "ๆ", s)
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()


class VietnameseRulePack(LanguageRulePack):
    """Isolated rules for Vietnamese (VI) — NFC tone diacritic preservation."""

    lang_code = "vi"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return _split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return _clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


class JapaneseRulePack(LanguageRulePack):
    """Isolated rules for Japanese (JA) — SOV-friendly fullwidth punctuation & pause normalization."""

    lang_code = "ja"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = (text or "").strip()
        if not s:
            return []
        parts = [p.strip() for p in _CJK_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", text or ""))
        s = s.replace("\u3000", " ")
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()


class KoreanRulePack(LanguageRulePack):
    """Isolated rules for Korean (KO) — NFC Hangul syllable normalization & SOV splitting."""

    lang_code = "ko"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        s = _SPACE_COLLAPSE_RE.sub(" ", unicodedata.normalize("NFC", text or "")).strip()
        if not s:
            return []
        parts = [p.strip() for p in _KO_SENTENCE_SPLIT_RE.split(s) if p.strip()]
        return parts or [s]

    def prepare_for_tts(self, text: str) -> str:
        return _clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


class IndonesianRulePack(LanguageRulePack):
    """Isolated rules for Indonesian (ID)."""

    lang_code = "id"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return _split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        return _clean_tts_punctuation(unicodedata.normalize("NFC", text or ""))


class RussianRulePack(LanguageRulePack):
    """Isolated rules for Russian (RU) — NFC Cyrillic normalization & guillemet cleanup."""

    lang_code = "ru"

    def postprocess_asr(self, raw_text: str) -> str:
        s = unicodedata.normalize("NFC", _ZERO_WIDTH_RE.sub("", raw_text or ""))
        return _SPACE_COLLAPSE_RE.sub(" ", s).strip()

    def split_clauses(self, text: str) -> list[str]:
        return _split_latin_sentences(unicodedata.normalize("NFC", text or ""))

    def prepare_for_tts(self, text: str) -> str:
        s = unicodedata.normalize("NFC", text or "")
        s = s.replace("«", '"').replace("»", '"')
        return _clean_tts_punctuation(s)


# Registry of languages ordered by real-machine readiness & zero-extra-ASR/MT cost.
# Every new language must pass >=80% real-audio blind verification before moving to "production".
LANGUAGE_PROFILES: dict[str, LanguageProfile] = {
    "zh": LanguageProfile(
        code="zh",
        name_zh="中文（普通话）",
        native_name="简体中文",
        hy_mt2_name="Chinese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="kokoro_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("kokoro_82m_onnx",),
        qwen3_asr_lang="Chinese",
        word_order="SVO",
        vad_hangover_silence_ms=650,
        vad_max_utterance_ms=9000,
        status="production",
        notes="主力母语：Qwen3-ASR-0.6B-Q8_0 + Hy-MT2-1.8B-Q4_K_M 已真机验证",
    ),
    "my": LanguageProfile(
        code="my",
        name_zh="缅甸语",
        native_name="မြန်မာဘာသာ",
        hy_mt2_name="Burmese",
        asr_backend="myanmar_conformer_ctc",
        mt_backend="hy_mt2",
        tts_backend="f5_myanmar",
        asr_model_keys=("freococo_myanmar_asr",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("f5_myanmar_tts", "vocos_mel_24khz"),
        qwen3_asr_lang=None,
        word_order="SOV",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=9000,
        status="production",
        notes="已真机验证：freococo Conformer CTC + SOV安全断句 + Hy-MT2直译 + F5-Myanmar-TTS",
    ),
    "en": LanguageProfile(
        code="en",
        name_zh="英语",
        native_name="English",
        hy_mt2_name="English",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_en_us_onnx",),
        qwen3_asr_lang="English",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7000,
        status="production",
        notes="零额外ASR/MT模型：直接复用 Qwen3-ASR + Hy-MT2，仅需按需下载 ~60MB Piper 英语语音包",
    ),
    "th": LanguageProfile(
        code="th",
        name_zh="泰语",
        native_name="ภาษาไทย",
        hy_mt2_name="Thai",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="mms_tts",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("mms_tts_tha",),
        qwen3_asr_lang="Thai",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7500,
        status="production",
        notes="零额外ASR/MT模型：Qwen3-ASR + Hy-MT2 原生高准度支持泰语，按需挂 ~140MB 泰语TTS",
    ),
    "vi": LanguageProfile(
        code="vi",
        name_zh="越南语",
        native_name="Tiếng Việt",
        hy_mt2_name="Vietnamese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_vi_vn_onnx",),
        qwen3_asr_lang="Vietnamese",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7000,
        status="production",
        notes="零额外ASR/MT模型：直接复用 Qwen3-ASR + Hy-MT2，按需挂 ~60MB Piper 越南语语音包",
    ),
    "ja": LanguageProfile(
        code="ja",
        name_zh="日语",
        native_name="日本語",
        hy_mt2_name="Japanese",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="kokoro_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("kokoro_82m_onnx",),
        qwen3_asr_lang="Japanese",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8000,
        status="production",
        notes="零额外ASR/MT模型：Qwen3-ASR + Hy-MT2 日语高准度，SOV语序采用更宽松断句窗口",
    ),
    "ko": LanguageProfile(
        code="ko",
        name_zh="韩语",
        native_name="한국어",
        hy_mt2_name="Korean",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="mms_tts",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("mms_tts_kor",),
        qwen3_asr_lang="Korean",
        word_order="SOV",
        vad_hangover_silence_ms=500,
        vad_max_utterance_ms=8000,
        status="production",
        notes="零额外ASR/MT模型：Qwen3-ASR + Hy-MT2 韩语高准度，SOV语序独立VAD配置",
    ),
    "id": LanguageProfile(
        code="id",
        name_zh="印尼语",
        native_name="Bahasa Indonesia",
        hy_mt2_name="Indonesian",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_id_id_onnx",),
        qwen3_asr_lang="Indonesian",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7000,
        status="production",
        notes="零额外ASR/MT模型：直接复用 Qwen3-ASR + Hy-MT2，按需挂 ~60MB Piper 印尼语语音包",
    ),
    "ru": LanguageProfile(
        code="ru",
        name_zh="俄语",
        native_name="Русский",
        hy_mt2_name="Russian",
        asr_backend="qwen3_asr",
        mt_backend="hy_mt2",
        tts_backend="piper_onnx",
        asr_model_keys=("qwen3_asr_0_6b_gguf",),
        mt_model_keys=("hy_mt2_1_8b_gguf",),
        tts_model_keys=("piper_ru_ru_onnx",),
        qwen3_asr_lang="Russian",
        word_order="SVO",
        vad_hangover_silence_ms=450,
        vad_max_utterance_ms=7500,
        status="production",
        notes="零额外ASR/MT模型：直接复用 Qwen3-ASR + Hy-MT2，按需挂 ~60MB Piper 俄语语音包",
    ),
}

_RULE_PACKS: dict[str, LanguageRulePack] = {
    "zh": ChineseRulePack(),
    "my": BurmeseRulePack(),
    "en": EnglishRulePack(),
    "th": ThaiRulePack(),
    "vi": VietnameseRulePack(),
    "ja": JapaneseRulePack(),
    "ko": KoreanRulePack(),
    "id": IndonesianRulePack(),
    "ru": RussianRulePack(),
}


def get_language_profile(code: str) -> LanguageProfile:
    key = (code or "").strip().lower()
    if key not in LANGUAGE_PROFILES:
        raise KeyError(f"Unsupported language code: {code!r}")
    return LANGUAGE_PROFILES[key]


def get_rule_pack(code: str) -> LanguageRulePack:
    key = (code or "").strip().lower()
    if key in _RULE_PACKS:
        return _RULE_PACKS[key]
    return DefaultRulePack(key or "generic")


def list_languages(*, include_tier1: bool = True) -> list[LanguageProfile]:
    if include_tier1:
        return list(LANGUAGE_PROFILES.values())
    return [p for p in LANGUAGE_PROFILES.values() if p.status == "production"]


def compute_required_models(
    local_lang: str,
    remote_lang: str,
    *,
    listen_only: bool = False,
) -> ModelDownloadPlan:
    """Compute the exact minimal deduplicated models needed for a language pair & mode.

    - In listen_only mode: ONLY remote ASR + shared MT (zero local ASR, zero TTS).
    - In bidirectional mode: local ASR + remote ASR + shared MT + remote TTS.
    """
    loc = get_language_profile(local_lang)
    rem = get_language_profile(remote_lang)

    ordered: list[str] = []

    def _add(keys: tuple[str, ...]) -> None:
        for k in keys:
            if k not in ordered:
                ordered.append(k)

    _add(rem.asr_model_keys)
    _add(rem.mt_model_keys)
    if not listen_only:
        _add(loc.asr_model_keys)
        _add(loc.mt_model_keys)
        _add(rem.tts_model_keys)

    return ModelDownloadPlan(
        src_lang=loc.code,
        tgt_lang=rem.code,
        listen_only=listen_only,
        required_model_keys=tuple(ordered),
    )
