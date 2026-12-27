"""Strictly per-language isolated text rule dispatcher.

All callers needing language-specific ASR cleanup, hallucination filtering, clause
splitting, MT preprocessing, or TTS text preparation should route through these helpers
so rules from one language (e.g. Burmese number expansion or Chinese colloquial fixes)
can NEVER leak into another language.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..languages.base import LanguageMtRules, LanguageRulePack


def load_language_rule_pack(lang_code: str) -> "LanguageRulePack":
    """Return the isolated LanguageRulePack for ``lang_code``."""
    from ..languages.registry import get_rule_pack

    return get_rule_pack(lang_code)


def load_language_mt_rules(lang_code: str) -> "LanguageMtRules | None":
    """Return the isolated LanguageMtRules for ``lang_code``, or None if unsupported."""
    from ..languages.registry import get_language_pack

    try:
        return get_language_pack(lang_code).mt_rules
    except KeyError:
        return None


def postprocess_asr_for_lang(lang_code: str, raw_text: str) -> str:
    """Apply ONLY ``lang_code``'s isolated ASR post-processing and hallucination filter."""
    from ..languages.registry import get_language_pack, get_rule_pack

    try:
        pack = get_language_pack(lang_code)
        cleaned = pack.postprocess_asr(raw_text)
        return pack.filter_asr_hallucinations(cleaned)
    except KeyError:
        return get_rule_pack(lang_code).postprocess_asr(raw_text)


def split_clauses_for_lang(lang_code: str, text: str) -> list[str]:
    """Split clauses using ONLY ``lang_code``'s isolated rules."""
    from ..languages.registry import get_rule_pack

    return get_rule_pack(lang_code).split_clauses(text)


def preprocess_for_mt_for_lang(
    lang_code: str,
    text: str,
    protected_terms: set[str] | None = None,
) -> str:
    """Normalize text before MT using ONLY ``lang_code``'s isolated rules."""
    from ..languages.registry import get_rule_pack

    return get_rule_pack(lang_code).preprocess_for_mt(text, protected_terms=protected_terms)


def prepare_for_tts_for_lang(lang_code: str, text: str) -> str:
    """Prepare text for TTS using ONLY ``lang_code``'s isolated verbalization rules."""
    from ..languages.registry import get_rule_pack

    return get_rule_pack(lang_code).prepare_for_tts(text)


__all__ = [
    "load_language_mt_rules",
    "load_language_rule_pack",
    "postprocess_asr_for_lang",
    "prepare_for_tts_for_lang",
    "preprocess_for_mt_for_lang",
    "split_clauses_for_lang",
]
