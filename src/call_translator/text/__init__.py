"""Text normalization, directional glossary, isolated per-language rules, and echo guard."""

from .burmese_numbers import (
    expand_burmese_numbers_and_tags,
    int_to_burmese_words,
    merge_burmese_syllables,
    normalize_for_mms_tts,
    normalize_myanmar_digits,
)
from .echo_guard import EchoGuard, normalize_for_echo_compare
from .glossary import (
    DEFAULT_GLOSSARY_ENTRIES,
    GlossaryEntry,
    GlossaryStore,
    get_glossary_path_for_lang,
    get_glossary_path_for_pair,
    strip_residual_anchors,
)
from .rules import (
    load_language_mt_rules,
    load_language_rule_pack,
    postprocess_asr_for_lang,
    prepare_for_tts_for_lang,
    preprocess_for_mt_for_lang,
    split_clauses_for_lang,
)

__all__ = [
    "DEFAULT_GLOSSARY_ENTRIES",
    "EchoGuard",
    "GlossaryEntry",
    "GlossaryStore",
    "expand_burmese_numbers_and_tags",
    "get_glossary_path_for_lang",
    "get_glossary_path_for_pair",
    "int_to_burmese_words",
    "load_language_mt_rules",
    "load_language_rule_pack",
    "merge_burmese_syllables",
    "normalize_for_echo_compare",
    "normalize_for_mms_tts",
    "normalize_myanmar_digits",
    "postprocess_asr_for_lang",
    "prepare_for_tts_for_lang",
    "preprocess_for_mt_for_lang",
    "split_clauses_for_lang",
    "strip_residual_anchors",
]
