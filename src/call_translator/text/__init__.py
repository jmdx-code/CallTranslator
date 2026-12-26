"""Text normalization, directional glossary, Burmese numbers/tags, and echo guard."""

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
    strip_residual_anchors,
)

__all__ = [
    "DEFAULT_GLOSSARY_ENTRIES",
    "EchoGuard",
    "GlossaryEntry",
    "GlossaryStore",
    "expand_burmese_numbers_and_tags",
    "int_to_burmese_words",
    "merge_burmese_syllables",
    "normalize_for_echo_compare",
    "normalize_for_mms_tts",
    "normalize_myanmar_digits",
    "strip_residual_anchors",
]
