"""Base abstractions for strictly isolated per-language profiles and text rule packs."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class LanguageProfile:
    """Declarative specification for one supported (or expandable) language.

    Every language keeps its own ASR/MT/TTS routing, VAD timing, model dependencies,
    and glossary namespace so adding new languages never degrades existing ones.
    """

    code: str
    name_zh: str
    native_name: str
    hy_mt2_name: str
    asr_backend: str
    mt_backend: str
    tts_backend: str
    asr_model_keys: tuple[str, ...]
    mt_model_keys: tuple[str, ...]
    tts_model_keys: tuple[str, ...]
    qwen3_asr_lang: str | None = None
    word_order: str = "SVO"
    vad_hangover_silence_ms: int = 450
    vad_max_utterance_ms: int = 7000
    status: str = "ready_tier1"  # "production" | "ready_tier1" | "planned"
    min_accuracy_gate: float = 0.80
    notes: str = ""
    espeak_lang: str = ""


class LanguageRulePack:
    """Isolated per-language text normalization, clause splitting, and TTS verbalization."""

    lang_code: str = "generic"

    def postprocess_asr(self, raw_text: str) -> str:
        """Clean raw ASR output into readable script text for this language only."""
        return " ".join((raw_text or "").split()).strip()

    def split_clauses(self, text: str) -> list[str]:
        """Split a long utterance into syntax-safe clauses for this language only."""
        clean = (text or "").strip()
        return [clean] if clean else []

    def preprocess_for_mt(self, text: str, protected_terms: set[str] | None = None) -> str:
        """Normalize spoken colloquialisms before MT without touching protected glossary terms."""
        del protected_terms
        return (text or "").strip()

    def prepare_for_tts(self, text: str) -> str:
        """Expand numbers, currencies, and symbols into speakable form for this language's TTS."""
        return (text or "").strip()


@dataclass(frozen=True, slots=True)
class ModelDownloadPlan:
    """Minimal deduplicated model list required for a chosen (src, tgt, listen_only) setup."""

    src_lang: str
    tgt_lang: str
    listen_only: bool
    required_model_keys: tuple[str, ...] = field(default_factory=tuple)
