"""Base abstractions for strictly isolated per-language packs, recipes, VAD profiles, and VRAM plans."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..core.types import QualityTier, UsageScenario, normalize_usage_scenario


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


@dataclass(frozen=True, slots=True)
class LanguageVadProfile:
    """Isolated per-language adaptive VAD parameters."""

    base_hangover_ms: int = 450
    fast_hangover_ms: int = 300
    slow_hangover_ms: int = 550
    soft_max_s: float = 9.0
    hard_max_s: float = 12.5
    backtrack_window_s: float = 2.2
    min_speech_ms: int = 380
    sov_clause_guard: bool = False
    noise_floor_margin: float = 1.8
    vad_speech_threshold: float = 0.45
    vad_neg_threshold: float = 0.30
    notes_zh: str = ""


@dataclass(frozen=True, slots=True)
class LanguageMtRules:
    """Isolated per-language MT naming, prompt hints, Dual-ASR eligibility, and hallucination guards."""

    hy_mt2_lang_name: str
    hy_mt2_lang_zh: str
    nllb_code: str
    system_hint: str = ""
    user_prompt_hint: str = ""
    target_only_prompt_hint: str = ""
    target_only_prompt_hint_en: str = ""
    dual_asr_fusion_eligible: bool = False
    hallucination_patterns: tuple[str, ...] = ()
    filler_tokens: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class LanguageAsrSpec:
    """Single ASR engine specification inside a scenario tier recipe."""

    backend: str  # "myanmar_asr_onnx" | "qwen3_asr" | "crisp_omniasr"
    model_key: str
    device: str = "gpu"  # "cpu" | "gpu"
    vram_mib: int = 0
    qwen3_lang: str | None = None
    crisp_lang_arg: str | None = None
    extra_model_keys: tuple[str, ...] = ()

    def all_model_keys(self) -> tuple[str, ...]:
        keys: list[str] = []
        for k in (*self.extra_model_keys, self.model_key):
            if k and k not in keys:
                keys.append(k)
        return tuple(keys)


@dataclass(frozen=True, slots=True)
class LanguageMtSpec:
    """MT engine specification inside a scenario tier recipe."""

    backend: str = "hy_mt2"
    model_key: str = "hy_mt3_7b_iq3_gguf"
    n_gpu_layers: int = 99
    vram_mib: int = 3295  # 3.22 GiB post-V1 peak for Hy-MT3-7B-IQ3_XXS ngl=99 (L2 -c 2048)
    ctx_size: int = 2048
    kv_cache_type: str = "q8_0"
    enable_dual_asr_fusion: bool = False


@dataclass(frozen=True, slots=True)
class LanguageTtsSpec:
    """TTS engine specification inside a scenario tier recipe."""

    backend: str  # "f5_myanmar_onnx" | "mms_onnx" | "piper_onnx" | "kokoro_onnx"
    model_key: str
    device: str = "cpu"  # "cpu" | "gpu"
    vram_mib: int = 0
    voice_id: str = ""


@dataclass(frozen=True, slots=True)
class ScenarioTierRecipe:
    """Concrete model recipe for one (language, UsageScenario, QualityTier) combination."""

    tier: str  # "ultra" | "lite"
    tier_name_zh: str
    scenario: UsageScenario
    description_zh: str
    summary_formula: str
    mt: LanguageMtSpec
    peer_asr_primary: LanguageAsrSpec | None = None
    peer_asr_secondary: LanguageAsrSpec | None = None
    user_asr: LanguageAsrSpec | None = None
    tts: LanguageTtsSpec | None = None
    estimated_vram_mib: int = 0
    required_model_keys: tuple[str, ...] = ()
    low_vram_tts_fallback: LanguageTtsSpec | None = None
    low_vram_tts_threshold_mib: int = 0

    @property
    def uses_dual_asr(self) -> bool:
        return self.peer_asr_secondary is not None

    @property
    def estimated_vram_gib(self) -> float:
        return round(self.estimated_vram_mib / 1024.0, 2) if self.estimated_vram_mib > 0 else 0.0

    @property
    def display_zh(self) -> str:
        if self.estimated_vram_mib <= 0:
            return f"{self.summary_formula}（纯 CPU，0 GB 显存）"
        return f"{self.summary_formula} ≈ {self.estimated_vram_gib:.1f} GB"


@dataclass(frozen=True, slots=True)
class TierEvaluation:
    """VRAM-aware admissibility evaluation for a single tier in a scenario."""

    tier: str
    tier_name_zh: str
    recipe: ScenarioTierRecipe
    allowed: bool
    block_reason: str = ""
    adjusted_ngl: int | None = None
    note_zh: str = ""


@dataclass(frozen=True, slots=True)
class ScenarioExecutionPlan:
    """Final VRAM-safe execution plan returned by plan_scenario(...)."""

    lang_code: str
    local_lang: str
    scenario: UsageScenario
    selected_tier: str
    selected_recipe: ScenarioTierRecipe
    requested_tier: str | None = None
    was_downgraded: bool = False
    downgrade_reason: str = ""
    available_vram_mib: int = 0
    safe_budget_mib: int = 0
    tiers: tuple[TierEvaluation, ...] = ()
    required_model_keys: tuple[str, ...] = ()

    @property
    def uses_dual_asr(self) -> bool:
        return self.selected_recipe.uses_dual_asr

    @property
    def load_peer_asr(self) -> bool:
        return self.scenario in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY)

    @property
    def load_user_asr(self) -> bool:
        return self.scenario in (UsageScenario.BIDIRECTIONAL, UsageScenario.SPEAK_ONLY)

    @property
    def load_tts(self) -> bool:
        return self.scenario in (UsageScenario.BIDIRECTIONAL, UsageScenario.SPEAK_ONLY)

    @property
    def capture_peer_audio(self) -> bool:
        return self.load_peer_asr

    @property
    def capture_user_mic(self) -> bool:
        return self.load_user_asr

    @property
    def llama_n_gpu_layers(self) -> int:
        return self.selected_recipe.mt.n_gpu_layers

    @property
    def mt_model_key(self) -> str:
        return self.selected_recipe.mt.model_key

    @property
    def estimated_vram_mib(self) -> int:
        return self.selected_recipe.estimated_vram_mib

    @property
    def estimated_vram_gib(self) -> float:
        return self.selected_recipe.estimated_vram_gib

    @property
    def recipe_display_zh(self) -> str:
        return self.selected_recipe.display_zh

    def get_tier_evaluation(self, tier: QualityTier | str) -> TierEvaluation | None:
        key = tier.value if isinstance(tier, QualityTier) else str(tier).strip().lower()
        for item in self.tiers:
            if item.tier == key:
                return item
        return None


class LanguageRulePack:
    """Isolated per-language text normalization, clause splitting, hallucination filter, and TTS verbalization."""

    lang_code: str = "generic"

    def postprocess_asr(self, raw_text: str) -> str:
        """Clean raw ASR output into readable script text for this language only."""
        return " ".join((raw_text or "").split()).strip()

    def filter_asr_hallucinations(
        self,
        text: str,
        patterns: tuple[str, ...] = (),
        filler_tokens: tuple[str, ...] = (),
    ) -> str:
        """Drop pure silence-hallucination utterances matching this language's isolated patterns."""
        clean = (text or "").strip()
        if not clean:
            return ""
        for pat in patterns:
            if pat and re.fullmatch(pat, clean, flags=re.IGNORECASE):
                return ""
        if filler_tokens:
            lowered = clean.strip(" .,!?;:。，！？；：'\"“”‘’").lower()
            if lowered in {tok.lower() for tok in filler_tokens}:
                return ""
        return clean

    def split_clauses(self, text: str) -> list[str]:
        """Split a long utterance into syntax-safe clauses for this language only."""
        clean = (text or "").strip()
        return [clean] if clean else []

    def join_carried_text(self, prefix: str, next_text: str) -> str:
        """Join a carried-over dangling prefix with the next utterance using this language's spacing."""
        p = (prefix or "").strip()
        n = (next_text or "").strip()
        if not p:
            return n
        if not n:
            return p
        return f"{p} {n}"

    def split_at_clause_boundary(self, text: str) -> tuple[str, str] | None:
        """Optionally split ``text`` at its last internal complete-clause boundary.

        Used to keep Dual-ASR ``(A, B)`` aligned when one stream splits into
        ``(complete_prefix, dangling_tail)``. Default returns ``None`` (no-op).
        """
        del text
        return None

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        """Split an utterance into ``(complete_prefix, dangling_tail)``.

        Default is a safe no-op returning ``(clean, "")`` so languages without
        explicit rules are never altered.
        """
        clean = (text or "").strip()
        return (clean, "")

    def split_dual_complete_and_dangling(
        self,
        text_a: str,
        text_b: str = "",
    ) -> tuple[tuple[str, str], tuple[str, str]]:
        """Align Dual-ASR ``(A, B)`` into ``((comp_a, comp_b), (tail_a, tail_b))``.

        Guarantees zero duplication or clause misalignment between streams A and B:
        - If only one stream is present, splits that stream directly.
        - If both streams agree on complete/dangling structure, returns both splits.
        - If either stream is entirely dangling (no complete prefix), holds BOTH
          ``(("", ""), (text_a, text_b))`` so short mid-clause clips stay intact.
        - If one stream splits into ``(comp, tail)`` while the other does not match
          a dangling suffix, aligns the other stream via ``split_at_clause_boundary``
          when possible, otherwise emits/holds only the cleanly split stream so the
          unsplit stream is never duplicated or misaligned across turns.
        """
        a = (text_a or "").strip()
        b = (text_b or "").strip()
        if not a and not b:
            return (("", ""), ("", ""))
        if not b:
            comp_a, tail_a = self.split_complete_and_dangling(a)
            return ((comp_a, ""), (tail_a, ""))
        if not a:
            comp_b, tail_b = self.split_complete_and_dangling(b)
            return (("", comp_b), ("", tail_b))

        comp_a, tail_a = self.split_complete_and_dangling(a)
        comp_b, tail_b = self.split_complete_and_dangling(b)

        # Both streams agree structurally (both complete, both split, or both wholly dangling)
        if (bool(comp_a) == bool(comp_b)) and (bool(tail_a) == bool(tail_b)):
            return ((comp_a, comp_b), (tail_a, tail_b))

        # Entire short segment is dangling in one stream (no complete prefix) -> hold BOTH
        if (tail_a and not comp_a) or (tail_b and not comp_b):
            return (("", ""), (a, b))

        # Stream A split into (comp_a, tail_a) while Stream B had no dangling suffix
        if comp_a and tail_a and not tail_b:
            b_split = self.split_at_clause_boundary(b)
            if b_split is not None and b_split[0] and b_split[1]:
                return ((comp_a, b_split[0]), (tail_a, b_split[1]))
            return ((comp_a, ""), (tail_a, ""))

        # Stream B split into (comp_b, tail_b) while Stream A had no dangling suffix
        if comp_b and tail_b and not tail_a:
            a_split = self.split_at_clause_boundary(a)
            if a_split is not None and a_split[0] and a_split[1]:
                return ((a_split[0], comp_b), (a_split[1], tail_b))
            return (("", comp_b), ("", tail_b))

        return ((comp_a, comp_b), (tail_a, tail_b))

    def preprocess_for_mt(self, text: str, protected_terms: set[str] | None = None) -> str:
        """Normalize spoken colloquialisms before MT without touching protected glossary terms."""
        del protected_terms
        return (text or "").strip()

    def prepare_for_tts(self, text: str) -> str:
        """Expand numbers, currencies, and symbols into speakable form for this language's TTS."""
        return (text or "").strip()


@dataclass(frozen=True)
class LanguagePack:
    """Self-contained, strictly isolated bundle for a single language.

    Adding or modifying a LanguagePack under ``languages/packs/<lang>.py`` cannot
    affect any other language's VAD, ASR/MT/TTS recipes, glossary, or text rules.
    """

    code: str
    name_zh: str
    native_name: str
    profile: LanguageProfile
    vad_profile: LanguageVadProfile
    mt_rules: LanguageMtRules
    rule_pack: LanguageRulePack
    crisp_flores_code: str
    crisp_flores_id: int
    crisp_lang_arg: str
    recipes: dict[UsageScenario, tuple[ScenarioTierRecipe, ...]]
    glossary_filename: str = ""
    default_glossary_entries: tuple[tuple[str, str, str, bool, str], ...] = ()
    narrowband_skip_secondary_asr: bool = False

    def __post_init__(self) -> None:
        if not self.glossary_filename:
            object.__setattr__(self, "glossary_filename", f"{self.code}.json")

    def get_recipes(self, scenario: UsageScenario | str) -> tuple[ScenarioTierRecipe, ...]:
        scen = normalize_usage_scenario(scenario)
        return self.recipes.get(scen, ())

    def get_recipe(self, scenario: UsageScenario | str, tier: QualityTier | str) -> ScenarioTierRecipe:
        tier_key = tier.value if isinstance(tier, QualityTier) else str(tier).strip().lower()
        for recipe in self.get_recipes(scenario):
            if recipe.tier == tier_key:
                return recipe
        raise KeyError(f"Language '{self.code}' has no recipe for scenario={scenario!r}, tier={tier!r}")

    def postprocess_asr(self, raw_text: str) -> str:
        return self.rule_pack.postprocess_asr(raw_text)

    def filter_asr_hallucinations(self, text: str) -> str:
        return self.rule_pack.filter_asr_hallucinations(
            text,
            patterns=self.mt_rules.hallucination_patterns,
            filler_tokens=self.mt_rules.filler_tokens,
        )

    def split_clauses(self, text: str) -> list[str]:
        return self.rule_pack.split_clauses(text)

    def split_complete_and_dangling(self, text: str) -> tuple[str, str]:
        return self.rule_pack.split_complete_and_dangling(text)

    def split_dual_complete_and_dangling(
        self,
        text_a: str,
        text_b: str = "",
    ) -> tuple[tuple[str, str], tuple[str, str]]:
        return self.rule_pack.split_dual_complete_and_dangling(text_a, text_b)

    def join_carried_text(self, prefix: str, next_text: str) -> str:
        return self.rule_pack.join_carried_text(prefix, next_text)

    def preprocess_for_mt(self, text: str, protected_terms: set[str] | None = None) -> str:
        return self.rule_pack.preprocess_for_mt(text, protected_terms=protected_terms)

    def prepare_for_tts(self, text: str) -> str:
        return self.rule_pack.prepare_for_tts(text)

    def to_vad_kwargs(self) -> dict[str, Any]:
        """Return a clean dict of language-specific VAD overrides for TwoStageSileroVAD."""
        vp = self.vad_profile
        return {
            "base_hangover_ms": vp.base_hangover_ms,
            "fast_hangover_ms": vp.fast_hangover_ms,
            "slow_hangover_ms": vp.slow_hangover_ms,
            "soft_max_s": vp.soft_max_s,
            "hard_max_s": vp.hard_max_s,
            "backtrack_window_s": vp.backtrack_window_s,
            "min_speech_ms": vp.min_speech_ms,
            "sov_clause_guard": vp.sov_clause_guard,
            "noise_floor_margin": vp.noise_floor_margin,
            "speech_threshold": vp.vad_speech_threshold,
            "neg_threshold": vp.vad_neg_threshold,
        }


@dataclass(frozen=True, slots=True)
class ModelDownloadPlan:
    """Minimal deduplicated model list required for a chosen (src, tgt, listen_only) setup."""

    src_lang: str
    tgt_lang: str
    listen_only: bool
    required_model_keys: tuple[str, ...] = field(default_factory=tuple)
