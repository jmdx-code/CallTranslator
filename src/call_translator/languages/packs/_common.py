"""Pure language-neutral helpers and proven VRAM constants for LanguagePack recipes.

IMPORTANT: Zero language-specific rules may live here. Every language-specific rule,
prompt hint, number verbalizer, VAD tuning, and recipe belongs strictly inside
``languages/packs/<lang>.py``.
"""

from __future__ import annotations

import re

from ...core.types import QualityTier, UsageScenario
from ..base import (
    LanguageAsrSpec,
    LanguageMtSpec,
    LanguageTtsSpec,
    ScenarioTierRecipe,
)

# ---------------------------------------------------------------------------
# Proven real-GPU VRAM measurements (in MiB, RTX 4060 Laptop / llama-server + CrispASR)
# ---------------------------------------------------------------------------
VRAM_HY_MT3_7B_IQ3_NGL99_MIB = 3062   # 2.99 GiB (Hy-MT3-7B-IQ3_XXS, KV Q8_0, -np 1 -c 1024)
VRAM_HY_MT3_7B_IQ3_NGL24_MIB = 2330   # 2.28 GiB (STRICTLY listen_only short-output fallback)
VRAM_HY_MT3_1_8B_MIB = 1898           # 1.85 GiB (Hy-MT3-1.8B-Q8_0, full GPU ngl=99, fast fallback)
# Legacy Hy-MT2 constants kept for reference/compatibility only (not used in active recipes)
VRAM_HY_MT2_7B_IQ3_NGL99_MIB = 3144   # 3.07 GiB (legacy Hy-MT2-7B-UD-IQ3_XXS)
VRAM_HY_MT2_7B_IQ3_NGL24_MIB = 2386   # 2.33 GiB (legacy Hy-MT2-7B-UD-IQ3_XXS)
VRAM_HY_MT2_1_8B_MIB = 1536           # 1.50 GiB (legacy Hy-MT2-1.8B-Q4_K_M)
VRAM_OMNIASR_1B_MIB = 1420            # 1.39 GiB (CrispASR --server Vulkan; measured +1380 MiB + safety margin)
VRAM_OMNIASR_300M_MIB = 1180          # 1.15 GiB (CrispASR --server Vulkan)
VRAM_FREOCOCO_CPU_MIB = 0             # 0 GiB (ONNX CPU, ~40ms)
VRAM_QWEN3_ASR_CPU_MIB = 0            # 0 GiB (pure CPU -dev none -ngl 0 --no-mmproj-offload, ~369ms warm)
VRAM_QWEN3_ASR_GPU_MIB = 1640         # 1.60 GiB (only if explicitly forced to GPU)
VRAM_F5_MYANMAR_ONNX_GPU_MIB = 1350   # 1.32 GiB peak during 16-step DiT synthesis (665 idle + ~680 activation cache)
VRAM_CPU_TTS_MIB = 0                  # 0 GiB (Piper / MMS-ONNX / Kokoro-82M CPU)

# ---------------------------------------------------------------------------
# Language-neutral punctuation & sentence-splitting primitives
# ---------------------------------------------------------------------------
SPACE_COLLAPSE_RE = re.compile(r"\s+")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]")
BASIC_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
ABBREV_END_RE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)


def split_latin_sentences(text: str) -> list[str]:
    s = SPACE_COLLAPSE_RE.sub(" ", (text or "")).strip()
    if not s:
        return []
    raw_parts = [p.strip() for p in BASIC_SENTENCE_SPLIT_RE.split(s) if p.strip()]
    merged: list[str] = []
    for part in raw_parts:
        if merged and ABBREV_END_RE.search(merged[-1]):
            merged[-1] = f"{merged[-1]} {part}"
        else:
            merged.append(part)
    return merged or [s]


def clean_tts_punctuation(text: str) -> str:
    """Strip zero-width characters and normalize curly quotes/dashes without altering numbers/currencies."""
    s = ZERO_WIDTH_RE.sub("", text or "")
    s = (
        s.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("\u2026", "...")
    )
    return SPACE_COLLAPSE_RE.sub(" ", s).strip()


# ---------------------------------------------------------------------------
# Pure recipe factory helpers
# ---------------------------------------------------------------------------
def make_qwen3_asr_spec(lang_name: str, *, device: str = "cpu") -> LanguageAsrSpec:
    """Create a Qwen3-ASR-0.6B spec. Defaults to pure CPU (0 MiB VRAM, ~369ms warm)."""
    norm_dev = (device or "cpu").strip().lower()
    is_gpu = norm_dev in ("gpu", "cuda", "vulkan")
    return LanguageAsrSpec(
        backend="qwen3_asr",
        model_key="qwen3_asr_0_6b_gguf",
        device="gpu" if is_gpu else "cpu",
        vram_mib=VRAM_QWEN3_ASR_GPU_MIB if is_gpu else VRAM_QWEN3_ASR_CPU_MIB,
        qwen3_lang=lang_name,
    )


def make_crisp_omniasr_spec(
    crisp_lang_arg: str,
    *,
    size: str = "1b",
) -> LanguageAsrSpec:
    if size == "300m":
        return LanguageAsrSpec(
            backend="crisp_omniasr",
            model_key="omniasr_llm_300m_gguf",
            device="gpu",
            vram_mib=VRAM_OMNIASR_300M_MIB,
            crisp_lang_arg=crisp_lang_arg,
            extra_model_keys=("crispasr_runtime",),
        )
    return LanguageAsrSpec(
        backend="crisp_omniasr",
        model_key="omniasr_llm_1b_gguf",
        device="gpu",
        vram_mib=VRAM_OMNIASR_1B_MIB,
        crisp_lang_arg=crisp_lang_arg,
        extra_model_keys=("crispasr_runtime",),
    )


def make_mt_7b_iq3(
    *,
    n_gpu_layers: int = 99,
    enable_dual_asr_fusion: bool = False,
) -> LanguageMtSpec:
    if n_gpu_layers >= 99:
        vram = VRAM_HY_MT3_7B_IQ3_NGL99_MIB
        eff_ngl = 99
    elif n_gpu_layers >= 24:
        vram = VRAM_HY_MT3_7B_IQ3_NGL24_MIB
        eff_ngl = 24
    else:
        vram = 0
        eff_ngl = 0
    return LanguageMtSpec(
        backend="hy_mt2",
        model_key="hy_mt3_7b_iq3_gguf",
        n_gpu_layers=eff_ngl,
        vram_mib=vram,
        ctx_size=1024,
        kv_cache_type="q8_0",
        enable_dual_asr_fusion=enable_dual_asr_fusion,
    )


def make_mt_1_8b(*, n_gpu_layers: int = 99) -> LanguageMtSpec:
    eff_ngl = 99 if n_gpu_layers > 0 else 0
    return LanguageMtSpec(
        backend="hy_mt2",
        model_key="hy_mt3_1_8b_gguf",
        n_gpu_layers=eff_ngl,
        vram_mib=VRAM_HY_MT3_1_8B_MIB if eff_ngl > 0 else 0,
        ctx_size=1024,
        kv_cache_type="q8_0",
        enable_dual_asr_fusion=False,
    )


def collect_recipe_model_keys(
    *,
    peer_asr_primary: LanguageAsrSpec | None,
    peer_asr_secondary: LanguageAsrSpec | None,
    user_asr: LanguageAsrSpec | None,
    mt: LanguageMtSpec,
    tts: LanguageTtsSpec | None,
) -> tuple[str, ...]:
    ordered: list[str] = []

    def _add(k: str) -> None:
        if k and k not in ordered:
            ordered.append(k)

    for asr in (peer_asr_primary, peer_asr_secondary, user_asr):
        if asr is not None:
            for k in asr.all_model_keys():
                _add(k)
    _add(mt.model_key)
    if tts is not None:
        _add(tts.model_key)
    return tuple(ordered)


def estimate_recipe_vram_mib(
    *,
    peer_asr_primary: LanguageAsrSpec | None,
    peer_asr_secondary: LanguageAsrSpec | None,
    user_asr: LanguageAsrSpec | None,
    mt: LanguageMtSpec,
    tts: LanguageTtsSpec | None,
) -> int:
    """Compute deduplicated VRAM footprint (shared Qwen3-ASR counted only once)."""
    total = 0
    counted_qwen3 = False
    for asr in (peer_asr_primary, peer_asr_secondary, user_asr):
        if asr is None:
            continue
        if asr.backend == "qwen3_asr" and asr.device == "gpu":
            if counted_qwen3:
                continue
            counted_qwen3 = True
        total += max(0, int(asr.vram_mib))
    total += max(0, int(mt.vram_mib))
    if tts is not None:
        total += max(0, int(tts.vram_mib))
    return total


def build_recipe(
    *,
    tier: QualityTier,
    tier_name_zh: str,
    scenario: UsageScenario,
    description_zh: str,
    summary_formula: str,
    mt: LanguageMtSpec,
    peer_asr_primary: LanguageAsrSpec | None = None,
    peer_asr_secondary: LanguageAsrSpec | None = None,
    user_asr: LanguageAsrSpec | None = None,
    tts: LanguageTtsSpec | None = None,
    low_vram_tts_fallback: LanguageTtsSpec | None = None,
    low_vram_tts_threshold_mib: int = 0,
) -> ScenarioTierRecipe:
    if scenario in (UsageScenario.BIDIRECTIONAL, UsageScenario.SPEAK_ONLY):
        if 0 < mt.n_gpu_layers < 99:
            raise ValueError(
                f"Partial GPU offload (ngl={mt.n_gpu_layers}) is strictly forbidden in {scenario.value}!"
            )
    if mt.n_gpu_layers not in (0, 24, 99):
        raise ValueError(f"Unsupported n_gpu_layers={mt.n_gpu_layers}; only 99, 24 (listen_only), or 0 allowed.")

    vram = estimate_recipe_vram_mib(
        peer_asr_primary=peer_asr_primary,
        peer_asr_secondary=peer_asr_secondary,
        user_asr=user_asr,
        mt=mt,
        tts=tts,
    )
    keys = collect_recipe_model_keys(
        peer_asr_primary=peer_asr_primary,
        peer_asr_secondary=peer_asr_secondary,
        user_asr=user_asr,
        mt=mt,
        tts=tts,
    )
    return ScenarioTierRecipe(
        tier=tier.value,
        tier_name_zh=tier_name_zh,
        scenario=scenario,
        description_zh=description_zh,
        summary_formula=summary_formula,
        mt=mt,
        peer_asr_primary=peer_asr_primary,
        peer_asr_secondary=peer_asr_secondary,
        user_asr=user_asr,
        tts=tts,
        estimated_vram_mib=vram,
        required_model_keys=keys,
        low_vram_tts_fallback=low_vram_tts_fallback,
        low_vram_tts_threshold_mib=low_vram_tts_threshold_mib,
    )


def build_high_resource_recipes(
    *,
    lang_zh: str,
    peer_asr: LanguageAsrSpec,
    user_asr: LanguageAsrSpec,
    tts: LanguageTtsSpec,
    tts_label: str,
) -> dict[UsageScenario, tuple[ScenarioTierRecipe, ...]]:
    """Standard 2-tier recipes for high-resource Qwen3-ASR(CPU) languages (zero partial offload)."""
    return {
        UsageScenario.LISTEN_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh=f"Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) 全显存高速直译",
                summary_formula="Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99)",
                peer_asr_primary=peer_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) 低显存快译",
                summary_formula="Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99)",
                peer_asr_primary=peer_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
            ),
        ),
        UsageScenario.BIDIRECTIONAL: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"共享 Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} 0显存{lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                peer_asr_primary=peer_asr,
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"共享 Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) + {tts_label} 0显存{lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99) + {tts_label}",
                peer_asr_primary=peer_asr,
                user_asr=user_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=tts,
            ),
        ),
        UsageScenario.SPEAK_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh=f"只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh=f"只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99) + {tts_label}",
                user_asr=user_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=tts,
            ),
        ),
    }


def build_sea_dual_asr_recipes(
    *,
    lang_zh: str,
    peer_asr: LanguageAsrSpec,
    peer_omni_1b: LanguageAsrSpec,
    user_asr: LanguageAsrSpec,
    tts: LanguageTtsSpec,
    tts_label: str,
) -> dict[UsageScenario, tuple[ScenarioTierRecipe, ...]]:
    """SEA Dual-ASR recipes: Dual-ASR on listen_only ultra; full-GPU ngl=99 everywhere (zero ngl=24!)."""
    return {
        UsageScenario.LISTEN_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="双路融合识别 (Qwen3-ASR CPU + OmniASR-1B) + Hy-MT3-7B-IQ3 (ngl=99) 全显存融合直译",
                summary_formula="Qwen3-ASR(CPU) + OmniASR-1B + Hy-MT3-7B-IQ3 (ngl=99)",
                peer_asr_primary=peer_asr,
                peer_asr_secondary=peer_omni_1b,
                mt=make_mt_7b_iq3(n_gpu_layers=99, enable_dual_asr_fusion=True),
            ),
            build_recipe(
                tier=QualityTier.BALANCED,
                tier_name_zh="均衡推荐",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="单路 Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) 高速高准直译",
                summary_formula="Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99)",
                peer_asr_primary=peer_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="单路 Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) 低显存快译",
                summary_formula="Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99)",
                peer_asr_primary=peer_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
            ),
        ),
        UsageScenario.BIDIRECTIONAL: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"共享 Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} 0显存{lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                peer_asr_primary=peer_asr,
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"共享 Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) + {tts_label} 0显存{lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99) + {tts_label}",
                peer_asr_primary=peer_asr,
                user_asr=user_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=tts,
            ),
        ),
        UsageScenario.SPEAK_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh=f"只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh=f"只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99) + {tts_label}",
                user_asr=user_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=tts,
            ),
        ),
    }


def build_omniasr_primary_recipes(
    *,
    lang_zh: str,
    peer_omni_1b: LanguageAsrSpec,
    peer_omni_300m: LanguageAsrSpec,
    user_asr: LanguageAsrSpec,
    tts: LanguageTtsSpec,
    tts_label: str = "Piper-CPU",
) -> dict[UsageScenario, tuple[ScenarioTierRecipe, ...]]:
    """OmniASR-primary recipes (uk/he/bn/ur/ta): ngl=24 ONLY in listen_only balanced; ngl=99 in bi/speak."""
    return {
        UsageScenario.LISTEN_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="OmniASR-1B (Vulkan GPU) + Hy-MT3-7B-IQ3 (ngl=99) 全显存高精度直译",
                summary_formula="OmniASR-1B + Hy-MT3-7B-IQ3 (ngl=99)",
                peer_asr_primary=peer_omni_1b,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
            ),
            build_recipe(
                tier=QualityTier.BALANCED,
                tier_name_zh="均衡推荐",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="OmniASR-300M + Hy-MT3-7B-IQ3 (ngl=24) 仅听译短输出省显存直译（显存充裕自动升 ngl=99）",
                summary_formula="OmniASR-300M + Hy-MT3-7B-IQ3 (ngl=24)",
                peer_asr_primary=peer_omni_300m,
                mt=make_mt_7b_iq3(n_gpu_layers=24),
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.LISTEN_ONLY,
                description_zh="OmniASR-300M + Hy-MT3-1.8B (ngl=99) 低显存快译",
                summary_formula="OmniASR-300M + Hy-MT3-1.8B (ngl=99)",
                peer_asr_primary=peer_omni_300m,
                mt=make_mt_1_8b(n_gpu_layers=99),
            ),
        ),
        UsageScenario.BIDIRECTIONAL: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"Qwen3-ASR(CPU) + OmniASR-1B + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + OmniASR-1B + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                peer_asr_primary=peer_omni_1b,
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.BALANCED,
                tier_name_zh="均衡推荐",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"Qwen3-ASR(CPU) + OmniASR-300M + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + OmniASR-300M + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                peer_asr_primary=peer_omni_300m,
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.BIDIRECTIONAL,
                description_zh=f"Qwen3-ASR(CPU) + OmniASR-300M + Hy-MT3-1.8B (ngl=99) + {tts_label}，6GB 显存流畅运行",
                summary_formula=f"Qwen3-ASR(CPU) + OmniASR-300M + Hy-MT3-1.8B (ngl=99) + {tts_label}",
                peer_asr_primary=peer_omni_300m,
                user_asr=user_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=tts,
            ),
        ),
        UsageScenario.SPEAK_ONLY: (
            build_recipe(
                tier=QualityTier.ULTRA,
                tier_name_zh="旗舰极准",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh=f"只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-7B-IQ3 (ngl=99) + {tts_label}",
                user_asr=user_asr,
                mt=make_mt_7b_iq3(n_gpu_layers=99),
                tts=tts,
            ),
            build_recipe(
                tier=QualityTier.LITE,
                tier_name_zh="省显存轻快",
                scenario=UsageScenario.SPEAK_ONLY,
                description_zh=f"只听我麦克风：Qwen3-ASR(CPU 0显存) + Hy-MT3-1.8B (ngl=99) + {tts_label} {lang_zh}人声",
                summary_formula=f"Qwen3-ASR(CPU) + Hy-MT3-1.8B (ngl=99) + {tts_label}",
                user_asr=user_asr,
                mt=make_mt_1_8b(n_gpu_layers=99),
                tts=tts,
            ),
        ),
    }
