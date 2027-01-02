"""Automatic VRAM-aware scenario planner and highest-safe tier selector.

Strict ngl policy:
- ``ngl=18`` is eliminated completely.
- ``ngl=24`` is STRICTLY allowed ONLY in ``UsageScenario.LISTEN_ONLY`` (short peer->zh output).
- In ``UsageScenario.BIDIRECTIONAL`` and ``UsageScenario.SPEAK_ONLY``, ``Hy-MT3-7B-IQ3``
  ALWAYS runs at full GPU ``ngl=99``; if safe VRAM cannot fit ``7B (ngl=99)``, that tier
  is locked (``allowed=False``) so the planner selects fast full-GPU ``Hy-MT3-1.8B (ngl=99)``
  (or zero-VRAM CPU fallback if ``< 1.85 GiB``).
"""

from __future__ import annotations

from dataclasses import replace

from ..core.types import QualityTier, UsageScenario, normalize_usage_scenario
from ..core.vram import DEFAULT_VRAM_HEADROOM_MIB, compute_safe_vram_budget_mib, probe_gpu_vram
from .base import (
    LanguageAsrSpec,
    LanguageMtSpec,
    LanguagePack,
    ScenarioExecutionPlan,
    ScenarioTierRecipe,
    TierEvaluation,
)
from .packs._common import (
    VRAM_HY_MT2_7B_IQ3_NGL24_MIB,
    VRAM_HY_MT2_7B_IQ3_NGL99_MIB,
    VRAM_HY_MT3_7B_IQ3_NGL24_MIB,
    VRAM_HY_MT3_7B_IQ3_NGL99_MIB,
    collect_recipe_model_keys,
    estimate_recipe_vram_mib,
    make_crisp_omniasr_spec,
)

_MT_7B_VRAM_BY_KEY: dict[str, tuple[int, int]] = {
    "hy_mt3_7b_iq3_gguf": (VRAM_HY_MT3_7B_IQ3_NGL99_MIB, VRAM_HY_MT3_7B_IQ3_NGL24_MIB),
    "hy_mt2_7b_iq3_gguf": (VRAM_HY_MT2_7B_IQ3_NGL99_MIB, VRAM_HY_MT2_7B_IQ3_NGL24_MIB),
}
from .registry import get_language_pack


def _recompute_recipe(
    recipe: ScenarioTierRecipe,
    *,
    peer_asr_primary: LanguageAsrSpec | None | object = ...,
    peer_asr_secondary: LanguageAsrSpec | None | object = ...,
    user_asr: LanguageAsrSpec | None | object = ...,
    mt: LanguageMtSpec | None = None,
    tts: object = ...,
    summary_formula: str | None = None,
    description_zh: str | None = None,
) -> ScenarioTierRecipe:
    new_peer_primary = recipe.peer_asr_primary if peer_asr_primary is ... else peer_asr_primary
    new_peer_secondary = recipe.peer_asr_secondary if peer_asr_secondary is ... else peer_asr_secondary
    new_user_asr = recipe.user_asr if user_asr is ... else user_asr
    new_mt = recipe.mt if mt is None else mt
    new_tts = recipe.tts if tts is ... else tts

    vram = estimate_recipe_vram_mib(
        peer_asr_primary=new_peer_primary,
        peer_asr_secondary=new_peer_secondary,
        user_asr=new_user_asr,
        mt=new_mt,
        tts=new_tts,
    )
    keys = collect_recipe_model_keys(
        peer_asr_primary=new_peer_primary,
        peer_asr_secondary=new_peer_secondary,
        user_asr=new_user_asr,
        mt=new_mt,
        tts=new_tts,
    )
    return replace(
        recipe,
        peer_asr_primary=new_peer_primary,
        peer_asr_secondary=new_peer_secondary,
        user_asr=new_user_asr,
        mt=new_mt,
        tts=new_tts,
        estimated_vram_mib=vram,
        required_model_keys=keys,
        summary_formula=summary_formula if summary_formula is not None else recipe.summary_formula,
        description_zh=description_zh if description_zh is not None else recipe.description_zh,
    )


def _adapt_recipe_for_local_lang(
    recipe: ScenarioTierRecipe,
    loc_pack: LanguagePack | None,
) -> ScenarioTierRecipe:
    """Adapt ``recipe.user_asr``, VRAM budget, and required models when ``local_lang`` != ``zh``."""
    if recipe.user_asr is None or loc_pack is None or loc_pack.code == "zh":
        return recipe

    loc_backend = (loc_pack.profile.asr_backend or "").strip().lower()
    if loc_backend == "crisp_omniasr":
        u_spec = make_crisp_omniasr_spec(loc_pack.crisp_lang_arg or loc_pack.code)
        shares_peer_omni = any(
            spec is not None
            and spec.backend == "crisp_omniasr"
            and spec.model_key == u_spec.model_key
            for spec in (recipe.peer_asr_primary, recipe.peer_asr_secondary)
        )
        formula = recipe.summary_formula
        if shares_peer_omni and "OmniASR" in formula:
            if "Qwen3-ASR(CPU) + " in formula:
                formula = formula.replace("Qwen3-ASR(CPU) + ", "")
            elif " + Qwen3-ASR(CPU)" in formula:
                formula = formula.replace(" + Qwen3-ASR(CPU)", "")
            elif "Qwen3-ASR(CPU)" in formula:
                formula = formula.replace("Qwen3-ASR(CPU)", "OmniASR-1B(复用)")
            elif "Qwen3-ASR" in formula:
                formula = formula.replace("Qwen3-ASR", "OmniASR-1B(复用)")
        else:
            tag = "OmniASR-1B(复用)" if shares_peer_omni else "OmniASR-1B"
            if "Qwen3-ASR(CPU)" in formula:
                formula = formula.replace("Qwen3-ASR(CPU)", tag)
            elif "Qwen3-ASR" in formula:
                formula = formula.replace("Qwen3-ASR", tag)
        return _recompute_recipe(recipe, user_asr=u_spec, summary_formula=formula)

    if loc_backend == "myanmar_conformer_ctc":
        u_spec = LanguageAsrSpec(
            backend="myanmar_asr_onnx",
            model_key="myanmar_asr_onnx",
            device="cpu",
            vram_mib=0,
        )
        formula = recipe.summary_formula
        if "Qwen3-ASR(CPU)" in formula:
            formula = formula.replace("Qwen3-ASR(CPU)", "freococo(CPU)")
        elif "Qwen3-ASR" in formula:
            formula = formula.replace("Qwen3-ASR", "freococo(CPU)")
        return _recompute_recipe(recipe, user_asr=u_spec, summary_formula=formula)

    if loc_backend == "qwen3_asr" and recipe.user_asr.backend == "qwen3_asr":
        loc_qwen_lang = loc_pack.profile.qwen3_asr_lang or loc_pack.profile.hy_mt2_name or loc_pack.code
        if recipe.user_asr.qwen3_lang != loc_qwen_lang:
            return _recompute_recipe(
                recipe,
                user_asr=replace(recipe.user_asr, qwen3_lang=loc_qwen_lang),
            )

    return recipe


def _to_cpu_safe_lite(recipe: ScenarioTierRecipe) -> ScenarioTierRecipe:
    """Convert the lite tier into a guaranteed zero-VRAM CPU fallback for CPU-only / ultra-low-VRAM hosts."""
    def _cpu_asr(spec: LanguageAsrSpec | None) -> LanguageAsrSpec | None:
        if spec is None or spec.device == "cpu":
            return spec
        return replace(spec, device="cpu", vram_mib=0)

    def _cpu_tts(spec):
        if spec is None or spec.device == "cpu":
            return spec
        return replace(spec, device="cpu", vram_mib=0)

    cpu_mt = replace(recipe.mt, n_gpu_layers=0, vram_mib=0)
    formula = recipe.summary_formula.replace(" (ngl=99)", "") + " [纯 CPU 模式]"
    return _recompute_recipe(
        recipe,
        peer_asr_primary=_cpu_asr(recipe.peer_asr_primary),
        peer_asr_secondary=None,
        user_asr=_cpu_asr(recipe.user_asr),
        mt=cpu_mt,
        tts=_cpu_tts(recipe.tts),
        summary_formula=formula,
        description_zh=f"{recipe.description_zh}（当前无足够显存，已自动切换纯 CPU 安全运行）",
    )


def _evaluate_recipe_for_budget(
    recipe: ScenarioTierRecipe,
    safe_budget_mib: int,
) -> TierEvaluation:
    """Evaluate a single tier recipe against ``safe_budget_mib`` under the strict ngl policy."""
    working = recipe
    note_zh = ""
    adjusted_ngl: int | None = None

    # 1. Adaptive TTS fallback (e.g. my/bidirectional/balanced: F5-ONNX -> MMS-CPU when < 4.5 GiB, keeping ngl=99!)
    if (
        working.low_vram_tts_fallback is not None
        and working.low_vram_tts_threshold_mib > 0
        and safe_budget_mib < working.low_vram_tts_threshold_mib
    ):
        fallback_tts = working.low_vram_tts_fallback
        new_formula = working.summary_formula.replace("F5-ONNX", "MMS-CPU")
        working = _recompute_recipe(
            working,
            tts=fallback_tts,
            summary_formula=new_formula,
        )
        thresh_gib = working.low_vram_tts_threshold_mib / 1024.0
        note_zh = f"可用显存低于 {thresh_gib:.1f} GB，已自动切换 MMS-CPU 0显存发音以保住全 GPU 翻译速度"

    # 2. Opportunistic ngl boost (24 -> 99) for listen_only Hy-MT3-7B-IQ3 recipes when VRAM headroom allows
    if (
        working.mt.model_key in _MT_7B_VRAM_BY_KEY
        and working.mt.n_gpu_layers == 24
    ):
        vram_99, _vram_24 = _MT_7B_VRAM_BY_KEY[working.mt.model_key]
        delta_99 = vram_99 - working.mt.vram_mib
        if working.estimated_vram_mib + delta_99 <= safe_budget_mib:
            mt_99 = replace(working.mt, n_gpu_layers=99, vram_mib=vram_99)
            working = _recompute_recipe(
                working,
                mt=mt_99,
                summary_formula=working.summary_formula.replace("ngl=24", "ngl=99"),
            )
            adjusted_ngl = 99
            boost_note = "显存充裕，已自动将 Hy-MT3-7B 提升至全 GPU (ngl=99) 以获得最低延迟"
            note_zh = f"{note_zh}；{boost_note}" if note_zh else boost_note

    # 3. Direct fit check
    if working.estimated_vram_mib <= safe_budget_mib:
        return TierEvaluation(
            tier=working.tier,
            tier_name_zh=working.tier_name_zh,
            recipe=working,
            allowed=True,
            block_reason="",
            adjusted_ngl=adjusted_ngl if adjusted_ngl is not None else working.mt.n_gpu_layers,
            note_zh=note_zh,
        )

    # 4. STRICT ngl=24 step-down ONLY in LISTEN_ONLY (never in bidirectional/speak_only, never ngl=18!)
    if (
        working.scenario == UsageScenario.LISTEN_ONLY
        and working.tier == QualityTier.ULTRA.value
        and working.mt.model_key in _MT_7B_VRAM_BY_KEY
        and working.mt.n_gpu_layers > 24
    ):
        _vram_99, vram_24 = _MT_7B_VRAM_BY_KEY[working.mt.model_key]
        mt_24 = replace(working.mt, n_gpu_layers=24, vram_mib=vram_24)
        cand_24 = _recompute_recipe(
            working,
            mt=mt_24,
            summary_formula=working.summary_formula.replace(
                f"ngl={working.mt.n_gpu_layers}", "ngl=24"
            ),
        )
        if cand_24.estimated_vram_mib <= safe_budget_mib:
            return TierEvaluation(
                tier=cand_24.tier,
                tier_name_zh=cand_24.tier_name_zh,
                recipe=cand_24,
                allowed=True,
                block_reason="",
                adjusted_ngl=24,
                note_zh="仅译对方短输出模式：已自动将 Hy-MT3-7B 微调至 ngl=24 以适配当前显存",
            )

    # 5. Lite tier always has a zero-VRAM CPU fallback so no machine is ever left stranded
    if working.tier == QualityTier.LITE.value:
        cpu_lite = _to_cpu_safe_lite(working)
        return TierEvaluation(
            tier=cpu_lite.tier,
            tier_name_zh=cpu_lite.tier_name_zh,
            recipe=cpu_lite,
            allowed=True,
            block_reason="",
            adjusted_ngl=0,
            note_zh="当前可用显存不足，轻量档已自动切换纯 CPU 模式确保稳定运行",
        )

    # 6. Otherwise block this tier cleanly with a clear Chinese explanation
    needed_gib = working.estimated_vram_mib / 1024.0
    budget_gib = max(0, safe_budget_mib) / 1024.0
    block_reason = (
        f"当前可用显存不足（该档位需约 {needed_gib:.1f} GB，当前安全预算 {budget_gib:.1f} GB），"
        f"已自动锁定以防爆显存"
    )
    return TierEvaluation(
        tier=working.tier,
        tier_name_zh=working.tier_name_zh,
        recipe=working,
        allowed=False,
        block_reason=block_reason,
        adjusted_ngl=working.mt.n_gpu_layers,
        note_zh=note_zh,
    )


def plan_scenario(
    lang_code: str,
    scenario: UsageScenario | str,
    available_vram_mib: int | None = None,
    requested_tier: QualityTier | str | None = None,
    *,
    local_lang: str = "zh",
    headroom_mib: int = DEFAULT_VRAM_HEADROOM_MIB,
    budget_already_adjusted: bool = False,
) -> ScenarioExecutionPlan:
    """Compute a VRAM-safe execution plan for ``(lang_code, scenario)``.

    - Probes real GPU VRAM automatically when ``available_vram_mib`` is ``None``.
    - Marks every tier with ``allowed: bool`` and a Chinese ``block_reason`` when unsafe.
    - Selects the **highest allowed tier** by default (or when ``requested_tier`` is ``None`` / ``"auto"``).
    - Automatically downgrades an unsafe ``requested_tier`` to the highest safe tier so
      the application can never silently OOM.
    - Enforces strict ``ngl`` invariants: ``bidirectional`` & ``speak_only`` NEVER use partial
      GPU offload (``0 < ngl < 99``); ``ngl=24`` is strictly restricted to ``listen_only``;
      ``ngl=18`` is never used.
    """
    pack = get_language_pack(lang_code)
    eff_scenario = normalize_usage_scenario(scenario)
    loc = (local_lang or "zh").strip().lower() or "zh"

    if available_vram_mib is None:
        vram_info = probe_gpu_vram(headroom_mib=headroom_mib)
        raw_avail_mib = vram_info.free_mib
        safe_budget_mib = vram_info.safe_budget_mib
    else:
        raw_avail_mib = max(0, int(available_vram_mib))
        if budget_already_adjusted:
            safe_budget_mib = raw_avail_mib
        else:
            safe_budget_mib = compute_safe_vram_budget_mib(
                raw_avail_mib, headroom_mib=headroom_mib
            )

    recipes = pack.get_recipes(eff_scenario)
    if not recipes:
        raise ValueError(
            f"LanguagePack '{pack.code}' defines no recipes for scenario '{eff_scenario.value}'"
        )

    loc_pack: LanguagePack | None = None
    if loc != "zh":
        try:
            loc_pack = get_language_pack(loc)
        except Exception:
            loc_pack = None
    adapted_recipes = tuple(_adapt_recipe_for_local_lang(r, loc_pack) for r in recipes)

    evaluations = tuple(_evaluate_recipe_for_budget(r, safe_budget_mib) for r in adapted_recipes)

    # Highest allowed tier (strictly 2 tiers: ultra -> lite)
    highest_allowed = next((ev for ev in evaluations if ev.allowed), evaluations[-1])

    # Parse requested_tier ("auto" / legacy "balanced" / None -> highest safe default)
    req_norm: str | None
    if requested_tier is None:
        req_norm = None
    elif isinstance(requested_tier, QualityTier):
        req_norm = None if requested_tier == QualityTier.BALANCED else requested_tier.value
    else:
        raw_req = str(requested_tier).strip().lower()
        req_norm = None if raw_req in ("", "auto", QualityTier.BALANCED.value) else raw_req

    selected_eval = highest_allowed
    was_downgraded = False
    downgrade_reason = ""

    if req_norm is not None:
        matched = next((ev for ev in evaluations if ev.tier == req_norm), None)
        if matched is not None:
            if matched.allowed:
                selected_eval = matched
            else:
                selected_eval = highest_allowed
                was_downgraded = True
                budget_gib = max(0, safe_budget_mib) / 1024.0
                downgrade_reason = (
                    f"所选「{matched.tier_name_zh}」需约 {matched.recipe.estimated_vram_gib:.1f} GB 显存，"
                    f"超过当前安全显存预算（{budget_gib:.1f} GB），"
                    f"已自动降级为最高安全档位「{highest_allowed.tier_name_zh}」"
                )

    return ScenarioExecutionPlan(
        lang_code=pack.code,
        local_lang=loc,
        scenario=eff_scenario,
        selected_tier=selected_eval.tier,
        selected_recipe=selected_eval.recipe,
        requested_tier=req_norm,
        was_downgraded=was_downgraded,
        downgrade_reason=downgrade_reason,
        available_vram_mib=raw_avail_mib,
        safe_budget_mib=safe_budget_mib,
        tiers=evaluations,
        required_model_keys=selected_eval.recipe.required_model_keys,
    )


__all__ = ["plan_scenario"]
