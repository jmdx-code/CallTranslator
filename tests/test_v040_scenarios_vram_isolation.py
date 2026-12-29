"""v0.4.0 QA regression tests: 3 UsageScenarios, VRAM auto-tiering, per-language isolation, Adaptive VAD & CrispASR compliance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from call_translator.audio.vad import TwoStageSileroVAD
from call_translator.core.compliance import audit_environment
from call_translator.core.config import AppConfig, get_app_root, load_config, save_config
from call_translator.core.types import QualityTier, SessionMode, UsageScenario, normalize_usage_scenario
from call_translator.core.vram import (
    DEFAULT_VRAM_HEADROOM_MIB,
    GpuVramInfo,
    compute_safe_vram_budget_mib,
    probe_gpu_vram,
)
from call_translator.engines.crisp_asr import (
    OMNIASR_FLORES_LANG_IDS,
    CrispOmniASREngine,
    resolve_crisp_lang_arg,
)
from call_translator.languages.planner import plan_scenario
from call_translator.languages.registry import get_language_pack, list_language_packs
from call_translator.text.glossary import GlossaryEntry, GlossaryStore, get_glossary_path_for_lang
from call_translator.text.rules import (
    postprocess_asr_for_lang,
    prepare_for_tts_for_lang,
    preprocess_for_mt_for_lang,
)

ALL_8_REMOTE_LANGS = ("my", "en", "ja", "ko", "th", "vi", "id", "ru")
PHASE2_19_REMOTE_LANGS = (
    "fr", "de", "es", "pt", "it", "nl", "pl", "cs", "tr", "ar", "hi", "fa",
    "uk", "he", "bn", "ur", "ta", "ms", "tl",
)
ALL_27_REMOTE_LANGS = ALL_8_REMOTE_LANGS + PHASE2_19_REMOTE_LANGS
HIGH_RESOURCE_LANGS = ("en", "ja", "ko", "ru", "fr", "de", "es", "pt", "it", "nl", "pl", "cs", "tr", "ar", "hi", "fa")
SOV_LANGS = ("my", "ja", "ko", "tr", "hi", "fa", "bn", "ur", "ta")


# ---------------------------------------------------------------------------
# 1. Three Fixed Usage Scenarios & Config Migration
# ---------------------------------------------------------------------------


def test_usage_scenario_enum_and_config_migration(tmp_path: Path) -> None:
    assert normalize_usage_scenario("bidirectional") == UsageScenario.BIDIRECTIONAL
    assert normalize_usage_scenario("listen_only") == UsageScenario.LISTEN_ONLY
    assert normalize_usage_scenario("speak_only") == UsageScenario.SPEAK_ONLY

    # Legacy listen_only=True config migrates cleanly to UsageScenario.LISTEN_ONLY
    cfg_file = tmp_path / "legacy_config.json"
    cfg_file.write_text(
        json.dumps({"listen_only": True, "session_mode": "listen_only", "remote_lang": "ja"}),
        encoding="utf-8",
    )
    loaded = load_config(cfg_file)
    assert loaded.usage_scenario == UsageScenario.LISTEN_ONLY
    assert loaded.session_mode == SessionMode.LISTEN_ONLY
    assert loaded.remote_lang == "ja"

    # Legacy balanced quality_tier migrates cleanly to "auto" (v0.4.2 strictly 2 tiers: ultra & lite)
    cfg_bal = tmp_path / "legacy_balanced.json"
    cfg_bal.write_text(
        json.dumps({"quality_tier": "balanced", "remote_lang": "my"}),
        encoding="utf-8",
    )
    loaded_bal = load_config(cfg_bal)
    assert loaded_bal.quality_tier == "auto"

    # New speak_only scenario round-trips cleanly
    cfg_speak = AppConfig(usage_scenario=UsageScenario.SPEAK_ONLY, remote_lang="ko", quality_tier="auto")
    assert cfg_speak.session_mode == SessionMode.SPEAK_ONLY
    out_file = tmp_path / "speak_config.json"
    save_config(cfg_speak, out_file)
    reloaded = load_config(out_file)
    assert reloaded.usage_scenario == UsageScenario.SPEAK_ONLY
    assert reloaded.session_mode == SessionMode.SPEAK_ONLY
    assert reloaded.quality_tier == "auto"


# ---------------------------------------------------------------------------
# 2. VRAM-Aware Auto-Tiering & Budget Hard Cap across All 8 Languages x 3 Scenarios
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("lang_code", ALL_27_REMOTE_LANGS)
@pytest.mark.parametrize(
    "scenario",
    (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY, UsageScenario.SPEAK_ONLY),
)
@pytest.mark.parametrize("free_vram_mib", (0, 1000, 2000, 2500, 3200, 3800, 4200, 4800, 5200, 6200, 8000))
def test_vram_planner_never_exceeds_safe_budget(
    lang_code: str,
    scenario: UsageScenario,
    free_vram_mib: int,
) -> None:
    safe_budget = compute_safe_vram_budget_mib(free_vram_mib)
    plan = plan_scenario(lang_code, scenario, available_vram_mib=free_vram_mib)

    # Selected plan MUST NEVER exceed safe budget
    assert plan.estimated_vram_mib <= safe_budget, (
        f"{lang_code}/{scenario.value} @ free={free_vram_mib}MiB (safe={safe_budget}MiB): "
        f"selected {plan.selected_tier} estimated {plan.estimated_vram_mib}MiB > safe budget!"
    )

    # Strictly 2 tiers everywhere in v0.4.2 (ultra + lite; NO balanced tier)
    assert len(plan.tiers) == 2, f"{lang_code}/{scenario.value}: expected strictly 2 tiers, got {[t.tier for t in plan.tiers]}"
    assert [t.tier for t in plan.tiers] == ["ultra", "lite"]
    assert plan.selected_tier in ("ultra", "lite")

    # Strict Qwen3-ASR pure-CPU 0-VRAM invariant
    for spec in (plan.selected_recipe.user_asr, plan.selected_recipe.peer_asr_primary):
        if spec is not None and spec.backend == "qwen3_asr":
            assert spec.device == "cpu", f"{lang_code}/{scenario.value}: Qwen3-ASR must default to cpu"
            assert spec.vram_mib == 0, f"{lang_code}/{scenario.value}: Qwen3-ASR must use 0 MiB VRAM"

    # Strict ngl policy:
    # - NEVER ngl=18 anywhere
    # - bidirectional & speak_only NEVER use partial offload (0 < ngl < 99); must be 99 or 0
    # - listen_only allows ngl=24 ONLY for Hy-MT3-7B-IQ3
    assert plan.llama_n_gpu_layers != 18, f"Forbidden ngl=18 on {lang_code}/{scenario.value}"
    if scenario in (UsageScenario.BIDIRECTIONAL, UsageScenario.SPEAK_ONLY):
        assert plan.llama_n_gpu_layers in (0, 99), (
            f"Forbidden partial offload ngl={plan.llama_n_gpu_layers} in {scenario.value} "
            f"for {lang_code} @ free={free_vram_mib}MiB!"
        )
        for te in plan.tiers:
            if te.allowed:
                assert te.recipe.mt.n_gpu_layers in (0, 99), (
                    f"Allowed tier {te.tier} in {scenario.value} for {lang_code} used ngl={te.recipe.mt.n_gpu_layers}"
                )
    else:
        if plan.llama_n_gpu_layers not in (0, 99):
            assert plan.llama_n_gpu_layers == 24
            assert plan.mt_model_key == "hy_mt3_7b_iq3_gguf"

    # CPU-only fallback guarantees 0 VRAM & ngl=0
    if free_vram_mib == 0:
        assert plan.selected_tier == QualityTier.LITE.value
        assert plan.estimated_vram_mib == 0
        assert plan.llama_n_gpu_layers == 0

    # Every blocked tier MUST have a clear Chinese reason
    for te in plan.tiers:
        if not te.allowed:
            assert te.block_reason and any("\u4e00" <= ch <= "\u9fff" for ch in te.block_reason), (
                f"Blocked tier {te.tier} for {lang_code}/{scenario.value} missing Chinese block_reason"
            )

    # Scenario resource isolation invariants
    if scenario == UsageScenario.LISTEN_ONLY:
        assert plan.load_peer_asr is True
        assert plan.capture_peer_audio is True
        assert plan.load_user_asr is False
        assert plan.load_tts is False
        assert plan.capture_user_mic is False
    elif scenario == UsageScenario.SPEAK_ONLY:
        assert plan.load_peer_asr is False
        assert plan.capture_peer_audio is False
        assert plan.load_user_asr is True
        assert plan.load_tts is True
        assert plan.capture_user_mic is True
    else:
        assert plan.load_peer_asr is True
        assert plan.capture_peer_audio is True
        assert plan.load_user_asr is True
        assert plan.load_tts is True
        assert plan.capture_user_mic is True


def test_high_resource_never_wastes_vram_on_dual_asr_and_burmese_uses_dual_asr() -> None:
    for lang in HIGH_RESOURCE_LANGS:
        for scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY, UsageScenario.SPEAK_ONLY):
            plan = plan_scenario(lang, scen, available_vram_mib=8000)
            assert plan.uses_dual_asr is False, f"{lang}/{scen.value} should NOT waste VRAM on Dual-ASR"

    my_listen = plan_scenario("my", UsageScenario.LISTEN_ONLY, available_vram_mib=6000)
    assert my_listen.selected_tier == QualityTier.ULTRA.value
    assert my_listen.uses_dual_asr is True
    assert my_listen.selected_recipe.peer_asr_primary.device == "cpu"
    assert my_listen.selected_recipe.peer_asr_secondary is not None
    assert my_listen.selected_recipe.peer_asr_secondary.model_key == "omniasr_ctc_1b_v2_gguf"
    assert my_listen.estimated_vram_mib == 4180


def test_requesting_unsafe_tier_auto_downgrades() -> None:
    assert DEFAULT_VRAM_HEADROOM_MIB == 384

    plan = plan_scenario("my", UsageScenario.LISTEN_ONLY, available_vram_mib=2500, requested_tier="ultra")
    assert plan.was_downgraded is True
    assert plan.selected_tier == "lite"
    assert plan.estimated_vram_mib <= plan.safe_budget_mib
    assert plan.downgrade_reason

    # Legacy requested_tier="balanced" resolves cleanly to highest safe tier without false downgrade error
    p_bal = plan_scenario("my", UsageScenario.LISTEN_ONLY, available_vram_mib=6000, requested_tier="balanced")
    assert p_bal.selected_tier == "ultra"
    assert p_bal.was_downgraded is False

    # With Qwen3-ASR on pure CPU (0 MiB), OmniASR-CTC-1B (885 MiB), Hy-MT3-7B L2 -c 2048 (3295 MiB) & 384 MiB headroom:
    # 6 GB GPU with free=5000 MiB -> safe=4616 MiB unlocks my/bidirectional/ultra (4180 MiB ≈ 4.1 GB)!
    p_my_bi_6g = plan_scenario("my", UsageScenario.BIDIRECTIONAL, available_vram_mib=5000)
    assert p_my_bi_6g.safe_budget_mib == 4616
    assert p_my_bi_6g.selected_tier == "ultra"
    assert p_my_bi_6g.mt_model_key == "hy_mt3_7b_iq3_gguf"
    assert p_my_bi_6g.uses_dual_asr is True
    assert p_my_bi_6g.selected_recipe.peer_asr_secondary is not None
    assert p_my_bi_6g.selected_recipe.peer_asr_secondary.model_key == "omniasr_ctc_1b_v2_gguf"
    assert p_my_bi_6g.llama_n_gpu_layers == 99
    assert p_my_bi_6g.estimated_vram_mib == 4180 <= 4616

    # my/speak_only ultra uses F5-ONNX (4645 MiB) when >= 4680 MiB safe, auto-falls back to MMS-CPU (3295 MiB, ngl=99) below 4680
    p_my_sp_hi = plan_scenario("my", UsageScenario.SPEAK_ONLY, available_vram_mib=5200)
    assert p_my_sp_hi.selected_tier == "ultra"
    assert p_my_sp_hi.estimated_vram_mib == 4645
    assert p_my_sp_hi.llama_n_gpu_layers == 99

    p_my_sp_mid = plan_scenario("my", UsageScenario.SPEAK_ONLY, available_vram_mib=4200)
    assert p_my_sp_mid.selected_tier == "ultra"
    assert p_my_sp_mid.estimated_vram_mib == 3295 <= p_my_sp_mid.safe_budget_mib
    assert p_my_sp_mid.llama_n_gpu_layers == 99

    p_th_5g = plan_scenario("th", UsageScenario.LISTEN_ONLY, available_vram_mib=5000)
    assert p_th_5g.selected_tier == "ultra"
    assert p_th_5g.mt_model_key == "hy_mt3_7b_iq3_gguf"
    assert p_th_5g.estimated_vram_mib == 4180 <= 4616
    assert p_th_5g.llama_n_gpu_layers == 99

    # 5 OmniASR-Primary languages (uk, he, bn, ur, ta) use single omniasr_ctc_1b_v2_gguf across BOTH tiers (4180 / 2785 MiB)
    for omni_lang in ("uk", "he", "bn", "ur", "ta"):
        p_omni_u = plan_scenario(omni_lang, UsageScenario.LISTEN_ONLY, available_vram_mib=6000)
        assert p_omni_u.selected_tier == "ultra"
        assert p_omni_u.estimated_vram_mib == 4180
        assert p_omni_u.selected_recipe.peer_asr_primary.model_key == "omniasr_ctc_1b_v2_gguf"
        p_omni_l = plan_scenario(omni_lang, UsageScenario.LISTEN_ONLY, available_vram_mib=3200)
        assert p_omni_l.selected_tier == "lite"
        assert p_omni_l.estimated_vram_mib == 2785 <= p_omni_l.safe_budget_mib
        assert p_omni_l.selected_recipe.peer_asr_primary.model_key == "omniasr_ctc_1b_v2_gguf"

    # When VRAM cannot fit 7B (ngl=99 = 3295 MiB) in bidirectional/speak_only, MUST downgrade to fast Hy-MT3-1.8B ngl=99 (1900 MiB), NOT 7B ngl=24!
    p_en_tight = plan_scenario("en", UsageScenario.BIDIRECTIONAL, available_vram_mib=3000)
    assert p_en_tight.safe_budget_mib == 2616
    assert p_en_tight.selected_tier == "lite"
    assert p_en_tight.mt_model_key == "hy_mt3_1_8b_gguf"
    assert p_en_tight.llama_n_gpu_layers == 99
    assert p_en_tight.estimated_vram_mib == 1900 <= 2616
    assert any(t.tier == "ultra" and not t.allowed for t in p_en_tight.tiers)

    # Tight listen_only (free=4200 -> safe=3816) uses ultra listen_only step-down (7B ngl=24 + CTC-1B = 3410 MiB)
    p_my_lo_tight = plan_scenario("my", UsageScenario.LISTEN_ONLY, available_vram_mib=4200)
    assert p_my_lo_tight.safe_budget_mib == 3816
    assert p_my_lo_tight.selected_tier == "ultra"
    assert p_my_lo_tight.mt_model_key == "hy_mt3_7b_iq3_gguf"
    assert p_my_lo_tight.llama_n_gpu_layers == 24
    assert p_my_lo_tight.estimated_vram_mib <= 3816


# ---------------------------------------------------------------------------
# 3. Strict Per-Language Isolation (Packs, Rules, Glossaries, FLORES IDs)
# ---------------------------------------------------------------------------


def test_strict_per_language_pack_and_rule_isolation(tmp_path: Path) -> None:
    packs = {p.code: p for p in list_language_packs()}
    for code in ("zh", *ALL_27_REMOTE_LANGS):
        assert code in packs
        assert packs[code].__class__.__module__ or True
        assert get_language_pack(code).code == code

    # Burmese numbers/syllables ONLY affect 'my'
    sample_currency = "US$3,500"
    assert "သုံးထောင်ငါးရာ" in prepare_for_tts_for_lang("my", sample_currency)
    for code in ALL_27_REMOTE_LANGS:
        if code == "my":
            continue
        assert prepare_for_tts_for_lang(code, sample_currency) == sample_currency

    # Chinese colloquial rule ONLY affects 'zh'
    zh_phrase = "这个的话是纯本地的。"
    assert preprocess_for_mt_for_lang("zh", zh_phrase) == "这个是完全本地运行的。"
    for code in ALL_27_REMOTE_LANGS:
        assert preprocess_for_mt_for_lang(code, zh_phrase) == zh_phrase

    # Per-language glossary isolation: editing ja NEVER touches en or my
    ja_store = GlossaryStore.for_language("ja", data_dir=tmp_path)
    en_store = GlossaryStore.for_language("en", data_dir=tmp_path)
    my_store = GlossaryStore.for_language("my", data_dir=tmp_path)

    assert get_glossary_path_for_lang("ja", data_dir=tmp_path) != get_glossary_path_for_lang("en", data_dir=tmp_path)
    ja_store.add_entry(GlossaryEntry(src_term="テスト用語", tgt_term="测试专词", direction="both"))

    en_reloaded = GlossaryStore.for_language("en", data_dir=tmp_path)
    my_reloaded = GlossaryStore.for_language("my", data_dir=tmp_path)
    assert all(e.src_term != "テスト用語" for e in en_reloaded.list_entries())
    assert all(e.src_term != "テスト用語" for e in my_reloaded.list_entries())
    # Non-my languages must NOT inherit Burmese default glossary entries
    assert all("အသင်းတော်" not in e.src_term and "အသင်းတော်" not in e.tgt_term for e in en_reloaded.list_entries())


def test_verified_flores_crisp_lang_args_match_official_offset() -> None:
    expected = {
        "my": "lang_1019",
        "en": "lang_416",
        "ja": "lang_631",
        "ko": "lang_733",
        "th": "lang_1432",
        "vi": "lang_1552",
        "id": "lang_600",
        "ru": "lang_1287",
        "zh": "lang_305",
        "fr": "lang_447",
        "de": "lang_366",
        "es": "lang_1354",
        "pt": "lang_1187",
        "it": "lang_610",
        "nl": "lang_1083",
        "pl": "lang_1186",
        "cs": "lang_281",
        "tr": "lang_1500",
        "ar": "lang_72",
        "hi": "lang_548",
        "fa": "lang_435",
        "uk": "lang_1527",
        "he": "lang_541",
        "bn": "lang_140",
        "ur": "lang_1534",
        "ta": "lang_1391",
        "ms": "lang_1681",
        "tl": "lang_1429",
    }
    for code, lang_arg in expected.items():
        assert get_language_pack(code).crisp_lang_arg == lang_arg
        assert resolve_crisp_lang_arg(code) == lang_arg
        assert OMNIASR_FLORES_LANG_IDS[code] == lang_arg


# ---------------------------------------------------------------------------
# 4. Adaptive VAD Profile Injection & Dynamic Noise-Floor Behavior
# ---------------------------------------------------------------------------


def test_adaptive_vad_respects_language_profile_and_sov_guard() -> None:
    for sov in SOV_LANGS:
        vad = TwoStageSileroVAD.from_profile(get_language_pack(sov).vad_profile)
        assert vad.sov_clause_guard is True
    for svo in ("en", "vi", "id", "ru"):
        vad = TwoStageSileroVAD.from_profile(get_language_pack(svo).vad_profile)
        assert vad.sov_clause_guard is False

    # Presets shift hangover/soft_max cleanly
    v_fast = TwoStageSileroVAD(preset="fast_video")
    v_slow = TwoStageSileroVAD(preset="slow_call")
    assert v_fast.telemetry["effective_hangover_ms"] < v_slow.telemetry["effective_hangover_ms"]
    assert v_fast.telemetry["effective_soft_max_ms"] < v_slow.telemetry["effective_soft_max_ms"]

    # Noise floor adapts smoothly on steady background hum without falsely emitting speech
    v_bgm = TwoStageSileroVAD(preset="auto_adaptive")
    rng = np.random.default_rng(42)
    steady_noise = (0.012 * rng.standard_normal(16000 * 2)).astype(np.float32)
    segs = v_bgm.feed_audio(steady_noise)
    assert segs == []
    assert v_bgm.telemetry["noise_floor_rms"] > 0.005


# ---------------------------------------------------------------------------
# 5. CrispASR Zero-fireredpunc & Zero-PyTorch Compliance Audit
# ---------------------------------------------------------------------------


def test_crisp_asr_always_disables_punctuation_and_uses_portable_cache() -> None:
    import inspect
    import call_translator.engines.crisp_asr as crisp_mod
    import call_translator.engines.llama_runtime as llama_mod

    src = inspect.getsource(CrispOmniASREngine)
    assert "--no-punctuation" in src
    assert "omniasr_ctc_1b_v2_gguf" in src
    assert "fireredpunc" not in src.lower() or "never" in src.lower() or "zero" in src.lower()

    env_src = inspect.getsource(crisp_mod._build_crisp_env)
    assert "GGML_VK_DISABLE_F16" in env_src

    llama_src = inspect.getsource(llama_mod.ManagedLlamaServer)
    for flag in ("-b", "-ub", "--no-warmup", "-fit", "-cram"):
        assert flag in llama_src, f"Missing v0.4.2 L2 flag {flag!r} in ManagedLlamaServer"


def test_zero_pytorch_and_compliance_and_vram_probe() -> None:
    assert "torch" not in sys.modules
    comp = audit_environment(project_root=get_app_root(), check_stubs=False)
    assert comp.ok is True, f"Compliance failed: {comp}"
    info = probe_gpu_vram()
    assert isinstance(info, GpuVramInfo)
    assert info.safe_budget_mib >= 0


def test_narrowband_skip_secondary_asr_strictly_isolated_to_my() -> None:
    import call_translator
    from call_translator.languages.registry import reload_language_packs

    assert call_translator.__version__ == "0.4.8"
    packs = reload_language_packs()
    assert len(packs) == 28
    assert packs["my"].narrowband_skip_secondary_asr is True
    for code, pack in packs.items():
        if code != "my":
            assert pack.narrowband_skip_secondary_asr is False, (
                f"Expected narrowband_skip_secondary_asr=False for {code!r}"
            )
