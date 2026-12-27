"""Stage-2 black-box acceptance & unit baseline tests for compliance, paths, config, text, glossary, and echo guard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from call_translator.core.compliance import (
    REQUIRED_STUB_MODULES,
    audit_environment,
    configure_offline_env,
    install_f5_stubs,
)
from call_translator.core.config import (
    AppConfig,
    get_app_root,
    load_config,
    save_config,
)
from call_translator.core.model_paths import (
    ALL_MODEL_SPECS,
    EXTRA_MODEL_SPECS,
    LEGACY_MODEL_KEYS,
    MODEL_SPECS,
    all_required_models_cached,
    resolve_model_path,
    resolve_model_status,
)
from call_translator.core.types import GlossaryDirection, ModelTier, SessionMode
from call_translator.text.burmese_numbers import (
    expand_burmese_numbers_and_tags,
    int_to_burmese_words,
    merge_burmese_syllables,
    normalize_for_mms_tts,
    normalize_myanmar_digits,
)
from call_translator.text.echo_guard import EchoGuard, normalize_for_echo_compare
from call_translator.text.glossary import (
    GlossaryEntry,
    GlossaryStore,
    strip_residual_anchors,
)


# ---------------------------------------------------------------------------
# 1. Compliance, F5 stubs & torchaudio soundfile patch
# ---------------------------------------------------------------------------


def test_install_f5_stubs_and_torchaudio_soundfile_patch(tmp_path: Path) -> None:
    install_f5_stubs()

    for mod_name in REQUIRED_STUB_MODULES:
        assert mod_name in sys.modules, f"{mod_name} missing from sys.modules"
        mod = sys.modules[mod_name]
        assert getattr(mod, "__file__", None) is None, f"{mod_name} should be an in-memory stub"

    # Verify stubbed APIs behave safely
    import matplotlib.pyplot as plt
    import pypinyin
    import rjieba
    from f5_tts.model.trainer import Trainer
    from pydub import AudioSegment

    assert Trainer is object
    assert AudioSegment is object
    assert list(rjieba.cut("测试")) == ["测", "试"]
    assert pypinyin.lazy_pinyin("ab", style=pypinyin.Style.TONE3) == ["a", "b"]
    assert plt.subplots() == (None, None)

    # Verify torchaudio.load / torchaudio.save round-trip via soundfile when PyTorch is installed
    try:
        import torch
        import torchaudio
    except ImportError:
        return

    wav_path = tmp_path / "roundtrip.wav"
    sr = 24000
    t = np.linspace(0.0, 0.1, int(sr * 0.1), endpoint=False, dtype=np.float32)
    waveform = torch.from_numpy((0.25 * np.sin(2.0 * np.pi * 440.0 * t))[None, :])

    torchaudio.save(str(wav_path), waveform, sr)
    assert wav_path.is_file()

    loaded_wav, loaded_sr = torchaudio.load(str(wav_path))
    assert loaded_sr == sr
    assert loaded_wav.shape == waveform.shape
    assert loaded_wav.dtype == torch.float32
    assert torch.allclose(loaded_wav, waveform, atol=1e-4)


def test_audit_environment_passes_cleanly() -> None:
    install_f5_stubs()
    result = audit_environment(project_root=get_app_root(), check_stubs=True)
    assert result.ok is True, (
        f"Compliance audit failed: pkgs={result.forbidden_packages}, "
        f"src={result.source_violations}, stubs={result.stub_issues}"
    )
    assert result.forbidden_packages == []
    assert result.source_violations == []
    assert result.stub_issues == []


def test_audit_environment_detects_forbidden_patterns_in_isolated_tree(tmp_path: Path) -> None:
    install_f5_stubs()
    src_dir = tmp_path / "src" / "bad_pkg"
    src_dir.mkdir(parents=True)
    bad_file = src_dir / "leak.py"
    bad_file.write_text(
        "import pypinyin\n"
        "MODE = 'PROCESS_' + 'LOOPBACK'\n"
        "FLAG = 'PROCESS_LOOPBACK'\n"
        "MIRROR = 'https://hf-mirror.com'\n",
        encoding="utf-8",
    )

    result = audit_environment(project_root=tmp_path, check_stubs=True)
    assert result.ok is False
    joined = "\n".join(result.source_violations)
    assert "pypinyin" in joined
    assert "PROCESS_LOOPBACK" in joined
    assert "hf-mirror.com" in joined


def test_configure_offline_env_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)

    configure_offline_env(True)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"

    configure_offline_env(False)
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ


# ---------------------------------------------------------------------------
# 2. Local model path resolution (zero network calls)
# ---------------------------------------------------------------------------


def test_resolve_all_10_models_locally_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    if not (get_app_root() / "bench" / "models").is_dir():
        pytest.skip("Local bench/models cache not present on CI runner")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    import huggingface_hub

    def _forbid_network(*_args, **_kwargs):
        raise AssertionError("Network download must never be called during resolve_model_path()")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _forbid_network)

    assert len(MODEL_SPECS) == 10
    for spec in MODEL_SPECS:
        resolved = resolve_model_path(spec.key)
        assert resolved.is_dir(), f"{spec.key} resolved path missing: {resolved}"
        for req_file in spec.required_files:
            assert (resolved / req_file).is_file(), f"{spec.key} missing {req_file} in {resolved}"

        status = resolve_model_status(spec.repo_id)
        assert status.is_ready is True
        assert status.resolved_path == resolved

    assert all_required_models_cached() is True
    assert all_required_models_cached(ModelTier.FLAGSHIP) is True
    assert all_required_models_cached(ModelTier.LOW_VRAM) is True
    assert all_required_models_cached(ModelTier.CPU_FALLBACK) is True


def test_resolve_model_path_errors_on_unknown_or_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(KeyError):
        resolve_model_path("nonexistent/model_key")

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty_hub"))
    with pytest.raises(FileNotFoundError):
        resolve_model_path("facebook/mms-tts-mya", app_root=tmp_path)


def test_extra_and_all_model_specs_cover_all_registry_languages() -> None:
    from call_translator.languages import LANGUAGE_PROFILES, compute_required_models

    assert len(LEGACY_MODEL_KEYS) == 10
    assert [s.key for s in MODEL_SPECS] == list(LEGACY_MODEL_KEYS)

    expected_extra = {
        "myanmar_asr_onnx",
        "f5_myanmar_onnx",
        "mms_tts_tha_onnx",
        "mms_tts_kor_onnx",
        "mms_tts_mya_onnx",
        "piper_en_us_onnx",
        "piper_vi_vn_onnx",
        "piper_id_id_onnx",
        "piper_ru_ru_onnx",
        "kokoro_82m_onnx",
        "mms_tts_tha",
        "mms_tts_kor",
        "mms_tts_eng",
        "mms_tts_vie",
        "mms_tts_ind",
        "mms_tts_rus",
    }
    assert expected_extra.issubset(EXTRA_MODEL_SPECS.keys())
    for mms_key in (
        "mms_tts_tha",
        "mms_tts_kor",
        "mms_tts_eng",
        "mms_tts_vie",
        "mms_tts_ind",
        "mms_tts_rus",
    ):
        assert "tokenizer_config.json" in EXTRA_MODEL_SPECS[mms_key].required_files
    assert set(ALL_MODEL_SPECS.keys()) == set(LEGACY_MODEL_KEYS) | set(EXTRA_MODEL_SPECS.keys())
    assert ALL_MODEL_SPECS["myanmar_asr_onnx"].is_custom_repo is True
    assert ALL_MODEL_SPECS["myanmar_asr_onnx"].hf_subpath == "asr/myanmar_conformer_onnx"

    # Every language profile and pair must resolve in ALL_MODEL_SPECS with zero KeyError
    for lang_code, prof in LANGUAGE_PROFILES.items():
        for k in (*prof.asr_model_keys, *prof.mt_model_keys, *prof.tts_model_keys):
            assert k in ALL_MODEL_SPECS, f"{lang_code} references unknown model key {k!r}"
        for lo in (False, True):
            plan = compute_required_models("zh", lang_code, listen_only=lo)
            for k in plan.required_model_keys:
                assert k in ALL_MODEL_SPECS
                st = resolve_model_status(k)
                assert st.key == k


# ---------------------------------------------------------------------------
# 3. AppConfig defaults & persistence
# ---------------------------------------------------------------------------


def test_app_config_privacy_and_safety_defaults(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.record_subtitles is False
    assert cfg.confirm_before_speak is False
    assert cfg.offline_only is True
    assert cfg.vad_preroll_frames == 8
    assert cfg.vad_min_speech_ms == 450
    assert cfg.vad_max_utterance_ms == 9000

    cfg_path = tmp_path / "cfg" / "config.json"
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.record_subtitles is False
    assert loaded.confirm_before_speak is False
    assert loaded.model_tier == ModelTier.FLAGSHIP
    assert loaded.session_mode == SessionMode.BIDIRECTIONAL
    assert loaded.loopback_muted is False
    assert loaded.overlay_font_size == 15
    assert loaded.overlay_show_source is True

    # Verify LISTEN_ONLY mode & overlay preference persistence + font size clamping
    cfg2 = AppConfig(
        session_mode=SessionMode.LISTEN_ONLY,
        overlay_font_size=20,
        overlay_show_source=False,
    )
    cfg2_path = tmp_path / "cfg" / "config_lo.json"
    save_config(cfg2, cfg2_path)
    loaded2 = load_config(cfg2_path)
    assert loaded2.session_mode == SessionMode.LISTEN_ONLY
    assert loaded2.overlay_font_size == 20
    assert loaded2.overlay_show_source is False
    assert AppConfig.from_dict({"overlay_font_size": 99}).overlay_font_size == 26
    assert AppConfig.from_dict({"overlay_font_size": 4}).overlay_font_size == 11


# ---------------------------------------------------------------------------
# 4. Burmese numbers, currencies, times, tags & syllable merger
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_input", "expected_substrings"),
    [
        ("US$3,500", ["သုံးထောင်ငါးရာ ဒေါ်လာ"]),
        ("3500 美元", ["သုံးထောင်ငါးရာ ဒေါ်လာ"]),
        ("¥3,500", ["သုံးထောင်ငါးရာ ယွမ်"]),
        ("3500 元", ["သုံးထောင်ငါးရာ ယွမ်"]),
        ("3,500 Ks", ["သုံးထောင်ငါးရာ ကျပ်"]),
        ("ဒေါ်လာ 3500", ["သုံးထောင်ငါးရာ ဒေါ်လာ"]),
        ("အမေရိကန်ဒေါ်လာ ၃၅၀၀", ["သုံးထောင်ငါးရာ ဒေါ်လာ"]),
        ("15%", ["တစ်ဆယ်ငါး ရာခိုင်နှုန်း"]),
        ("၁၅%", ["တစ်ဆယ်ငါး ရာခိုင်နှုန်း"]),
        ("8:30", ["ရှစ် နာရီ သုံးဆယ် မိနစ်"]),
        ("၂ နာရီ", ["နှစ် နာရီ"]),
        ("3.14", ["သုံး ဒသမ တစ် လေး"]),
        ("၀.၅", ["သုည ဒသမ ငါး"]),
        ("-25", ["အနှုတ် နှစ်ဆယ်ငါး"]),
        ("091234567", ["သုည ကိုး တစ် နှစ် သုံး လေး ငါး ခြောက် ခုနစ်"]),
        ("1234567", ["တစ် နှစ် သုံး လေး ငါး ခြောက် ခုနစ်"]),
        ("-$12.50", ["အနှုတ် တစ်ဆယ်နှစ် ဒသမ ငါး သုည ဒေါ်လာ"]),
        ("09-123-456789", ["သုည ကိုး တစ် နှစ် သုံး လေး ငါး ခြောက် ခုနစ် ရှစ် ကိုး"]),
        ("မော်ဒယ် A200", ["မော်ဒယ်", "အေ နှစ် သုည သုည"]),
    ],
)
def test_expand_burmese_numbers_and_tags(raw_input: str, expected_substrings: list[str]) -> None:
    expanded = expand_burmese_numbers_and_tags(raw_input)
    assert not any(ch.isascii() and ch.isalnum() for ch in expanded), (
        f"Residual ASCII alphanumeric leaked in {expanded!r}"
    )
    assert not any("၀" <= ch <= "၉" for ch in expanded), (
        f"Unconverted Burmese digits leaked in {expanded!r}"
    )
    for part in expected_substrings:
        assert part in expanded, f"Expected {part!r} in {expanded!r}"


def test_normalize_myanmar_digits_and_int_to_words() -> None:
    assert normalize_myanmar_digits("၀၁၂၃၄၅၆၇၈၉") == "0123456789"
    assert int_to_burmese_words(0) == "သုည"
    assert int_to_burmese_words(-7) == "အနှုတ် ခုနစ်"
    assert int_to_burmese_words(250000) == "နှစ်သိန်းငါးသောင်း"


def test_merge_burmese_syllables() -> None:
    raw = "မ င်္ဂ လာ ပါ ။ နေ ကော င်း လား ၊ ဟု တ် ကဲ့ ။"
    merged = merge_burmese_syllables(raw)
    assert merged == "မင်္ဂလာပါ။ နေကောင်းလား၊ ဟုတ်ကဲ့။"
    assert merge_burmese_syllables("   ") == ""


def test_split_burmese_clauses_sov_safe_and_anti_truncation() -> None:
    from call_translator.text.burmese_numbers import split_burmese_clauses

    # Short utterance (<14 syllables) stays intact so SOV verb/negation is never split
    short_my = "လူ တစ် ယောက် က ဦး ဆောင် နေ တာ မ ဟုတ် ဘူး"
    assert split_burmese_clauses(short_my) == ["လူတစ်ယောက်ကဦးဆောင်နေတာမဟုတ်ဘူး"]

    # Long multi-clause spoken Burmese splits cleanly on strong final particles without breaking negation
    long_my = (
        "တင်း နော် တာ လ ရီ က မှန် ချက် နော် စာ ဘယ် က လာ လဲ "
        "ပါ ပေး ကြောင်း မြောက် နေ ပေါ့ အဲ့ ဒါ ဆက် ပေး မ မယ် မ စောင့် နေ တယ်"
    )
    clauses = split_burmese_clauses(long_my)
    assert len(clauses) >= 2
    assert "ဘယ်ကလာလဲ" in clauses[0]
    assert "စောင့်နေတယ်" in clauses[-1]


def test_glossary_myanmar_asr_correction_matches_spaced_and_merged() -> None:
    store = GlossaryStore([
        GlossaryEntry("တင်းနော်", "အသင်းတော်", GlossaryDirection.MY_ASR_FIX, True, "Church ASR fix"),
        GlossaryEntry("နိဗ္ဗာန်", "အသင်းတော်", GlossaryDirection.MY_ASR_FIX, True, "Church ASR fix 2"),
    ])
    # Matches space-separated raw ASR syllables AND preserves spacing for clause splitter
    fixed_spaced, hits1 = store.apply_myanmar_asr_corrections("တင်း နော် ဆို တာ ဘာ လဲ")
    assert "အသင်းတော်" in fixed_spaced
    assert "တင်းနော်->အသင်းတော်" in hits1
    assert "ဆို တာ ဘာ လဲ" in fixed_spaced

    # Also matches merged Burmese text
    fixed_merged, hits2 = store.apply_myanmar_asr_corrections("နိဗ္ဗာန်ဆိုတာဘယ်ကလာလဲ")
    assert fixed_merged == "အသင်းတော်ဆိုတာဘယ်ကလာလဲ"
    assert "နိဗ္ဗာန်->အသင်းတော်" in hits2


def test_normalize_colloquial_zh_and_split_zh_sentences() -> None:
    from call_translator.engines.translator import normalize_colloquial_zh, split_zh_sentences

    assert normalize_colloquial_zh("这个的话是纯本地的。") == "这个是完全本地运行的。"
    assert normalize_colloquial_zh("对啊。声音还是有点小问题。行,那先这样了。") == "对啊。声音还是有点小问题。好的,那先这样了。"
    assert normalize_colloquial_zh("没听清？") == "你没有听清楚吗？"
    assert normalize_colloquial_zh("能把缅文贴到一个表格上给我吗？") == "能把缅甸语文字贴到一个表格上给我吗？"
    # Respects user-protected glossary term if explicitly added
    assert normalize_colloquial_zh("把缅文发给我", protected_terms={"缅文"}) == "把缅文发给我"

    parts = split_zh_sentences("对啊。声音还是有点小问题。好的,那先这样了。")
    assert parts == ["对啊。", "声音还是有点小问题。", "好的,那先这样了。"]


def test_isolated_language_registry_and_minimal_model_plan() -> None:
    from call_translator.languages import (
        compute_required_models,
        get_language_profile,
        get_rule_pack,
        list_languages,
    )

    assert len(list_languages(include_tier1=True)) >= 8
    assert get_language_profile("my").word_order == "SOV"
    assert get_language_profile("en").qwen3_asr_lang == "English"

    # Rule packs stay strictly isolated: Burmese syllable merger/number expander only runs for 'my'
    assert get_rule_pack("en").prepare_for_tts("US$3,500") == "US$3,500"
    assert "သုံးထောင်ငါးရာ" in get_rule_pack("my").prepare_for_tts("US$3,500")
    assert get_rule_pack("th").preprocess_for_mt("这个的话是纯本地的。") == "这个的话是纯本地的。"
    assert get_rule_pack("zh").preprocess_for_mt("这个的话是纯本地的。") == "这个是完全本地运行的。"

    # Minimal model calculation: listen_only never downloads local ASR or TTS
    plan_lo = compute_required_models("zh", "my", listen_only=True)
    assert plan_lo.required_model_keys == ("myanmar_asr_onnx", "hy_mt3_1_8b_gguf")

    plan_en = compute_required_models("zh", "en", listen_only=False)
    assert "qwen3_asr_0_6b_gguf" in plan_en.required_model_keys
    assert "hy_mt3_1_8b_gguf" in plan_en.required_model_keys
    assert "piper_en_us_onnx" in plan_en.required_model_keys
    assert "myanmar_asr_onnx" not in plan_en.required_model_keys
    assert "f5_myanmar_onnx" not in plan_en.required_model_keys


def test_hymt2_helpers_and_llama_server_resolution() -> None:
    from call_translator.engines.chinese_asr import can_use_qwen3_asr
    from call_translator.engines.llama_runtime import resolve_llama_server_path
    from call_translator.engines.translator import (
        _clean_hymt_burmese,
        _repair_near_miss_glossary_term,
        can_use_hy_mt2,
    )

    if (get_app_root() / "bench" / "models").is_dir():
        assert resolve_llama_server_path() is not None
        assert can_use_qwen3_asr() is True
        assert can_use_hy_mt2() is True
    assert _clean_hymt_burmese("“မကြားရဘူးလား？”") == "မကြားရဘူးလား?"
    repaired = _repair_near_miss_glossary_term(
        "ရန်ကုန်၏ အကောက်ခွန်ရှင်လင်းလင်းခကို ပေးပါ။",
        "အကောက်ခွန်ရှင်းလင်းခ",
    )
    assert "အကောက်ခွန်ရှင်းလင်းခကို" in repaired


def test_normalize_for_mms_tts_vocab_filter() -> None:
    # Build a small representative MMS-style Myanmar char set (no ASCII digits/letters, no '၊'/'။')
    sample_text = "မော်ဒယ် A200 က US$3,500 ပါ။"
    expanded = expand_burmese_numbers_and_tags(sample_text)
    valid_chars = {ch for ch in expanded if ch not in {"၊", "။"}}
    filtered = normalize_for_mms_tts(sample_text, valid_chars)

    assert "၊" not in filtered and "။" not in filtered
    assert "အေ နှစ် သုည သုည" in filtered
    assert "သုံးထောင်ငါးရာ ဒေါ်လာ" in filtered
    assert set(filtered).issubset(valid_chars | {" "})


# ---------------------------------------------------------------------------
# 5. Dynamic directional glossary & anchor protection
# ---------------------------------------------------------------------------


def test_glossary_rules_and_json_roundtrip(tmp_path: Path) -> None:
    store = GlossaryStore()
    zh_my_terms = {e.src_term: e.tgt_term for e in store.list_entries(GlossaryDirection.ZH_TO_MY, enabled_only=True)}
    en_my_terms = {e.src_term: e.tgt_term for e in store.list_entries(GlossaryDirection.EN_TO_MY, enabled_only=True)}

    assert zh_my_terms["清关费"] == "အကောက်ခွန်ရှင်းလင်းခ"
    assert zh_my_terms["确认单"] == "အတည်ပြုစာရွက်"
    assert zh_my_terms["型号A200"] == "မော်ဒယ် A200"
    assert zh_my_terms["仰光"] == "ရန်ကုန်"
    assert en_my_terms["Yangon"] == "ရန်ကုန်"

    store.add_entry(GlossaryEntry("မင်္ဂလာပါ", "你好", GlossaryDirection.MY_TO_ZH, True, "Greeting"))
    json_path = tmp_path / "glossary.json"
    store.save_json(json_path)
    reloaded = GlossaryStore.load_json(json_path)

    my_zh_terms = {e.src_term: e.tgt_term for e in reloaded.list_entries(GlossaryDirection.MY_TO_ZH)}
    assert my_zh_terms["မင်္ဂလာပါ"] == "你好"

    my_zh_out, my_zh_hits = reloaded.apply_boundary_replacements("မင်္ဂလာပါ ခင်ဗျာ", GlossaryDirection.MY_TO_ZH)
    assert "你好" in my_zh_out
    assert my_zh_hits == ["မင်္ဂလာပါ->你好"]


def test_glossary_protect_restore_and_corrupted_anchor_fallback() -> None:
    store = GlossaryStore()
    zh_src = "请把型号A200的清关费和确认单发到仰光。"
    masked, anchor_map = store.protect_zh_terms(zh_src)

    assert len(anchor_map) == 4
    for tok in anchor_map:
        assert tok in masked

    # Case A: Clean 1:1 survival through NLLB hops
    simulated_my_clean = " ".join(anchor_map.keys()) + " ကို ပို့ပေးပါ။"
    restored, hits, ok = store.apply_protected_terms(simulated_my_clean, anchor_map)
    assert ok is True
    assert len(hits) == 4
    assert "XTERM" not in restored
    assert "မော်ဒယ် A200" in restored
    assert "အကောက်ခွန်ရှင်းလင်းခ" in restored
    assert "အတည်ပြုစာရွက်" in restored
    assert "ရန်ကုန်" in restored

    # Case B: Dropped or mutated anchor triggers clean fallback with zero leaks
    corrupted_missing = "XTERM0X XTERM1X XTERM2X ကို ပို့ပေးပါ။"
    fb_text, fb_hits, fb_ok = store.apply_protected_terms(corrupted_missing, anchor_map)
    assert fb_ok is False
    assert fb_hits == []
    assert "XTERM" not in fb_text

    # Case C: Duplicated anchor triggers fallback with zero leaks
    corrupted_dup = "XTERM0X XTERM0X XTERM1X XTERM2X XTERM3X"
    dup_text, dup_hits, dup_ok = store.apply_protected_terms(corrupted_dup, anchor_map)
    assert dup_ok is False
    assert dup_hits == []
    assert "XTERM" not in dup_text

    # Direct strip_residual_anchors verification
    assert strip_residual_anchors("hello XTERM0X world XTERM2 xterm!") == "hello world!"


def test_glossary_en_to_my_boundary_mapping() -> None:
    store = GlossaryStore()
    out, hits = store.apply_boundary_replacements(
        "Shipping from yangon to Mandalay with Customs Clearance, not YangonXYZ.",
        GlossaryDirection.EN_TO_MY,
    )
    assert "ရန်ကုန်" in out
    assert "မန္တလေး" in out
    assert "အကောက်ခွန်ရှင်းလင်းခ" in out
    assert "YangonXYZ" in out
    assert len(hits) == 3


# ---------------------------------------------------------------------------
# 6. EchoGuard cross-channel deduplication
# ---------------------------------------------------------------------------


def test_echo_guard_lifecycle_and_barge_in_truncation() -> None:
    guard = EchoGuard(tail_s=2.0, ratio_threshold=78.0, partial_threshold=85.0, min_partial_chars=6)
    t0 = 1000.0
    tts_in = expand_burmese_numbers_and_tags("မော်ဒယ် A200 စျေးနှုန်း သုံးထောင်ငါးရာ ဒေါ်လာ ဖြစ်ပါတယ်။")
    guard.record_outbound(tts_in, duration_s=3.0, started_at=t0)

    # Exact / slightly noisy ASR match inside active window [1000.0, 1005.0]
    noisy_echo = "မော်ဒယ် အေ နှစ် သုည သုည စျေးနှုန်း သုံးထောင်ငါးရာ ဒေါ်လာ ဖြစ်ပါတယ်"
    is_echo, score, matched = guard.is_echo(noisy_echo, now=t0 + 1.5)
    assert is_echo is True
    assert score >= 78.0
    assert matched == tts_in

    # Substring partial match (>= 6 chars, partial_ratio >= 85)
    partial_echo = "သုံးထောင်ငါးရာ ဒေါ်လာ ဖြစ်ပါတယ်"
    is_partial, p_score, _ = guard.is_echo(partial_echo, now=t0 + 3.5)
    assert is_partial is True
    assert p_score >= 85.0

    # Genuine unrelated caller speech inside active window must NOT be dropped
    caller_speech = "ဟုတ်ကဲ့ အခု ကျွန်တော် ငွေလွှဲလိုက်ပါပြီ"
    is_caller_echo, c_score, _ = guard.is_echo(caller_speech, now=t0 + 1.5)
    assert is_caller_echo is False
    assert c_score < 78.0

    # Expiry after duration_s + tail_s (t0 + 5.05 > 1005.0)
    expired, _, _ = guard.is_echo(noisy_echo, now=t0 + 5.05)
    assert expired is False

    # Re-record and truncate on barge_in
    t1 = 2000.0
    guard.record_outbound(tts_in, duration_s=6.0, started_at=t1)
    assert guard.is_echo(noisy_echo, now=t1 + 0.5)[0] is True

    guard.truncate_active(grace_s=0.5, now=t1 + 1.0)
    # Within 0.5s grace after barge_in -> still guarded
    assert guard.is_echo(noisy_echo, now=t1 + 1.4)[0] is True
    # After 0.5s grace -> expired so new caller speech is never dropped
    assert guard.is_echo(noisy_echo, now=t1 + 1.6)[0] is False
    assert normalize_for_echo_compare("  မင်္ဂလာ ပါ ။ ") == "မင်္ဂလာပါ"
