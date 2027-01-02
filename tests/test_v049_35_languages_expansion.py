"""Comprehensive verification for the 35 low-cost expanded language packs (total 63 isolated packs)."""

from __future__ import annotations

import pytest

from call_translator.core.model_paths import get_model_spec
from call_translator.core.types import QualityTier, UsageScenario
from call_translator.engines.crisp_asr import (
    OMNIASR_FLORES_LANG_IDS,
    _EXPECTED_SCRIPT_RE,
    _LATIN_SCRIPT_LANGS,
    _filter_wrong_script_hallucination,
    resolve_crisp_lang_arg,
)
from call_translator.engines.multilingual_tts import PIPER_LANGUAGE_MODELS, _resolve_piper_spec_for_lang
from call_translator.engines.translator import HyMT2Translator
from call_translator.languages import get_language_pack, list_language_packs
from call_translator.languages.planner import plan_scenario

NEW_35_CODES: tuple[str, ...] = (
    "sw", "af",
    "sv", "da", "no", "fi", "is", "el", "hu", "ro",
    "ca", "eu", "cy", "lb", "sk", "bg", "sr", "sl", "sq", "lt", "lv", "et",
    "kk", "ka", "hy", "ku", "tt",
    "gu", "te", "mr", "kn", "ml", "ne", "as", "or",
)

SOV_NEW_CODES: frozenset[str] = frozenset(
    {"eu", "kk", "ka", "hy", "ku", "tt", "gu", "te", "mr", "kn", "ml", "ne", "as", "or"}
)


def test_total_63_packs_and_sinhala_honestly_excluded() -> None:
    packs = {p.code: p for p in list_language_packs()}
    assert len(packs) == 63
    for code in NEW_35_CODES:
        assert code in packs, f"Missing expanded language pack: {code}"
    # Sinhala (si) failed the real-GPU >=80% quality bar (weekday/date hallucinations) -> strictly excluded
    assert "si" not in packs
    # st / tn / xh are not in Hy-MT3 102 languages -> strictly excluded
    for excluded in ("st", "tn", "xh"):
        assert excluded not in packs


@pytest.mark.parametrize("code", NEW_35_CODES)
def test_each_expanded_pack_is_isolated_and_fully_wired(code: str) -> None:
    pack = get_language_pack(code)
    assert pack.code == code
    assert pack.narrowband_skip_secondary_asr is False
    assert pack.profile.status == "production"
    assert pack.profile.tts_backend == "piper_onnx"
    assert pack.crisp_lang_arg == OMNIASR_FLORES_LANG_IDS[code]
    assert resolve_crisp_lang_arg(code) == pack.crisp_lang_arg

    # Piper TTS ModelSpec + fallback table consistency
    assert code in PIPER_LANGUAGE_MODELS
    tts_key = pack.profile.tts_model_keys[0]
    spec = get_model_spec(tts_key)
    assert spec.repo_id == "rhasspy/piper-voices"
    assert len(spec.required_files) == 2
    rk, rrepo, rfiles = _resolve_piper_spec_for_lang(code)
    assert rk == tts_key and rrepo == "rhasspy/piper-voices" and tuple(rfiles) == tuple(spec.required_files)

    # Script hallucination guard coverage
    assert (code in _EXPECTED_SCRIPT_RE) or (code in _LATIN_SCRIPT_LANGS)

    # SOV clause guard strictly matches linguistic word order
    if code in SOV_NEW_CODES:
        assert pack.profile.word_order == "SOV"
        assert pack.vad_profile.sov_clause_guard is True
    else:
        assert pack.vad_profile.sov_clause_guard is False

    # All 3 usage scenarios x 2 quality tiers plan cleanly with zero VRAM blowup
    for scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY, UsageScenario.SPEAK_ONLY):
        plan_hi = plan_scenario(code, scen, available_vram_mib=6000, requested_tier=QualityTier.ULTRA.value)
        assert plan_hi.selected_tier == QualityTier.ULTRA.value
        assert plan_hi.estimated_vram_mib <= 5000
        if scen == UsageScenario.LISTEN_ONLY:
            # listen_only MUST NOT require downloading the 64MB Piper TTS model
            assert tts_key not in plan_hi.required_model_keys
        else:
            assert tts_key in plan_hi.required_model_keys

        plan_lo = plan_scenario(code, scen, available_vram_mib=3000, requested_tier=QualityTier.LITE.value)
        assert plan_lo.selected_tier == QualityTier.LITE.value
        assert plan_lo.estimated_vram_mib <= 3000


def test_target_only_prompt_hint_never_leaks_into_zh_back_translation() -> None:
    """sr / kk / ku script enforcement hints MUST apply only when tgt != 'zh'."""
    for code in ("sr", "kk", "ku"):
        pack = get_language_pack(code)
        assert pack.mt_rules.target_only_prompt_hint
        _, hint_to_tgt = HyMT2Translator._extract_prompt_hints(pack.mt_rules, None, tgt_lang=code)
        _, hint_to_zh = HyMT2Translator._extract_prompt_hints(pack.mt_rules, None, tgt_lang="zh")
        assert hint_to_tgt and pack.mt_rules.target_only_prompt_hint in hint_to_tgt
        assert hint_to_zh is None or pack.mt_rules.target_only_prompt_hint not in hint_to_zh


def test_high_bpe_max_tokens_and_script_filters_for_new_scripts() -> None:
    sample = "你好，能听清楚我说话吗？我们明天下午三点开会确认发货时间。"
    for code in ("ka", "hy", "as", "or", "gu", "te", "mr", "kn", "ml", "ne"):
        toks = HyMT2Translator._estimate_max_tokens(sample, tgt_lang=code, src_lang="zh")
        assert toks >= 300, f"{code} max_tokens too small ({toks})"

    # Non-Latin hallucination filters reject pure-Latin noise while preserving valid native text
    assert _filter_wrong_script_hallucination("random latin noise", "ka") == ""
    assert _filter_wrong_script_hallucination("გამარჯობა OK", "ka") == "გამარჯობა OK"
    assert _filter_wrong_script_hallucination("random latin noise", "hy") == ""
    assert _filter_wrong_script_hallucination("Բարև ձեզ", "hy") == "Բարև ձեզ"
    assert _filter_wrong_script_hallucination("random latin noise", "or") == ""
    assert _filter_wrong_script_hallucination("ନମସ୍କାର", "or") == "ନମସ୍କାର"
    assert _filter_wrong_script_hallucination("random latin noise", "tt") == ""
    assert _filter_wrong_script_hallucination("Сәлам", "tt") == "Сәлам"


def test_per_language_specialized_sentence_splitters() -> None:
    assert get_language_pack("el").rule_pack.split_clauses("Πώς είσαι; Καλά είμαι.") == ["Πώς είσαι;", "Καλά είμαι."]
    assert get_language_pack("hy").rule_pack.split_clauses("Բարև։ Ինչպե՞ս եք։") == ["Բարև։", "Ինչպե՞ս եք։"]
    assert get_language_pack("ne").rule_pack.split_clauses("नमस्ते। तपाईं कस्तो हुनुहुन्छ?") == ["नमस्ते।", "तपाईं कस्तो हुनुहुन्छ?"]
    assert get_language_pack("as").rule_pack.split_clauses("নমস্কাৰ। আপুনি কেনে আছে?") == ["নমস্কাৰ।", "আপুনি কেনে আছে?"]
    assert get_language_pack("or").rule_pack.split_clauses("ନମସ୍କାର। ଆପଣ କେମିତି ଅଛନ୍ତି?") == ["ନମସ୍କାର।", "ଆପଣ କେମିତି ଅଛନ୍ତି?"]
    assert get_language_pack("sw").rule_pack.split_clauses("Habari yako? Nzuri sana.") == ["Habari yako?", "Nzuri sana."]


def test_audit_p0_p1_p2_regressions(tmp_path) -> None:
    """Verify every bug caught by independent Gemini Pro audit stays fixed."""
    from call_translator.core.model_paths import delete_model_artifacts
    from call_translator.engines.translator import _resolve_hy_mt2_lang_names
    from call_translator.pipeline.smart_segment import has_terminal_punctuation, split_into_sentences_and_tail

    # P0-1: Digraphic Serbian (Latin + Cyrillic) & Gujarati (Gujarati + sister Devanagari) survive filter
    assert _filter_wrong_script_hallucination("decembra gotovo svi počnemo da svodimo račune", "sr") != ""
    assert _filter_wrong_script_hallucination("Здраво, да ли ме чујете", "sr") != ""
    assert _filter_wrong_script_hallucination("رشكي ترويا", "sr") == ""  # Arabic still blocked!
    assert _filter_wrong_script_hallucination("पछी हस्ता हस्ता तो फरी", "gu") != ""
    assert _filter_wrong_script_hallucination("નમસ્તે", "gu") != ""
    assert _filter_wrong_script_hallucination("random latin noise", "gu") == ""

    # P0-2: Non-zh <-> Non-zh pairs NEVER bleed src_pack.mt_rules into tgt_lang name or target_only_prompt_hint
    en_rules = get_language_pack("en").mt_rules
    kk_rules = get_language_pack("kk").mt_rules
    sr_rules = get_language_pack("sr").mt_rules
    assert _resolve_hy_mt2_lang_names("kk", mt_rules=en_rules) == ("西里尔哈萨克语", "Cyrillic Kazakh")
    assert _resolve_hy_mt2_lang_names("en", mt_rules=kk_rules) == ("英语", "English")
    _, hint_kk_to_en = HyMT2Translator._extract_prompt_hints(kk_rules, None, tgt_lang="en")
    assert hint_kk_to_en is None or "西里尔字母" not in hint_kk_to_en
    _, hint_sr_to_en = HyMT2Translator._extract_prompt_hints(sr_rules, None, tgt_lang="en")
    assert hint_sr_to_en is None or "西里尔字母" not in hint_sr_to_en
    _, hint_en_to_kk = HyMT2Translator._extract_prompt_hints(en_rules, None, tgt_lang="kk")
    assert hint_en_to_kk and "西里尔字母" in hint_en_to_kk

    # P1-5: smart_segment handles Armenian '։', Indic '।', and Greek ';' strictly gated to lang=='el'
    assert has_terminal_punctuation("Բարև, լսո՞ւմ եք ինձ հստակ։") is True
    assert has_terminal_punctuation("धन्यवाद।") is True
    assert has_terminal_punctuation("Με ακούτε καλά;", lang="el") is True
    assert has_terminal_punctuation("Hello; wait", lang="en") is False  # English semicolon stays non-terminal!
    sents_hy, tail_hy = split_into_sentences_and_tail("Բարև ձեզ։ Ինչպե՞ս եք։", min_sentence_chars=4)
    assert len(sents_hy) == 2 and tail_hy == ""
    sents_el, tail_el = split_into_sentences_and_tail("Πώς είσαι; Καλά είμαι.", min_sentence_chars=4, lang="el")
    assert len(sents_el) == 2 and tail_el == ""

    # P1-6: high_bpe_targets covers el / kk / tt / bg / sr
    sample = "你好，能听清楚我说话吗？我们明天下午三点开会确认发货时间。"
    for code in ("el", "kk", "tt", "bg", "sr"):
        assert HyMT2Translator._estimate_max_tokens(sample, tgt_lang=code, src_lang="zh") >= 300

    # P2-10: delete_model_artifacts preserves shared rhasspy/piper-voices HF cache when sibling voices exist
    models_root = tmp_path / "models"
    hf_shared = tmp_path / "cache" / "huggingface" / "hub" / "models--rhasspy--piper-voices"
    (models_root / "piper_sw_cd_onnx").mkdir(parents=True)
    (models_root / "piper_sw_cd_onnx" / "sw_CD-lanfrica-medium.onnx").write_bytes(b"sw")
    (models_root / "piper_sw_cd_onnx" / "sw_CD-lanfrica-medium.onnx.json").write_bytes(b"{}")
    (models_root / "piper_af_za_onnx").mkdir(parents=True)
    (models_root / "piper_af_za_onnx" / "af_ZA-google-medium.onnx").write_bytes(b"af")
    (models_root / "piper_af_za_onnx" / "af_ZA-google-medium.onnx.json").write_bytes(b"{}")
    hf_shared.mkdir(parents=True)
    (hf_shared / "shared.bin").write_bytes(b"cache")

    delete_model_artifacts("piper_sw_cd_onnx", app_root=tmp_path)
    assert not (models_root / "piper_sw_cd_onnx").exists()
    assert (models_root / "piper_af_za_onnx").is_dir()
    assert hf_shared.is_dir(), "Shared rhasspy/piper-voices cache MUST be preserved while sibling voice exists!"

    delete_model_artifacts("piper_af_za_onnx", app_root=tmp_path)
    assert not hf_shared.exists(), "Shared cache should be reclaimed once last sibling voice is deleted"


def test_round2_audit_regressions(tmp_path, monkeypatch) -> None:
    """Regression suite for all Round-2 independent Gemini Pro audit findings (P0-1 .. P3-1)."""
    import io
    from types import SimpleNamespace

    from call_translator.core.config import AppConfig
    from call_translator.core.model_paths import (
        ALL_MODEL_SPECS,
        ModelSpec,
        delete_model_artifacts,
        download_model,
    )
    from call_translator.engines.crisp_asr import _filter_wrong_script_hallucination
    from call_translator.engines.multilingual_tts import PIPER_LANGUAGE_MODELS
    from call_translator.engines.translator import HyMT2Translator
    from call_translator.languages.planner import plan_scenario
    from call_translator.languages.registry import get_language_pack
    from call_translator.pipeline import session as session_mod
    from call_translator.pipeline.session import TranslationSession
    from call_translator.pipeline.smart_segment import (
        has_terminal_punctuation,
        split_into_sentences_and_tail,
        strip_locked_prefix_duplication,
    )
    from call_translator.text.glossary import GlossaryEntry, GlossaryStore

    # --- P1-1: plan_scenario adapts user_asr, required_model_keys, and deduplicated VRAM for local_lang ---
    plan_sw_zh = plan_scenario("zh", "bidirectional", available_vram_mib=7500, local_lang="sw")
    assert plan_sw_zh.selected_recipe.user_asr is not None
    assert plan_sw_zh.selected_recipe.user_asr.backend == "crisp_omniasr"
    assert plan_sw_zh.selected_recipe.user_asr.model_key == "omniasr_ctc_1b_v2_gguf"
    assert "crispasr_runtime" in plan_sw_zh.required_model_keys
    assert "omniasr_ctc_1b_v2_gguf" in plan_sw_zh.required_model_keys
    assert plan_sw_zh.selected_recipe.estimated_vram_mib >= 3295 + 885

    plan_sw_sr = plan_scenario("sr", "bidirectional", available_vram_mib=7500, local_lang="sw")
    assert plan_sw_sr.selected_recipe.user_asr is not None
    assert plan_sw_sr.selected_recipe.user_asr.backend == "crisp_omniasr"
    assert "qwen3_asr_0_6b_gguf" not in plan_sw_sr.required_model_keys
    # Shared OmniASR-1B counted ONCE across peer + user (885 + 3295 = 4180, NOT 5065!)
    assert plan_sw_sr.selected_recipe.estimated_vram_mib == 3295 + 885

    plan_my_zh = plan_scenario("zh", "bidirectional", available_vram_mib=7500, local_lang="my")
    assert plan_my_zh.selected_recipe.user_asr is not None
    assert plan_my_zh.selected_recipe.user_asr.backend == "myanmar_asr_onnx"
    assert "myanmar_asr_onnx" in plan_my_zh.required_model_keys

    # --- P0-1 & P1-1: CallTranslationSession preflight & load_models with crisp_omniasr local_lang ---
    created_crisp: list[dict] = []

    class _DummyCrisp:
        def __init__(self, *, model_key: str, device: str, default_lang: str, crisp_lang_arg: str | None = None):
            self.model_key = model_key
            self.device = device
            self.default_lang = default_lang
            self.crisp_lang_arg = crisp_lang_arg
            created_crisp.append(
                {
                    "model_key": model_key,
                    "device": device,
                    "default_lang": default_lang,
                    "crisp_lang_arg": crisp_lang_arg,
                }
            )

        def close(self) -> None:
            pass

    class _DummyEngine:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(session_mod, "CrispOmniASREngine", _DummyCrisp)
    monkeypatch.setattr(session_mod, "Qwen3ASREngine", _DummyEngine)
    monkeypatch.setattr(session_mod, "HyMT2Translator", _DummyEngine)
    monkeypatch.setattr(session_mod, "MultilingualTTSEngine", _DummyEngine)
    monkeypatch.setattr(session_mod, "can_use_crisp_asr", lambda model_key="": True)
    monkeypatch.setattr(session_mod, "can_use_qwen3_asr", lambda: True)
    monkeypatch.setattr(session_mod, "can_use_hy_mt2", lambda model_key="": True)
    monkeypatch.setattr(session_mod, "has_gpu_accelerator", lambda: True)
    monkeypatch.setattr(session_mod, "resolve_model_status", lambda *a, **kw: SimpleNamespace(is_ready=True))
    monkeypatch.setattr(TranslationSession, "_ensure_vads", lambda self: None)

    # sw -> zh: loads CrispOmniASREngine for user_asr with default_lang="sw", crisp_lang_arg="swh_Latn"
    cfg_sw_zh = AppConfig(local_lang="sw", remote_lang="zh")
    sess_sw_zh = TranslationSession(config=cfg_sw_zh)
    sess_sw_zh.load_models(scenario="bidirectional", available_vram_mib=7500)
    assert isinstance(sess_sw_zh._chinese_asr, _DummyCrisp)
    assert created_crisp[-1]["default_lang"] == "sw"
    assert created_crisp[-1]["crisp_lang_arg"] == get_language_pack("sw").crisp_lang_arg
    sess_sw_zh.unload_models()

    # sw -> sr: shares a SINGLE CrispOmniASREngine instance across peer and user!
    created_crisp.clear()
    cfg_sw_sr = AppConfig(local_lang="sw", remote_lang="sr")
    sess_sw_sr = TranslationSession(config=cfg_sw_sr)
    sess_sw_sr.load_models(scenario="bidirectional", available_vram_mib=7500)
    assert len(created_crisp) == 1
    assert sess_sw_sr._chinese_asr is sess_sw_sr._myanmar_asr
    sess_sw_sr.unload_models()

    # preflight detects missing crispasr_runtime / omniasr_ctc_1b_v2_gguf when local_lang="sw"
    monkeypatch.setattr(session_mod, "can_use_crisp_asr", lambda model_key="": False)
    monkeypatch.setattr(
        session_mod,
        "resolve_model_status",
        lambda k, *a, **kw: SimpleNamespace(is_ready=k not in ("crispasr_runtime", "omniasr_ctc_1b_v2_gguf")),
    )
    pf_sw_zh = sess_sw_zh.check_plan_models_ready(plan_sw_zh)
    assert not pf_sw_zh.ok
    assert "crispasr_runtime" in pf_sw_zh.missing_keys
    assert "omniasr_ctc_1b_v2_gguf" in pf_sw_zh.missing_keys

    # --- P1-2: delete_model_artifacts sibling detection via shared repo dir + empty dir reclaim ---
    app2 = tmp_path / "p12_app"
    mroot = app2 / "models"
    hf_hub = app2 / "cache" / "huggingface" / "hub" / "models--rhasspy--piper-voices"
    (mroot / "piper_da_dk_onnx").mkdir(parents=True)
    (mroot / "piper_da_dk_onnx" / "da_DK-talesyntese-medium.onnx").write_bytes(b"da")
    (mroot / "piper_da_dk_onnx" / "da_DK-talesyntese-medium.onnx.json").write_bytes(b"{}")
    # Sibling stored inside shared repo dir models/rhasspy_piper-voices
    shared_dir = mroot / "rhasspy_piper-voices"
    shared_dir.mkdir(parents=True)
    (shared_dir / "sw_CD-lanfrica-medium.onnx").write_bytes(b"sw")
    (shared_dir / "sw_CD-lanfrica-medium.onnx.json").write_bytes(b"{}")
    hf_hub.mkdir(parents=True)
    (hf_hub / "blob.bin").write_bytes(b"cache")

    delete_model_artifacts("piper_da_dk_onnx", app_root=app2)
    assert not (mroot / "piper_da_dk_onnx").exists()
    assert shared_dir.is_dir(), "Shared repo dir MUST stay while sibling voice inside it is ready!"
    assert hf_hub.is_dir(), "Shared HF cache MUST stay while sibling voice in shared dir is ready!"

    # Empty placeholder dir MUST NOT block reclaiming shared cache once real sibling is removed
    (shared_dir / "sw_CD-lanfrica-medium.onnx").unlink()
    (shared_dir / "sw_CD-lanfrica-medium.onnx.json").unlink()
    (mroot / "piper_sw_cd_onnx").mkdir(parents=True)  # empty placeholder!
    delete_model_artifacts("piper_da_dk_onnx", app_root=app2)
    assert not hf_hub.exists(), "Empty placeholder dir must NOT block shared HF cache reclamation"

    # --- P1-3: _extract_prompt_hints never bleeds on unregistered target codes or non-zh English prompts ---
    kk_rules = get_language_pack("kk").mt_rules
    en_rules = get_language_pack("en").mt_rules
    for unregistered_tgt in ("nb", "si", "hr", "fil", "pa", "mn"):
        _, leaked = HyMT2Translator._extract_prompt_hints(
            kk_rules, None, src_lang="kk", tgt_lang=unregistered_tgt
        )
        assert leaked is None or "西里尔字母" not in leaked, f"Leaked into {unregistered_tgt}: {leaked}"
    _, kk_to_en = HyMT2Translator._extract_prompt_hints(kk_rules, None, src_lang="kk", tgt_lang="en")
    assert kk_to_en is None, f"Chinese src user_prompt_hint should not bleed into kk->en: {kk_to_en!r}"
    _, en_to_kk = HyMT2Translator._extract_prompt_hints(en_rules, None, src_lang="en", tgt_lang="kk")
    assert en_to_kk and "Cyrillic script" in en_to_kk and "西里尔字母" not in en_to_kk
    _, zh_to_kk = HyMT2Translator._extract_prompt_hints(kk_rules, None, src_lang="zh", tgt_lang="kk")
    assert zh_to_kk and "西里尔字母" in zh_to_kk

    # --- P2-1: Georgian Mtavruli/Nuskhuri & Greek Extended script recognition ---
    assert _filter_wrong_script_hallucination("ᲒᲐᲛᲐᲠᲯᲝᲑᲐ", "ka") != ""  # Georgian Mtavruli
    assert _filter_wrong_script_hallucination("ⴂⴀⴋⴀⴐⴟⴍⴁⴀ", "ka") != ""  # Georgian Nuskhuri
    assert _filter_wrong_script_hallucination("Ὦ φίλε", "el") != ""  # Greek Extended
    assert _filter_wrong_script_hallucination("ᲒᲐᲛᲐᲠᲯᲝᲑᲐ", "sw") == ""  # Rejected on Latin sw
    assert _filter_wrong_script_hallucination("Ὦ φίλε", "sw") == ""  # Rejected on Latin sw

    # --- P2-2: Guillemets, German low quotes & Greek strip_locked_prefix_duplication ---
    assert has_terminal_punctuation("«Τι κάνεις;»", lang="el") is True
    assert has_terminal_punctuation("Բարև «ձեզ։»") is True
    assert has_terminal_punctuation("„Hallo.“") is True
    sents_de, tail_de = split_into_sentences_and_tail("„Hallo.“ Wie geht es dir?", min_sentence_chars=4)
    assert len(sents_de) == 2 and tail_de == ""
    sents_en, tail_en = split_into_sentences_and_tail("“Hello.” How are you?", min_sentence_chars=4)
    assert len(sents_en) == 2 and tail_en == ""
    cleaned_el, stripped_el = strip_locked_prefix_duplication("Τι κάνεις; Καλά είμαι.", "Τι κάνεις;", lang="el")
    assert stripped_el and cleaned_el == "Καλά είμαι."

    # --- P2-3: Ukrainian Piper manifest synced with model_paths ---
    assert PIPER_LANGUAGE_MODELS["uk"][2] == ALL_MODEL_SPECS["piper_uk_ua_onnx"].required_files

    # --- P2-4: Glossary word boundaries for Greek / Armenian / Georgian / Indic ---
    store = GlossaryStore(
        [
            GlossaryEntry("κα", "REPLACED", "el->zh", True),
            GlossaryEntry("որ", "REPLACED", "hy->zh", True),
            GlossaryEntry("არ", "REPLACED", "ka->zh", True),
            GlossaryEntry("घर", "REPLACED", "ne->zh", True),
        ]
    )
    out_el, _ = store.apply_boundary_replacements("γυναίκα κα", "el->zh")
    assert out_el == "γυναίκα REPLACED"
    out_hy, _ = store.apply_boundary_replacements("որպեսզի որ", "hy->zh")
    assert out_hy == "որպեսզի REPLACED"
    out_ka, _ = store.apply_boundary_replacements("არის არ", "ka->zh")
    assert out_ka == "არის REPLACED"
    out_ne, _ = store.apply_boundary_replacements("घरमा घर", "ne->zh")
    assert out_ne == "घरमा REPLACED"

    # --- P2-5: Direct archive download hard 1 GiB cap ---
    class _FakeResp:
        headers = {"Content-Length": str(2 * 1024 * 1024 * 1024)}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b""

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: _FakeResp())
    try:
        download_model("crispasr_runtime", app_root=tmp_path / "cap_app")
        raise AssertionError("Expected ValueError for >1 GiB archive Content-Length")
    except ValueError as exc:
        assert "安全上限" in str(exc)

    # --- P3-1: Config rejects '.' / '..' segments in hf_model_repo and update_repo ---
    bad_cfg = AppConfig.from_dict({"hf_model_repo": "./evil", "update_repo": "owner/."})
    assert bad_cfg.hf_model_repo == "dagiaelgag/CallTranslator-Models"
    assert bad_cfg.update_repo == "jmdx-code/CallTranslator"


def test_round3_audit_regressions(monkeypatch) -> None:
    """Regression suite for all Round-3 independent Gemini Pro audit findings (P1-1 .. P3-4)."""
    from types import SimpleNamespace
    import numpy as np

    from call_translator.core.config import AppConfig
    from call_translator.core.updater import UpdateVerificationError, resolve_manifest_url
    from call_translator.engines.crisp_asr import resolve_crisp_lang_arg
    from call_translator.engines.translator import HyMT2Translator
    from call_translator.languages.planner import plan_scenario
    from call_translator.languages.registry import get_language_pack
    from call_translator.pipeline import session as session_mod
    from call_translator.pipeline.session import TranslationSession
    from call_translator.pipeline.smart_segment import (
        has_terminal_punctuation,
        split_into_sentences_and_tail,
    )

    created_crisp: list[dict] = []
    closed_crisp: list[int] = []

    class _DummyCrisp:
        def __init__(self, *, model_key: str, device: str, default_lang: str, crisp_lang_arg: str | None = None):
            self.model_key = model_key
            self.device = device
            self.default_lang = default_lang
            self.crisp_lang_arg = crisp_lang_arg
            self.last_hallucination_filtered = False
            created_crisp.append({"model_key": model_key, "default_lang": default_lang})

        def close(self) -> None:
            closed_crisp.append(id(self))

    class _DummyEngine:
        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass

    monkeypatch.setattr(session_mod, "CrispOmniASREngine", _DummyCrisp)
    monkeypatch.setattr(session_mod, "MyanmarASROnnxEngine", _DummyEngine)
    monkeypatch.setattr(session_mod, "MyanmarTTSEngine", _DummyEngine)
    monkeypatch.setattr(session_mod, "Qwen3ASREngine", _DummyEngine)
    monkeypatch.setattr(session_mod, "HyMT2Translator", _DummyEngine)
    monkeypatch.setattr(session_mod, "MultilingualTTSEngine", _DummyEngine)
    monkeypatch.setattr(session_mod, "resolve_myanmar_asr_onnx_dir", lambda *a, **kw: ".")
    monkeypatch.setattr(session_mod, "can_use_crisp_asr", lambda model_key="": True)
    monkeypatch.setattr(session_mod, "can_use_qwen3_asr", lambda: True)
    monkeypatch.setattr(session_mod, "can_use_hy_mt2", lambda model_key="": True)
    monkeypatch.setattr(session_mod, "can_use_f5_onnx", lambda: False)
    monkeypatch.setattr(session_mod, "can_use_mms_onnx", lambda *a, **kw: True)
    monkeypatch.setattr(session_mod, "has_gpu_accelerator", lambda: True)
    monkeypatch.setattr(session_mod, "resolve_model_status", lambda *a, **kw: SimpleNamespace(is_ready=True))
    monkeypatch.setattr(TranslationSession, "_ensure_vads", lambda self: None)

    # --- P1-1: sw <-> my (ultra Dual-ASR) spawns ONLY 1 CrispOmniASR shared across _peer_asr_secondary & _chinese_asr ---
    sess_sw_my = TranslationSession(config=AppConfig(local_lang="sw", remote_lang="my"))
    sess_sw_my.load_models(scenario="bidirectional", available_vram_mib=7500)
    assert len(created_crisp) == 1, f"Expected single shared CrispOmniASR, got {created_crisp}"
    assert sess_sw_my._chinese_asr is sess_sw_my._peer_asr_secondary
    shared_eng = sess_sw_my._chinese_asr

    # Switching bidirectional -> listen_only (_unload_dir_a_only) MUST NOT close shared secondary CrispOmniASR!
    sess_sw_my._unload_dir_a_only()
    assert sess_sw_my._chinese_asr is None
    assert sess_sw_my._peer_asr_secondary is shared_eng
    assert id(shared_eng) not in closed_crisp

    # Re-attach and test bidirectional -> speak_only (_unload_dir_b_only) preserves shared _chinese_asr!
    sess_sw_my._chinese_asr = shared_eng
    sess_sw_my._unload_dir_b_only()
    assert sess_sw_my._peer_asr_secondary is None
    assert sess_sw_my._chinese_asr is shared_eng
    assert id(shared_eng) not in closed_crisp
    sess_sw_my.unload_models()
    assert id(shared_eng) in closed_crisp

    # --- P1-2: sw <-> sr switching speak_only -> bidirectional reuses existing _chinese_asr CrispOmniASR ---
    created_crisp.clear()
    closed_crisp.clear()
    sess_sw_sr = TranslationSession(config=AppConfig(local_lang="sw", remote_lang="sr"))
    sess_sw_sr.load_models(scenario="speak_only", available_vram_mib=7500)
    assert len(created_crisp) == 1
    sess_sw_sr.load_models(scenario="bidirectional", available_vram_mib=7500)
    assert len(created_crisp) == 1, f"Expected reuse on speak_only->bidirectional, got {created_crisp}"
    assert sess_sw_sr._chinese_asr is sess_sw_sr._myanmar_asr
    assert closed_crisp == []
    sess_sw_sr.unload_models()

    # --- P1-3 & P3-3: Hungarian/Romanian „...” quotes, SV/DA »...« reverse guillemets & trailing period after quote ---
    sents_hu, tail_hu = split_into_sentences_and_tail(
        "Azt mondta: „Szia!” Hogy vagy? Később találkozunk.", min_sentence_chars=4
    )
    assert len(sents_hu) == 3 and tail_hu == "", f"Got {sents_hu!r}, {tail_hu!r}"

    sents_sv, tail_sv = split_into_sentences_and_tail(
        "Han sade »hej!« Hur mår du? Vi ses sedan.", min_sentence_chars=4
    )
    assert len(sents_sv) == 3 and tail_sv == "", f"Got {sents_sv!r}, {tail_sv!r}"
    assert has_terminal_punctuation("Han sade »hej!«") is True

    sents_fr, tail_fr = split_into_sentences_and_tail(
        "Il a dit «bonjour!». Comment vas-tu?", min_sentence_chars=4
    )
    assert sents_fr == ["Il a dit «bonjour!».", "Comment vas-tu?"] and tail_fr == ""

    sents_de2, tail_de2 = split_into_sentences_and_tail(
        "Er sagte „Hallo!“. Wie geht es?", min_sentence_chars=4
    )
    assert sents_de2 == ["Er sagte „Hallo!“.", "Wie geht es?"] and tail_de2 == ""

    # --- P2-1: _run_dual_asr_peer reads per-call res.hallucination_filtered without mutable-attribute race ---
    class _StubPrimary:
        def transcribe(self, pcm):
            return SimpleNamespace(text="မင်္ဂလာပါ", merged_text="မင်္ဂလာပါ", raw_syllables="မင်္ဂလာပါ", latency_ms=10.0)

    class _StubRacySecondary:
        crisp_lang_arg = "lang_1019"
        last_hallucination_filtered = False  # Simulate concurrent call overwriting mutable attribute to False!

        def transcribe(self, pcm, *, language=None, crisp_lang_arg=None):
            self.last_hallucination_filtered = False
            return SimpleNamespace(text="", latency_ms=12.0, hallucination_filtered=True)

    sess_race = TranslationSession(
        config=AppConfig(local_lang="sw", remote_lang="my"),
        myanmar_asr=_StubPrimary(),
        peer_asr_secondary=_StubRacySecondary(),
    )
    pcm = np.zeros(16000, dtype=np.float32)
    _raw_a, disp_a, disp_b, _ms = sess_race._run_dual_asr_peer(pcm, "my")
    assert disp_a == "မင်္ဂလာပါ" and disp_b == ""
    assert sess_race._last_peer_asr_degraded is True

    # --- P2-2: Non-zh pairs use English target_only_prompt_hint_en (zero Chinese mixed into English prompt) ---
    en_rules = get_language_pack("en").mt_rules
    sw_rules = get_language_pack("sw").mt_rules
    for src_code, src_r, tgt_code in (("en", en_rules, "sr"), ("sw", sw_rules, "kk"), ("en", en_rules, "ku")):
        sys_h, usr_h = HyMT2Translator._extract_prompt_hints(src_r, None, src_lang=src_code, tgt_lang=tgt_code)
        assert sys_h is None
        assert usr_h and not any("\u4e00" <= ch <= "\u9fff" for ch in usr_h), f"Chinese leaked in {src_code}->{tgt_code}: {usr_h!r}"

    # --- P3-1: updater.resolve_manifest_url rejects '.' / '..' segments even on direct AppConfig(...) ---
    for bad_repo in ("../evil", "owner/..", "./foo", "owner/."):
        try:
            resolve_manifest_url(AppConfig(update_repo=bad_repo))
            raise AssertionError(f"Expected UpdateVerificationError for {bad_repo!r}")
        except UpdateVerificationError:
            pass

    # --- P3-2: All 6 previously-missing FLORES aliases resolve cleanly ---
    for flores, expected_id in (
        ("guj_gujr", "lang_510"),
        ("kaz_cyrl", "lang_651"),
        ("kan_knda", "lang_645"),
        ("mal_mlym", "lang_869"),
        ("mar_deva", "lang_872"),
        ("tel_telu", "lang_1418"),
    ):
        assert resolve_crisp_lang_arg(flores) == expected_id

    # --- P3-4: Clean summary_formula & user_asr.qwen3_lang when local_lang != 'zh' ---
    plan_sw_my = plan_scenario("my", "bidirectional", available_vram_mib=7500, local_lang="sw")
    assert plan_sw_my.selected_recipe.summary_formula.count("OmniASR") == 1
    plan_de_sw = plan_scenario("sw", "bidirectional", available_vram_mib=7500, local_lang="de")
    assert plan_de_sw.selected_recipe.user_asr is not None
    assert plan_de_sw.selected_recipe.user_asr.qwen3_lang == "German"


