"""Comprehensive M5 tests for 7-language isolated rule packs, multilingual ASR/MT/TTS, pair glossaries, and TranslationSession."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from call_translator.core.compliance import audit_environment, install_f5_stubs
from call_translator.core.config import AppConfig, get_app_root
from call_translator.core.types import Direction, ModelTier, SessionMode
from call_translator.engines.chinese_asr import ChineseASRResult, Qwen3ASREngine, clean_qwen3_asr_output
from call_translator.engines.multilingual_tts import (
    KokoroOnnxTtsEngine,
    MmsVitsTtsEngine,
    MultilingualTTSEngine,
    PiperOnnxTtsEngine,
    create_tts_engine,
)
from call_translator.engines.translator import AsymmetricTranslator, HyMT2Translator, TranslationResult
from call_translator.engines.tts import TTSResult
from call_translator.languages import (
    LANGUAGE_PROFILES,
    BurmeseRulePack,
    ChineseRulePack,
    EnglishRulePack,
    IndonesianRulePack,
    JapaneseRulePack,
    KoreanRulePack,
    RussianRulePack,
    ThaiRulePack,
    VietnameseRulePack,
    compute_required_models,
    get_language_profile,
    get_rule_pack,
)
from call_translator.pipeline.session import TranslationSession
from call_translator.text.glossary import GlossaryEntry, GlossaryStore, get_glossary_path_for_pair


# ---------------------------------------------------------------------------
# 1. Language Profiles, Isolated Rule Packs & Minimal Model Plans
# ---------------------------------------------------------------------------


def test_language_profiles_status_and_isolated_rule_packs() -> None:
    assert LANGUAGE_PROFILES["zh"].status == "production"
    assert LANGUAGE_PROFILES["my"].status == "production"
    for code in ("en", "th", "vi", "ja", "ko", "id", "ru"):
        assert LANGUAGE_PROFILES[code].status in ("ready_tier1", "production")

    assert isinstance(get_rule_pack("zh"), ChineseRulePack)
    assert isinstance(get_rule_pack("my"), BurmeseRulePack)
    assert isinstance(get_rule_pack("en"), EnglishRulePack)
    assert isinstance(get_rule_pack("th"), ThaiRulePack)
    assert isinstance(get_rule_pack("vi"), VietnameseRulePack)
    assert isinstance(get_rule_pack("ja"), JapaneseRulePack)
    assert isinstance(get_rule_pack("ko"), KoreanRulePack)
    assert isinstance(get_rule_pack("id"), IndonesianRulePack)
    assert isinstance(get_rule_pack("ru"), RussianRulePack)

    # Strict isolation: Chinese colloquial rules never bleed into non-zh languages
    zh_trap = "这个的话是纯本地的。"
    assert get_rule_pack("zh").preprocess_for_mt(zh_trap) == "这个是完全本地运行的。"
    for code in ("my", "en", "th", "vi", "ja", "ko", "id", "ru"):
        assert get_rule_pack(code).preprocess_for_mt(zh_trap) == zh_trap

    # Burmese number/currency expansion never bleeds into non-my languages
    assert get_rule_pack("en").prepare_for_tts("US$3,500") == "US$3,500"
    assert "သုံးထောင်ငါးရာ" in get_rule_pack("my").prepare_for_tts("US$3,500")

    # Per-language clause splitting & normalization
    assert get_rule_pack("en").split_clauses("Dr. Smith arrived. Where is the invoice? Here!") == [
        "Dr. Smith arrived.",
        "Where is the invoice?",
        "Here!",
    ]
    assert get_rule_pack("ja").split_clauses("こんにちは。お元気ですか？はい！") == [
        "こんにちは。",
        "お元気ですか？",
        "はい！",
    ]
    assert get_rule_pack("ko").split_clauses("안녕하세요. 잘 지내세요?") == [
        "안녕하세요.",
        "잘 지내세요?",
    ]
    # NFC normalization for Vietnamese & Russian guillemet cleanup
    nfd_vi = "Tie\u0302\u0301ng Vie\u0323\u0302t"
    assert get_rule_pack("vi").prepare_for_tts(nfd_vi) == "Tiếng Việt"
    assert get_rule_pack("ru").prepare_for_tts("«Привет» — мир") == '"Привет" - мир'
    assert get_rule_pack("th").postprocess_asr("ดี  ๆ  ครับ") == "ดีๆ ครับ"


def test_compute_required_models_for_all_tier1_pairs() -> None:
    expected_tts = {
        "en": ("piper_en_us_onnx",),
        "vi": ("piper_vi_vn_onnx",),
        "id": ("piper_id_id_onnx",),
        "ru": ("piper_ru_ru_onnx",),
        "ja": ("kokoro_82m_onnx",),
        "zh": ("kokoro_82m_onnx",),
        "th": ("mms_tts_tha_onnx",),
        "ko": ("mms_tts_kor_onnx",),
        "my": ("f5_myanmar_onnx",),
    }
    for rem_code, tts_keys in expected_tts.items():
        if rem_code == "zh":
            continue
        plan_bi = compute_required_models("zh", rem_code, listen_only=False)
        assert "qwen3_asr_0_6b_gguf" in plan_bi.required_model_keys
        assert "hy_mt3_1_8b_gguf" in plan_bi.required_model_keys
        for tk in tts_keys:
            assert tk in plan_bi.required_model_keys

        plan_lo = compute_required_models("zh", rem_code, listen_only=True)
        for tk in tts_keys:
            assert tk not in plan_lo.required_model_keys

    # Non-zh pair (e.g. en <-> ja) never pulls myanmar_asr or f5_myanmar_tts
    plan_en_ja = compute_required_models("en", "ja", listen_only=False)
    assert plan_en_ja.required_model_keys == (
        "qwen3_asr_0_6b_gguf",
        "hy_mt3_1_8b_gguf",
        "kokoro_82m_onnx",
    )


# ---------------------------------------------------------------------------
# 2. Pair-Isolated Glossary
# ---------------------------------------------------------------------------


def test_pair_isolated_glossary_paths_and_arbitrary_directions(tmp_path: Path) -> None:
    # zh<->my keeps backward-compatible <data_dir>/glossary.json regardless of direction order
    assert get_glossary_path_for_pair("zh", "my", data_dir=tmp_path) == tmp_path / "glossary.json"
    assert get_glossary_path_for_pair("my", "zh", data_dir=tmp_path) == tmp_path / "glossary.json"

    # All other pairs use sorted <data_dir>/glossaries/glossary_{sorted_pair}.json
    p_en_zh = get_glossary_path_for_pair("zh", "en", data_dir=tmp_path)
    p_zh_en = get_glossary_path_for_pair("en", "zh", data_dir=tmp_path)
    assert p_en_zh == p_zh_en == tmp_path / "glossaries" / "glossary_en_zh.json"
    assert get_glossary_path_for_pair("ja", "ko", data_dir=tmp_path) == tmp_path / "glossaries" / "glossary_ja_ko.json"

    # zh<->my loads default rules; other pairs start cleanly isolated (zero Burmese leak)
    zh_my_store = GlossaryStore.for_pair("zh", "my", data_dir=tmp_path)
    assert len(zh_my_store.list_entries("zh->my")) >= 5

    en_ja_store = GlossaryStore.for_pair("en", "ja", data_dir=tmp_path)
    assert en_ja_store.list_entries() == []

    # Arbitrary direction protection & boundary replacement (en->ja, ru->en)
    en_ja_store.add_entry(GlossaryEntry("customs clearance", "通関手続き", "en->ja", True, "Logistics"))
    en_ja_store.add_entry(GlossaryEntry("Москва", "Moscow", "ru->en", True, "Capital"))
    en_ja_store.save_json(get_glossary_path_for_pair("en", "ja", data_dir=tmp_path))

    reloaded = GlossaryStore.for_pair("ja", "en", data_dir=tmp_path)
    masked, anchor_map = reloaded.protect_terms("Please check customs clearance today.", "en->ja")
    assert len(anchor_map) == 1
    assert "XTERM0X" in masked
    restored, hits, ok = reloaded.apply_protected_terms("XTERM0X を確認してください。", anchor_map)
    assert ok is True
    assert "通関手続き" in restored
    assert hits == ["customs clearance->通関手続き"]

    # Boundary safety for Cyrillic / Latin terms
    replaced, ru_hits = reloaded.apply_boundary_replacements("Flight to Москва confirmed.", "ru->en")
    assert "Moscow" in replaced
    assert ru_hits == ["Москва->Moscow"]


# ---------------------------------------------------------------------------
# 3. Qwen3ASREngine Multilingual Cleaning & Payload Contract
# ---------------------------------------------------------------------------


def test_clean_qwen3_asr_output_variants() -> None:
    assert clean_qwen3_asr_output("<asr_text>你好世界") == "你好世界"
    assert clean_qwen3_asr_output("<think>detecting...</think>language English\n<asr_text>Hello world.") == "Hello world."
    assert clean_qwen3_asr_output("language Japanese\nこんにちは世界<|im_end|>") == "こんにちは世界"
    assert clean_qwen3_asr_output("language Thai: สวัสดีครับ</asr_text>") == "สวัสดีครับ"
    assert clean_qwen3_asr_output("language None") == ""
    assert clean_qwen3_asr_output("<think>still thinking") == ""
    assert clean_qwen3_asr_output("language learning is fun") == "language learning is fun"
    assert clean_qwen3_asr_output("language model works well") == "language model works well"
    assert clean_qwen3_asr_output("language English") == ""


def test_qwen3_asr_engine_zh_payload_and_multilang_transcribe() -> None:
    captured_messages: list[list[dict]] = []

    class _StubServer:
        def __init__(self, response: str):
            self.response = response

        def chat_completion(self, messages, **_kwargs):
            captured_messages.append(messages)
            return self.response

        def close(self):
            pass

    eng = Qwen3ASREngine.__new__(Qwen3ASREngine)
    eng.model_dir = Path(".")
    eng.device = "cpu"
    eng.initial_prompt = ""
    eng.hotwords = ""
    eng._lock = threading.Lock()
    eng._closed = False
    eng._server = _StubServer("<asr_text>今天天气不错。")

    t = np.linspace(0.0, 0.5, 8000, endpoint=False, dtype=np.float32)
    speech = 0.2 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)

    # zh: exact audio-only payload (0 regression)
    res_zh = eng.transcribe(speech, language="zh")
    assert res_zh.text == "今天天气不错。"
    assert res_zh.language == "zh"
    assert len(captured_messages[-1]) == 1
    assert captured_messages[-1][0]["role"] == "user"
    assert captured_messages[-1][0]["content"][0]["type"] == "input_audio"

    # Non-zh languages strip language/thinking prefixes and preserve language code
    for lang, raw, expected in (
        ("en", "<think>lid</think>language English\n<asr_text>Good morning.", "Good morning."),
        ("th", "language Thai\nสวัสดีครับ", "สวัสดีครับ"),
        ("vi", "language Vietnamese\nXin chào.", "Xin chào."),
        ("ja", "language Japanese\nこんにちは。", "こんにちは。"),
        ("ko", "language Korean\n안녕하세요.", "안녕하세요."),
        ("id", "language Indonesian\nSelamat pagi.", "Selamat pagi."),
        ("ru", "language Russian\nПривет.", "Привет."),
    ):
        eng._server.response = raw
        res = eng.transcribe(speech, language=lang)
        assert isinstance(res, ChineseASRResult)
        assert res.text == expected
        assert res.language == lang


# ---------------------------------------------------------------------------
# 4. HyMT2Translator & AsymmetricTranslator Generic translate + back_translate
# ---------------------------------------------------------------------------


def test_hymt2_generic_translate_and_back_translate() -> None:
    prompts: list[str] = []
    responses: list[str] = []

    tr = HyMT2Translator.__new__(HyMT2Translator)
    tr.device = "cpu"
    tr.model_dir = Path(".")
    tr._lock = threading.Lock()
    tr._closed = False
    tr._server = None

    def _fake_call(prompt: str, max_tokens: int = 256) -> str:
        del max_tokens
        prompts.append(prompt)
        return responses.pop(0)

    tr._call = _fake_call  # type: ignore[method-assign]

    glossary = GlossaryStore([GlossaryEntry("invoice", "請求書", "en->ja", True, "Billing")])

    # 1. Non-zh pair (en -> ja) with terminology hint + English prompt template
    responses.append("「請求書を確認してください。」".replace("「", '"').replace("」", '"'))
    res = tr.translate("Please check the invoice.", src_lang="en", tgt_lang="ja", glossary=glossary)
    assert isinstance(res, TranslationResult)
    assert res.src_lang == "en"
    assert res.tgt_lang == "ja"
    assert "請求書を確認してください。" == res.tgt_text
    assert "invoice->請求書" in res.glossary_hits
    assert "Japanese" in prompts[-1]
    assert "invoice -> 請求書" in prompts[-1]

    # 2. Back-translation into local_lang="en" (never hardcoded Chinese!)
    responses.append("Please check the invoice.")
    back_en = tr.back_translate(res.tgt_text, src_lang="ja", tgt_lang="en", glossary=glossary)
    assert back_en == "Please check the invoice."
    assert "English" in prompts[-1]
    assert "中文" not in prompts[-1]

    # 3. zh->my and my->zh preserve legacy behavior cleanly
    responses.append("“မင်္ဂလာပါ？”")
    res_zh_my = tr.translate("你好？", src_lang="zh", tgt_lang="my")
    assert res_zh_my.tgt_text == "မင်္ဂလာပါ?"

    responses.append("你好")
    back_zh = tr.back_translate("မင်္ဂလာပါ", src_lang="my", tgt_lang="zh")
    assert back_zh == "你好"


def test_asymmetric_translator_generic_translate_and_back_translate() -> None:
    tr = AsymmetricTranslator.__new__(AsymmetricTranslator)
    tr.device = "cpu"
    tr.compute_type = "int8"
    tr._tok_lock = threading.Lock()
    tr._closed = False
    tr.translator = None
    tr.tokenizer = None

    hops: list[tuple[str, str, str]] = []

    def _fake_hop(text: str, src_lang: str, tgt_lang: str, **_kwargs) -> str:
        hops.append((text, src_lang, tgt_lang))
        if tgt_lang == "tha_Thai":
            return text.replace("XTERM0X", "XTERM0X") + " กรุณา"
        return "Hello back"

    tr._hop = _fake_hop  # type: ignore[method-assign]
    glossary = GlossaryStore([GlossaryEntry("Yangon", "ย่างกุ้ง", "en->th", True)])

    res = tr.translate("Ship to Yangon", src_lang="en", tgt_lang="th", glossary=glossary)
    assert res.tgt_text == "Ship to ย่างกุ้ง กรุณา"
    assert res.glossary_hits == ["Yangon->ย่างกุ้ง"]
    assert hops[-1][1:] == ("eng_Latn", "tha_Thai")

    back = tr.back_translate("สวัสดี", src_lang="th", tgt_lang="en")
    assert back == "Hello back"
    assert hops[-1][1:] == ("tha_Thai", "eng_Latn")


# ---------------------------------------------------------------------------
# 5. Multilingual CPU 0-VRAM TTS Factory & Fallback
# ---------------------------------------------------------------------------


def test_multilingual_tts_factory_and_automatic_vits_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import call_translator.engines.multilingual_tts as mtts

    calls: list[tuple[str, str]] = []

    class _StubVits:
        backend = "mms"

        def __init__(self, lang_code: str, **_kw):
            calls.append(("mms", lang_code))
            self.lang_code = lang_code

        def synthesize(self, text: str, steps: int | None = None) -> TTSResult:
            del steps
            pcm = np.linspace(-0.2, 0.2, 2400, dtype=np.float32)
            return TTSResult(
                pcm_24k=pcm,
                sample_rate=24000,
                tts_input_text=text,
                duration_s=0.1,
                latency_ms=2.0,
                backend="mms",
            )

        def close(self) -> None:
            pass

    def _failing_piper(lang_code: str, **_kw):
        calls.append(("piper_fail", lang_code))
        raise FileNotFoundError("Piper model not downloaded")

    monkeypatch.setattr(mtts, "PiperOnnxTtsEngine", _failing_piper)
    monkeypatch.setattr(mtts, "MmsVitsTtsEngine", _StubVits)

    # Automatic fallback from Piper -> MmsVitsTtsEngine for en, vi, id, ru
    for code in ("en", "vi", "id", "ru"):
        eng = MultilingualTTSEngine(code)
        res = eng.synthesize("test utterance")
        assert res.sample_rate == 24000
        assert res.pcm_24k.dtype == np.float32
        assert res.backend == "mms"
        eng.close()

    assert ("piper_fail", "en") in calls
    assert ("mms", "en") in calls

    # Postprocess helper enforces 24 kHz mono float32 + trailing silence trim + soft limiter
    t = np.arange(8000, dtype=np.float32) / 16000.0
    loud_16k = np.concatenate([1.5 * np.sin(2.0 * np.pi * 300.0 * t), np.zeros(16000, dtype=np.float32)])
    processed = mtts._postprocess_to_24k(loud_16k, native_sr=16000)
    assert processed.dtype == np.float32
    assert float(np.max(np.abs(processed))) <= 0.895
    assert len(processed) < int(1.0 * 24000)


def test_hangul_uroman_and_japanese_kanji_to_kokoro_ipa_and_vits_no_phonemize(monkeypatch: pytest.MonkeyPatch) -> None:
    import call_translator.engines.multilingual_tts as mtts

    # 1. Korean Hangul -> uroman matches mms-tts-kor ASCII vocab (no empty strip!)
    rom = mtts.hangul_to_uroman("안녕하세요. 서울역에서 만납시다.")
    assert "annyeonghaseyo" in rom
    assert "seoulyeogeseo" in rom
    assert "mannabsida" in rom

    # 2. Japanese Kanji -> Kana -> Kokoro IPA (no English 'Chinese letter' fallback)
    ipa = mtts.japanese_to_kokoro_ipa("東京駅で請求書を確認してください。")
    assert "toːkʲoː" in ipa
    assert "seːkʲɯːɕo" in ipa
    assert "kakɯɲiɴ" in ipa
    assert "Chinese" not in ipa

    # 3. Legacy MmsVitsTtsEngine (only verified when optional torch+transformers are installed)
    try:
        import torch as _torch_mod
        import transformers
    except ImportError:
        _torch_mod = None
        transformers = None

    if _torch_mod is not None and transformers is not None:
        seen_kwargs: dict = {}

        class _FakeTok:
            phonemize = True

            def get_vocab(self):
                return {" ": 0, "a": 1, "n": 2, "y": 3, "e": 4, "o": 5, "g": 6, "h": 7, "s": 8}

            def __call__(self, text, return_tensors="pt"):
                assert self.phonemize is False
                return {"input_ids": _torch_mod.tensor([[1, 2, 3]])}

        class _FakeVits:
            config = SimpleNamespace(sampling_rate=16000)

            def to(self, _dev):
                return self

            def eval(self):
                return self

            def __call__(self, **_inp):
                t_arr = np.arange(1600, dtype=np.float32) / 16000.0
                wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t_arr)
                return SimpleNamespace(waveform=_torch_mod.from_numpy(wave[None, :]))

        monkeypatch.setattr(
            transformers.AutoTokenizer,
            "from_pretrained",
            lambda path, **kw: (seen_kwargs.update(kw), _FakeTok())[1],
        )
        monkeypatch.setattr(
            transformers.VitsModel,
            "from_pretrained",
            lambda path, **kw: _FakeVits(),
        )

        eng = MmsVitsTtsEngine("ko", model_dir=Path("."))
        assert seen_kwargs.get("phonemize") is False
        assert eng.tokenizer.phonemize is False
        res = eng.synthesize("안녕")
        assert res.sample_rate == 24000
        assert res.duration_s > 0.0
        eng.close()

    # 4. KokoroOnnxTtsEngine NEVER invokes kokoro.create with is_phonemes=False
    kok_eng = KokoroOnnxTtsEngine.__new__(KokoroOnnxTtsEngine)
    kok_eng.lang_code = "ja"
    kok_eng.espeak_lang = "ja"
    kok_eng.voice_name = "jf_alpha"
    kok_eng.speed = 1.0
    kok_eng._lock = threading.Lock()
    kok_eng._closed = False
    kok_eng._piper_phonemizer = None
    calls_kok: list[bool] = []
    sine_24k = (0.2 * np.sin(2.0 * np.pi * 440.0 * (np.arange(4800, dtype=np.float32) / 24000.0))).astype(np.float32)
    kok_eng.kokoro = SimpleNamespace(
        tokenizer=SimpleNamespace(vocab={c: i for i, c in enumerate(" .aieoɯɴɾɕʥʨʦɸçɡɲkʲoːt")}),
        create=lambda phonemes, **kw: (
            calls_kok.append(bool(kw.get("is_phonemes", False))),
            (sine_24k, 24000),
        )[1],
    )
    kok_res = kok_eng.synthesize("東京")
    assert calls_kok == [True]
    assert kok_res.sample_rate == 24000
    assert kok_res.duration_s > 0.0


# ---------------------------------------------------------------------------
# 6. TranslationSession Generalization, switch_languages & Shared Qwen3 Lock
# ---------------------------------------------------------------------------


def test_translation_session_multilang_switch_and_shared_qwen3_lock(tmp_path: Path) -> None:
    events: list = []
    errors: list = []
    asr_calls: list[tuple[str, int]] = []
    concurrent_active = [0]
    max_concurrent = [0]
    probe_lock = threading.Lock()

    class _SharedQwen3Stub:
        def __init__(self):
            self._lock = threading.Lock()
            self.closed = False

        def transcribe(self, pcm_16k, initial_prompt=None, hotwords=None, language="zh"):
            del pcm_16k, initial_prompt, hotwords
            with self._lock:
                with probe_lock:
                    concurrent_active[0] += 1
                    max_concurrent[0] = max(max_concurrent[0], concurrent_active[0])
                time.sleep(0.03)
                asr_calls.append((language, threading.get_ident()))
                with probe_lock:
                    concurrent_active[0] -= 1
            text_map = {"en": "Please confirm invoice.", "ja": "請求書を確認しました。"}
            return ChineseASRResult(text=text_map.get(language, "ok"), language=language, latency_ms=10.0)

        def close(self):
            self.closed = True

    class _MultilangTranslatorStub:
        def translate(self, text, src_lang, tgt_lang, glossary=None, beam_size=2):
            del glossary, beam_size
            return TranslationResult(
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                src_text=text,
                tgt_text=f"[{src_lang}->{tgt_lang}] {text}",
                latency_ms=5.0,
            )

        def back_translate(self, text, src_lang, tgt_lang, beam_size=2, glossary=None):
            del beam_size, glossary
            return f"[back:{tgt_lang}] {text}"

        def close(self):
            pass

    class _StubTts:
        def synthesize(self, text, steps=None):
            del steps
            pcm = np.zeros(2400, dtype=np.float32)
            return TTSResult(
                pcm_24k=pcm,
                sample_rate=24000,
                tts_input_text=text,
                duration_s=0.1,
                latency_ms=2.0,
                backend="stub",
            )

        def close(self):
            pass

    class _DummyVad:
        def __init__(self):
            self.in_speech = False

        def reset(self):
            pass

        def feed_audio(self, pcm_16k):
            return [SimpleNamespace(pcm_16k=pcm_16k, duration_ms=500.0, peak_rms=0.2, timestamp=time.time())]

        def flush(self):
            return None

    shared_qwen3 = _SharedQwen3Stub()
    cfg = AppConfig(local_lang="en", remote_lang="ja", confirm_before_speak=False)

    # Pre-seed isolated en<->ja glossary in CALL_TRANSLATOR_DATA_DIR
    en_ja_path = get_glossary_path_for_pair("en", "ja")
    GlossaryStore([GlossaryEntry("invoice", "請求書", "en->ja", True)]).save_json(en_ja_path)

    session = TranslationSession(
        cfg,
        vad_a=_DummyVad(),
        vad_b=_DummyVad(),
        chinese_asr=shared_qwen3,
        myanmar_asr=shared_qwen3,
        translator=_MultilangTranslatorStub(),
        tts=_StubTts(),
        on_utterance=events.append,
        on_error=lambda msg, exc: errors.append((msg, exc)),
    )
    session._loaded_tier = ModelTier.FLAGSHIP
    session._loaded_mode = SessionMode.BIDIRECTIONAL
    session._loaded_local_lang = "en"
    session._loaded_remote_lang = "ja"

    try:
        assert session.local_lang == "en"
        assert session.remote_lang == "ja"
        assert session.glossary.list_entries("en->ja")[0].src_term == "invoice"

        session.start(with_audio_io=False)
        speech = np.full(8000, 0.2, dtype=np.float32)

        # Fire Dir A (en) & Dir B (ja) concurrently on the shared Qwen3ASREngine
        session.inject_mic_audio(speech, flush=False)
        session.inject_loopback_audio(speech, flush=False)
        assert session.wait_for_idle(timeout_s=10.0)
        assert not errors
        assert max_concurrent[0] == 1  # Shared Qwen3ASREngine lock serialized safely
        assert {lang for lang, _tid in asr_calls} == {"en", "ja"}

        dir_a = [e for e in events if e.direction == Direction.DIR_A_ZH_TO_MY]
        dir_b = [e for e in events if e.direction == Direction.DIR_B_MY_TO_ZH]
        assert len(dir_a) == 1
        assert dir_a[0].src_lang == "en" and dir_a[0].tgt_lang == "ja"
        assert dir_a[0].back_translation.startswith("[back:en]")
        assert len(dir_b) == 1
        assert dir_b[0].src_lang == "ja" and dir_b[0].tgt_lang == "en"

        # Switching to LISTEN_ONLY must NOT close shared Qwen3ASREngine still used by Dir B!
        session._unload_dir_a_only()
        assert shared_qwen3.closed is False
        assert session._chinese_asr is None
        assert session._myanmar_asr is shared_qwen3

        # Stop & switch_languages without needing live model weights
        session.stop()
        session._loaded_mode = None
        session._loaded_scenario = None
        session.switch_languages("zh", "my")
        assert session.local_lang == "zh"
        assert session.remote_lang == "my"
        assert len(session.glossary.list_entries("zh->my")) >= 5
    finally:
        session.close()
        assert shared_qwen3.closed is True


def test_r5_compliance_audit_zero_forbidden_packages() -> None:
    install_f5_stubs()
    res = audit_environment(project_root=get_app_root(), check_stubs=True)
    assert res.ok is True
    assert res.forbidden_packages == []
    assert res.source_violations == []


def test_engines_lazy_init_avoids_torch_for_onnx_only_import() -> None:
    repo_src = (get_app_root() / "src").resolve()
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import json, sys; sys.path.insert(0, {str(repo_src)!r}); "
                "import call_translator.engines.myanmar_asr_onnx as m; "
                "print(json.dumps({"
                "'torch': 'torch' in sys.modules, "
                "'torchaudio': 'torchaudio' in sys.modules, "
                "'has_cls': hasattr(m, 'MyanmarASROnnxEngine')"
                "}))"
            ),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    info = json.loads(proc.stdout.strip())
    assert info == {"torch": False, "torchaudio": False, "has_cls": True}

    import call_translator.engines as eng_pkg

    for sym in eng_pkg.__all__:
        assert hasattr(eng_pkg, sym), f"Missing lazy export {sym}"


def test_glossary_for_pair_corrupt_json_stays_empty_for_non_zh_my(tmp_path: Path) -> None:
    bad_path = get_glossary_path_for_pair("ja", "ko", data_dir=tmp_path)
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("{corrupt json", encoding="utf-8")

    store = GlossaryStore.for_pair("ja", "ko", data_dir=tmp_path)
    assert store.list_entries() == []

    # Non-list valid JSON also stays empty for non-zh<->my pairs
    bad_path.write_text('{"not": "a list"}', encoding="utf-8")
    assert GlossaryStore.for_pair("ja", "ko", data_dir=tmp_path).list_entries() == []

    # zh<->my still falls back to DEFAULT_GLOSSARY_ENTRIES
    zh_my_path = get_glossary_path_for_pair("zh", "my", data_dir=tmp_path)
    zh_my_path.write_text("{corrupt", encoding="utf-8")
    assert len(GlossaryStore.for_pair("zh", "my", data_dir=tmp_path).list_entries()) >= 5
