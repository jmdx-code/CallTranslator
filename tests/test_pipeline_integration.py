"""Stage-2 real-model integration tests against bench/data/ and SPEC.md §1 quality & VRAM gates."""

from __future__ import annotations

import gc
import json
import os
import re
import subprocess
import threading
import time
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr

jiwer = pytest.importorskip("jiwer")

from call_translator.audio.devices import clear_torch_cache_if_loaded, query_gpu_vram_mib
from call_translator.audio.postprocess import probe_audio_ffmpeg
from call_translator.audio.vad import TwoStageSileroVAD
from call_translator.core.compliance import configure_offline_env, install_f5_stubs
from call_translator.core.config import get_app_root
from call_translator.engines import (
    AsymmetricTranslator,
    ChineseASREngine,
    MmsCpuTtsEngine,
    MyanmarASREngine,
    MyanmarTTSEngine,
)
from call_translator.text.glossary import GlossaryStore

_MY_STRIP_RE = re.compile(r"[\s\u200b\u200c\u200d\ufeff၊။,.;:!?\"'()\[\]{}\-—–…]+")
_ZH_STRIP_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》,.!?;:\"'—\-…]+")

# Traditional-only characters that should not appear when Simplified Chinese prompt is active
_TRADITIONAL_ONLY_SAMPLE = set("體國臺萬與專業東絲兩嚴喪個豐臨為麗舉麼義烏樂喬習鄉書買亂爭於虧雲亞產享京親億僅從")


@pytest.fixture(scope="module", autouse=True)
def _offline_and_stubs() -> None:
    install_f5_stubs()
    configure_offline_env(True)


def _norm_my(text: str) -> str:
    return _MY_STRIP_RE.sub("", unicodedata.normalize("NFC", text or "")).strip()


def _norm_zh(text: str) -> str:
    return _ZH_STRIP_RE.sub("", unicodedata.normalize("NFKC", text or "").lower()).strip()


def _load_wav_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        wav = soxr.resample(wav, int(sr), 16000).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _query_gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


def _load_fleurs_zh_clips(limit: int = 20) -> list[dict]:
    bench_data = get_app_root() / "bench" / "data"
    tsv_path = bench_data / "fleurs_zh_dev" / "fleurs_zh_dev.tsv"
    if not tsv_path.is_file():
        tsv_path = bench_data / "fleurs_zh_dev.tsv"
    assert tsv_path.is_file(), f"Missing FLEURS Chinese TSV at {tsv_path}"

    audio_root = bench_data / "fleurs_zh_dev"
    wav_map = {p.name: p for p in audio_root.rglob("*.wav")}
    rows: list[dict] = []
    with tsv_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 6:
                continue
            utt_id, fname, raw_text, _norm_text, _chars, num_samples = parts[:6]
            if fname not in wav_map:
                continue
            try:
                dur_s = int(num_samples) / 16000.0
            except ValueError:
                continue
            if 2.0 <= dur_s <= 10.0:
                rows.append({"id": utt_id, "path": wav_map[fname], "ref": raw_text.strip(), "dur_s": dur_s})

    rows.sort(key=lambda r: (r["dur_s"], r["id"]))
    step = max(1, len(rows) // limit)
    selected = rows[::step][:limit]
    assert len(selected) == limit, f"Expected {limit} Chinese clips, got {len(selected)}"
    return selected


# ---------------------------------------------------------------------------
# 1. Myanmar ASR on real burmese_eval_30.json (Clean + 12kbps Opus VoIP)
# ---------------------------------------------------------------------------


def test_myanmar_asr_clean_and_voip_accuracy() -> None:
    manifest_path = get_app_root() / "bench" / "data" / "burmese_eval_30.json"
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(items) == 30

    engine = MyanmarASREngine(device="cuda")
    try:
        clean_refs, clean_hyps, clean_ms = [], [], []
        voip_refs, voip_hyps, voip_ms = [], [], []

        for it in items:
            ref = _norm_my(it["norm_text"])
            clean_wav = _load_wav_16k(Path(it["clean_path"]))
            c_res = engine.transcribe(clean_wav)
            clean_refs.append(ref)
            clean_hyps.append(_norm_my(c_res.merged_text))
            clean_ms.append(c_res.latency_ms)

            voip_wav = _load_wav_16k(Path(it["voip_path"]))
            v_res = engine.transcribe(voip_wav)
            voip_refs.append(ref)
            voip_hyps.append(_norm_my(v_res.merged_text))
            voip_ms.append(v_res.latency_ms)

        clean_acc = max(0.0, 1.0 - jiwer.cer(clean_refs, clean_hyps)) * 100.0
        voip_acc = max(0.0, 1.0 - jiwer.cer(voip_refs, voip_hyps)) * 100.0
        print(
            f"\n[MyanmarASR] Clean acc={clean_acc:.2f}% (mean {np.mean(clean_ms):.1f}ms) | "
            f"VoIP 12kbps acc={voip_acc:.2f}% (mean {np.mean(voip_ms):.1f}ms)"
        )
        assert clean_acc >= 80.0, f"Myanmar ASR Clean accuracy {clean_acc:.2f}% < 80%"
        assert voip_acc >= 80.0, f"Myanmar ASR VoIP accuracy {voip_acc:.2f}% < 80%"
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 2. Chinese ASR ("turbo" & "small") on real FLEURS Chinese (20 clips)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_tier", "min_acc_pct"),
    [
        ("turbo", 85.0),
        ("small", 80.0),
    ],
)
def test_chinese_asr_accuracy_and_simplified_output(model_tier: str, min_acc_pct: float) -> None:
    clips = _load_fleurs_zh_clips(limit=20)
    engine = ChineseASREngine(model_tier, device="cuda")
    try:
        refs, hyps, latencies = [], [], []
        trad_hits = 0
        for clip in clips:
            wav = _load_wav_16k(clip["path"])
            res = engine.transcribe(wav)
            assert res.text, f"Empty transcript for {clip['path'].name}"
            refs.append(_norm_zh(clip["ref"]))
            hyps.append(_norm_zh(res.text))
            latencies.append(res.latency_ms)
            if any(ch in _TRADITIONAL_ONLY_SAMPLE for ch in res.text):
                trad_hits += 1

        acc = max(0.0, 1.0 - jiwer.cer(refs, hyps)) * 100.0
        print(
            f"\n[ChineseASR-{model_tier}] 20-clip acc={acc:.2f}% "
            f"(mean {np.mean(latencies):.1f}ms, trad_chars_clips={trad_hits}/20)"
        )
        assert acc >= min_acc_pct, f"ChineseASR({model_tier}) accuracy {acc:.2f}% < {min_acc_pct}%"
        max_trad_allowed = 0 if model_tier == "turbo" else 2
        assert trad_hits <= max_trad_allowed, (
            f"Unexpected Traditional Chinese characters detected in {trad_hits}/20 clips (limit={max_trad_allowed})"
        )
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 3. Asymmetric MT & Dynamic Glossary (zh->en->my, my->zh, back-translation)
# ---------------------------------------------------------------------------


def test_asymmetric_translator_glossary_and_bidirectional_routing() -> None:
    glossary = GlossaryStore()
    translator = AsymmetricTranslator(device="cuda")
    try:
        zh_cases = [
            ("请核对一下这笔清关费。", ["အကောက်ခွန်ရှင်းလင်းခ"]),
            ("请把确认单发给我。", ["အတည်ပြုစာရွက်"]),
            ("我们需要十台型号A200。", ["မော်ဒယ် A200"]),
            ("这批货明天送到仰光。", ["ရန်ကုန်"]),
            ("下周二发往曼德勒。", ["မန္တလေး"]),
            (
                "请把型号A200的清关费和确认单发到仰光，再发到曼德勒。",
                [
                    "မော်ဒယ် A200",
                    "အကောက်ခွန်ရှင်းလင်းခ",
                    "အတည်ပြုစာရွက်",
                    "ရန်ကုန်",
                    "မန္တလေး",
                ],
            ),
        ]

        total_expected = 0
        total_matched = 0
        for zh_src, expected_my_terms in zh_cases:
            res = translator.translate_zh_to_my(zh_src, glossary=glossary, beam_size=2)
            back_zh = translator.back_translate_my_to_zh(res.tgt_my, beam_size=1)

            assert res.en_pivot, f"Empty en_pivot for {zh_src}"
            assert res.tgt_my, f"Empty tgt_my for {zh_src}"
            assert back_zh, f"Empty back_translation for {zh_src}"

            for field_name, val in (("en_pivot", res.en_pivot), ("tgt_my", res.tgt_my), ("back_zh", back_zh)):
                assert "XTERM" not in val.upper(), f"Anchor leaked in {field_name}: {val!r}"

            for term in expected_my_terms:
                total_expected += 1
                if term in res.tgt_my:
                    total_matched += 1
                else:
                    pytest.fail(f"Glossary miss for {term!r} in {res.tgt_my!r} (src={zh_src!r})")

        hit_rate = (total_matched / total_expected) * 100.0
        print(f"\n[AsymmetricTranslator] Glossary hit rate={hit_rate:.1f}% ({total_matched}/{total_expected})")
        assert hit_rate == 100.0

        # Direction B: syllable-spaced Myanmar -> merged -> Chinese
        my_raw = "မ င်္ဂ လာ ပါ ။ ရ န် ကု န် ကို မ န က် ဖြ န် ပို့ ပေး ပါ ။"
        my_res = translator.translate_my_to_zh(my_raw, glossary=glossary, beam_size=2)
        assert " " not in my_res.src_my_merged.replace("။ ", "")
        assert my_res.src_my_merged.startswith("မင်္ဂလာပါ။")
        assert my_res.tgt_zh and any("\u4e00" <= ch <= "\u9fff" for ch in my_res.tgt_zh)
        print(f"[AsymmetricTranslator] MY->ZH: {my_res.src_my_merged!r} -> {my_res.tgt_zh!r} ({my_res.latency_ms:.1f}ms)")
    finally:
        translator.close()


# ---------------------------------------------------------------------------
# 4. F5-Myanmar-TTS (steps=16, offline) + FFmpeg + ASR Roundtrip + MMS CPU
# ---------------------------------------------------------------------------


def test_f5_tts_ffmpeg_roundtrip_and_mms_cpu_fallback() -> None:
    # A. F5-Myanmar-TTS v2 (CUDA, steps=16) + roundtrip ASR check
    tts = MyanmarTTSEngine(backend="f5", device="cuda", steps=16)
    asr = MyanmarASREngine(device="cuda")
    try:
        sentences = [
            "မင်္ဂလာပါ ခင်ဗျာ။",
            "မော်ဒယ် A200 စျေးနှုန်း US$3,500 ဖြစ်ပါတယ်။",
            "အတည်ပြုစာရွက်ကို ရန်ကုန်သို့ ပို့ပေးပါ။",
            "စုစုပေါင်း ကျသင့်ငွေ 3,500 Ks ဖြစ်ပါတယ်။",
        ]
        refs, hyps = [], []
        for sent in sentences:
            tts_res = tts.synthesize(sent)
            assert tts_res.sample_rate == 24000
            assert tts_res.pcm_24k.dtype == np.float32
            assert len(tts_res.pcm_24k) > 0
            assert tts_res.backend == "f5"
            assert not any(ch.isascii() and ch.isalnum() for ch in tts_res.tts_input_text)

            probe = probe_audio_ffmpeg(
                pcm=tts_res.pcm_24k,
                sample_rate=24000,
                silence_noise_db=-40.0,
                silence_min_d=0.3,
            )
            assert probe["ffmpeg_available"] is True
            assert probe["trailing_silence_s"] <= 0.25, (
                f"Trailing silence {probe['trailing_silence_s']}s > 0.25s for {sent!r}"
            )
            assert probe["max_volume_db"] is not None and probe["max_volume_db"] < 0.0

            pcm_16k = soxr.resample(tts_res.pcm_24k, 24000, 16000).astype(np.float32)
            asr_res = asr.transcribe(pcm_16k)
            refs.append(_norm_my(tts_res.tts_input_text))
            hyps.append(_norm_my(asr_res.merged_text))

        roundtrip_acc = max(0.0, 1.0 - jiwer.cer(refs, hyps)) * 100.0
        print(f"\n[F5-TTS steps=16] Roundtrip MyanmarASR intelligibility={roundtrip_acc:.2f}%")
        assert roundtrip_acc >= 80.0, f"F5 roundtrip intelligibility {roundtrip_acc:.2f}% < 80%"

        # Regression: punctuation-only input must short-circuit with 0.0s empty audio without invoking DiT
        from unittest.mock import patch

        with patch.object(tts._impl.model, "sample", side_effect=AssertionError("DiT must not run")):
            empty_res = tts.synthesize("!!!...---???")
        assert empty_res.duration_s == 0.0
        assert len(empty_res.pcm_24k) == 0
        assert empty_res.tts_input_text == ""

        # Regression: short currency utterance "US$0.50" trims trailing silence <= 0.25s
        short_curr_res = tts.synthesize("US$0.50")
        assert len(short_curr_res.pcm_24k) > 0
        short_probe = probe_audio_ffmpeg(
            pcm=short_curr_res.pcm_24k,
            sample_rate=24000,
            silence_noise_db=-40.0,
            silence_min_d=0.3,
        )
        assert short_probe["ffmpeg_available"] is True
        assert short_probe["trailing_silence_s"] <= 0.25
        assert short_probe["max_volume_db"] is not None and short_probe["max_volume_db"] < 0.0
    finally:
        tts.close()
        asr.close()
        gc.collect()
        clear_torch_cache_if_loaded()

    # B. MMS CPU fallback: 0 MiB per-process CUDA footprint + clean 24kHz audio
    _, _, proc_before = query_gpu_vram_mib()
    import sys as _sys
    _torch = _sys.modules.get("torch")
    alloc_before_b = _torch.cuda.memory_allocated() if (_torch is not None and _torch.cuda.is_available()) else 0
    mms = MmsCpuTtsEngine()
    try:
        mms_res = mms.synthesize("မော်ဒယ် A200 က US$3,500 ပါ။")
        _, _, proc_after = query_gpu_vram_mib()
        alloc_after_b = _torch.cuda.memory_allocated() if (_torch is not None and _torch.cuda.is_available()) else 0
        proc_delta = max(0, proc_after - proc_before) if (proc_before >= 0 and proc_after >= 0) else 0
        alloc_delta_mib = max(0.0, (alloc_after_b - alloc_before_b) / (1024.0 * 1024.0))
        vram_delta = max(float(proc_delta), alloc_delta_mib)
        assert mms_res.sample_rate == 24000
        assert mms_res.backend == "mms"
        assert mms_res.pcm_24k.dtype == np.float32
        assert len(mms_res.pcm_24k) > 0
        probe = probe_audio_ffmpeg(pcm=mms_res.pcm_24k, sample_rate=24000, silence_noise_db=-40.0, silence_min_d=0.3)
        assert probe["trailing_silence_s"] <= 0.25
        assert probe["max_volume_db"] is not None and probe["max_volume_db"] < 0.0
        print(
            f"[MMS-TTS CPU] dur={mms_res.duration_s:.2f}s, synth={mms_res.latency_ms:.1f}ms, "
            f"proc_delta={proc_delta} MiB, torch_alloc_delta={alloc_delta_mib:.2f} MiB"
        )
        assert vram_delta <= 16.0, (
            f"MMS CPU TTS unexpectedly allocated {vram_delta:.2f} MiB per-process VRAM "
            f"(proc_delta={proc_delta}, alloc_delta={alloc_delta_mib:.2f})"
        )
    finally:
        mms.close()


# ---------------------------------------------------------------------------
# 5. 5-Model Concurrent Peak VRAM Budget (<= 4.8 GiB = 4915 MiB)
# ---------------------------------------------------------------------------


def test_five_model_concurrent_bidirectional_vram_budget() -> None:
    gc.collect()
    import sys as _sys
    _torch = _sys.modules.get("torch")
    clear_torch_cache_if_loaded()
    if _torch is not None and _torch.cuda.is_available():
        _torch.cuda.reset_peak_memory_stats()

    baseline_mib = _query_gpu_used_mib()
    assert baseline_mib > 0

    zh_clips = _load_fleurs_zh_clips(limit=4)
    my_manifest = json.loads((get_app_root() / "bench" / "data" / "burmese_eval_30.json").read_text(encoding="utf-8"))
    my_clips = [_load_wav_16k(Path(it["voip_path"])) for it in my_manifest[:4]]
    zh_wavs = [_load_wav_16k(c["path"]) for c in zh_clips]

    vad_a = TwoStageSileroVAD()
    vad_b = TwoStageSileroVAD()
    my_asr = MyanmarASREngine(device="cuda")
    zh_asr = ChineseASREngine("turbo", device="cuda")
    translator = AsymmetricTranslator(device="cuda")
    tts = MyanmarTTSEngine(backend="f5", device="cuda", steps=16)
    glossary = GlossaryStore()

    stop_ev = threading.Event()
    peak_mib_box = [baseline_mib]
    errors: list[str] = []
    dir_a_outputs: list[tuple[str, str, float]] = []
    dir_b_outputs: list[tuple[str, str]] = []

    def _vram_sampler() -> None:
        while not stop_ev.is_set():
            cur = _query_gpu_used_mib()
            if cur > peak_mib_box[0]:
                peak_mib_box[0] = cur
            time.sleep(0.15)

    def _run_dir_a() -> None:
        try:
            for wav in zh_wavs:
                vad_a.reset()
                segs = vad_a.feed_audio(wav)
                last = vad_a.flush()
                if last is not None:
                    segs.append(last)
                pcm = segs[0].pcm_16k if segs else wav
                asr_res = zh_asr.transcribe(pcm)
                mt_res = translator.translate_zh_to_my(asr_res.text, glossary=glossary, beam_size=2)
                _ = translator.back_translate_my_to_zh(mt_res.tgt_my, beam_size=1)
                tts_res = tts.synthesize(mt_res.tgt_my)
                assert len(tts_res.pcm_24k) > 0
                dir_a_outputs.append((asr_res.text, mt_res.tgt_my, tts_res.duration_s))
        except Exception as exc:
            errors.append(f"DirA error: {exc!r}")

    def _run_dir_b() -> None:
        try:
            for wav in my_clips:
                vad_b.reset()
                segs = vad_b.feed_audio(wav)
                last = vad_b.flush()
                if last is not None:
                    segs.append(last)
                pcm = segs[0].pcm_16k if segs else wav
                asr_res = my_asr.transcribe(pcm)
                mt_res = translator.translate_my_to_zh(asr_res.raw_syllables, glossary=glossary, beam_size=2)
                assert mt_res.tgt_zh
                dir_b_outputs.append((asr_res.merged_text, mt_res.tgt_zh))
        except Exception as exc:
            errors.append(f"DirB error: {exc!r}")

    sampler = threading.Thread(target=_vram_sampler, daemon=True)
    sampler.start()
    t_a = threading.Thread(target=_run_dir_a)
    t_b = threading.Thread(target=_run_dir_b)
    try:
        t_a.start()
        t_b.start()
        t_a.join(timeout=120)
        t_b.join(timeout=120)
    finally:
        stop_ev.set()
        sampler.join(timeout=5)
        tts.close()
        translator.close()
        zh_asr.close()
        my_asr.close()
        gc.collect()
        clear_torch_cache_if_loaded()

    assert not errors, f"Concurrent pipeline errors: {errors}"
    assert len(dir_a_outputs) == len(zh_wavs)
    assert len(dir_b_outputs) == len(my_clips)

    peak_delta_mib = peak_mib_box[0] - baseline_mib
    peak_delta_gib = peak_delta_mib / 1024.0
    torch_peak_mib = (
        _torch.cuda.max_memory_allocated() / (1024 * 1024)
        if (_torch is not None and _torch.cuda.is_available())
        else 0.0
    )
    print(
        f"\n[5-Model Concurrent VRAM] baseline={baseline_mib} MiB, peak={peak_mib_box[0]} MiB, "
        f"delta={peak_delta_mib} MiB ({peak_delta_gib:.2f} GiB), torch_peak={torch_peak_mib:.0f} MiB"
    )
    assert peak_delta_mib <= 4915, f"Peak VRAM delta {peak_delta_mib} MiB exceeds 4.8 GiB (4915 MiB) budget"
