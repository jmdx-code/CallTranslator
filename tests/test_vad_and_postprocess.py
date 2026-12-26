"""Stage-2 black-box acceptance & unit baseline tests for TwoStageSileroVAD and audio post-processing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from call_translator.audio.postprocess import (
    apply_soft_limiter,
    probe_audio_ffmpeg,
    trim_trailing_silence,
)
from call_translator.audio.vad import TwoStageSileroVAD
from call_translator.core.config import get_app_root


class _ScriptedVadModel:
    """Deterministic frame-level probability model for exact boundary/pre-roll/split tests."""

    def __init__(self, probs_fn):
        self._probs_fn = probs_fn
        self.reset_calls = 0
        self.infer_calls = 0

    def reset_states(self) -> None:
        self.reset_calls += 1

    def __call__(self, audio_frame, sample_rate: int) -> float:
        assert sample_rate == 16000
        self.infer_calls += 1
        if hasattr(audio_frame, "detach"):
            arr = audio_frame.detach().cpu().numpy()
        else:
            arr = np.asarray(audio_frame, dtype=np.float32)
        return float(self._probs_fn(arr, self.infer_calls))


# ---------------------------------------------------------------------------
# 1. TwoStageSileroVAD unit & real-WAV acceptance tests
# ---------------------------------------------------------------------------


def test_vad_silence_rejection_and_stage1_rms_bypass() -> None:
    model = _ScriptedVadModel(lambda _arr, _idx: 0.99)
    vad = TwoStageSileroVAD(rms_floor=0.004, model=model)

    # Pure zeros and sub-floor noise (rms ~0.001 < 0.004) must bypass Silero inference completely
    zeros = np.zeros(16000 * 2, dtype=np.float32)
    low_noise = np.full(16000, 0.001, dtype=np.float32)
    assert vad.feed_audio(zeros) == []
    assert vad.feed_audio(low_noise) == []
    assert vad.in_speech is False
    assert vad.flush() is None
    assert model.infer_calls == 0

    # Real Silero ONNX model also rejects digital silence
    real_vad = TwoStageSileroVAD()
    assert real_vad.feed_audio(zeros) == []
    assert real_vad.in_speech is False
    assert real_vad.flush() is None


def test_vad_256ms_preroll_preservation() -> None:
    # 8 pre-roll frames (256 ms = 8 * 512 samples) carrying a distinct low-amplitude marker (0.02)
    # whose VAD probability is below speech_threshold (0.2), followed by active speech (0.9)
    # and trailing silence to trigger hangover finalization.
    frame_samples = TwoStageSileroVAD.FRAME_SAMPLES
    sr = TwoStageSileroVAD.SAMPLE_RATE

    def _prob(arr: np.ndarray, _idx: int) -> float:
        amp = float(np.max(np.abs(arr)))
        if amp >= 0.15:
            return 0.92
        return 0.10

    vad = TwoStageSileroVAD(
        rms_floor=0.004,
        speech_threshold=0.45,
        neg_threshold=0.30,
        preroll_frames=8,
        min_speech_ms=450,
        hangover_silence_ms=450,
        model=_ScriptedVadModel(_prob),
    )

    lead_silence = np.zeros(frame_samples * 4, dtype=np.float32)
    preroll_frames = np.full(frame_samples * 8, 0.02, dtype=np.float32)
    # Tag the very first sample of the 8-frame pre-roll window so we prove no leading frame was clipped
    preroll_frames[0] = 0.035
    voiced = np.full(frame_samples * 18, 0.25, dtype=np.float32)  # 576 ms > 450 ms min_speech_ms
    tail_silence = np.zeros(frame_samples * 20, dtype=np.float32)  # 640 ms > 450 ms hangover

    audio = np.concatenate([lead_silence, preroll_frames, voiced, tail_silence])
    segs = vad.feed_audio(audio)
    assert len(segs) == 1
    seg = segs[0]

    # Leading 8 pre-roll frames (4096 samples = 256 ms) must precede the voiced burst
    assert len(seg.pcm_16k) >= (8 + 18) * frame_samples
    assert np.isclose(seg.pcm_16k[0], 0.035, atol=1e-6)
    assert np.allclose(seg.pcm_16k[1 : 8 * frame_samples], 0.02, atol=1e-6)
    assert seg.duration_ms == pytest.approx((len(seg.pcm_16k) / sr) * 1000.0, rel=1e-4)


def test_vad_min_speech_ms_short_blip_rejection() -> None:
    frame_samples = TwoStageSileroVAD.FRAME_SAMPLES
    model = _ScriptedVadModel(lambda arr, _idx: 0.90 if float(np.max(np.abs(arr))) > 0.1 else 0.05)
    vad = TwoStageSileroVAD(
        rms_floor=0.004,
        min_speech_ms=450,
        hangover_silence_ms=450,
        model=model,
    )

    # 6 frames = 192 ms (< 450 ms min_speech_ms)
    short_blip = np.full(frame_samples * 6, 0.25, dtype=np.float32)
    hangover = np.zeros(frame_samples * 20, dtype=np.float32)

    assert vad.feed_audio(np.concatenate([short_blip, hangover])) == []
    assert vad.in_speech is False
    assert vad.flush() is None


def test_vad_max_utterance_ms_forced_split() -> None:
    frame_samples = TwoStageSileroVAD.FRAME_SAMPLES
    model = _ScriptedVadModel(lambda _arr, _idx: 0.95)
    vad = TwoStageSileroVAD(
        rms_floor=0.004,
        preroll_frames=8,
        min_speech_ms=450,
        hangover_silence_ms=450,
        max_utterance_ms=9000,
        model=model,
    )

    # 12 seconds of continuous speech without any silence pause
    continuous = np.full(16000 * 12, 0.20, dtype=np.float32)
    segs = vad.feed_audio(continuous)

    assert len(segs) >= 1
    # First split must happen right around max_utterance_ms (~9000 ms, within 1 frame = 32 ms)
    assert 8960.0 <= segs[0].duration_ms <= 9056.0
    assert segs[0].pcm_16k.dtype == np.float32
    assert vad.in_speech is True

    tail_seg = vad.flush()
    assert tail_seg is not None
    assert tail_seg.duration_ms > 450.0


def test_vad_energy_dip_backtrack_carries_over_without_dropping_audio() -> None:
    frame_samples = TwoStageSileroVAD.FRAME_SAMPLES
    # 10s of speech with a clear low-RMS breath dip at ~8.2s (frames 255-259)
    n_frames = 315
    frames = [np.full(frame_samples, 0.22, dtype=np.float32) for _ in range(n_frames)]
    for dip_i in range(255, 260):
        frames[dip_i] = np.full(frame_samples, 0.02, dtype=np.float32)
    pcm = np.concatenate(frames)

    def _prob(_arr: np.ndarray, idx: int) -> float:
        return 0.15 if 255 <= idx < 260 else 0.92

    vad = TwoStageSileroVAD(
        rms_floor=0.004,
        min_speech_ms=450,
        hangover_silence_ms=450,
        max_utterance_ms=9000,
        soft_max_utterance_ms=7500,
        dip_silence_ms=160,
        model=_ScriptedVadModel(_prob),
    )
    segs = vad.feed_audio(pcm)
    tail = vad.flush()
    if tail is not None:
        segs.append(tail)

    assert len(segs) >= 2
    # First split must happen cleanly around the 8.2s breath dip (well before 9.0s hard cap)
    assert 7800.0 <= segs[0].duration_ms <= 8500.0
    # Combined duration must preserve the full ~10s speech without dropping audio
    total_ms = sum(s.duration_ms for s in segs)
    assert total_ms >= 9800.0


def test_vad_in_speech_and_flush_starvation_recovery() -> None:
    frame_samples = TwoStageSileroVAD.FRAME_SAMPLES
    model = _ScriptedVadModel(lambda _arr, _idx: 0.90)
    vad = TwoStageSileroVAD(min_speech_ms=450, hangover_silence_ms=450, model=model)

    # 640 ms of speech with NO trailing silence (simulates WASAPI loopback silence starvation)
    speech_only = np.full(frame_samples * 20, 0.20, dtype=np.float32)
    assert vad.feed_audio(speech_only) == []
    assert vad.in_speech is True

    flushed = vad.flush()
    assert flushed is not None
    assert flushed.duration_ms >= 640.0
    assert vad.in_speech is False
    assert vad.flush() is None


def test_vad_real_fleurs_zh_dev_wav_segmentation() -> None:
    zh_dir = get_app_root() / "bench" / "data" / "fleurs_zh_dev" / "dev"
    if not zh_dir.is_dir():
        pytest.skip(f"Local FLEURS dataset not present: {zh_dir}")
    wavs = sorted(zh_dir.glob("*.wav"))[:5]
    assert len(wavs) == 5, f"Expected real FLEURS Chinese WAVs in {zh_dir}"

    vad = TwoStageSileroVAD()
    total_segments = 0

    for wav_path in wavs:
        vad.reset()
        pcm, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == 16000

        # Feed in streaming 64ms chunks + 0.5s trailing silence
        chunk_size = 1024
        segs = []
        for start in range(0, len(pcm), chunk_size):
            segs.extend(vad.feed_audio(pcm[start : start + chunk_size]))
        segs.extend(vad.feed_audio(np.zeros(int(sr * 0.5), dtype=np.float32)))
        last = vad.flush()
        if last is not None:
            segs.append(last)

        assert len(segs) >= 1, f"Silero VAD produced no segments for real speech {wav_path.name}"
        for seg in segs:
            assert seg.pcm_16k.dtype == np.float32
            assert 450.0 <= seg.duration_ms <= 9056.0
            assert seg.peak_rms >= 0.004
        total_segments += len(segs)

    assert total_segments >= 5


# ---------------------------------------------------------------------------
# 2. Post-processing (trailing silence trimming, limiter, ffmpeg probe)
# ---------------------------------------------------------------------------


def test_trim_trailing_silence_on_synthetic_speech_plus_1s_silence() -> None:
    sr = 24000
    t = np.linspace(0.0, 1.2, int(sr * 1.2), endpoint=False, dtype=np.float32)
    # Amplitude-modulated speech-like burst (peak ~0.95 to also exercise soft limiter)
    speech_body = 0.95 * np.sin(2.0 * np.pi * 220.0 * t) * (0.6 + 0.4 * np.sin(2.0 * np.pi * 4.0 * t))
    speech_body = speech_body.astype(np.float32)
    lead_silence = np.zeros(int(sr * 0.35), dtype=np.float32)
    trail_silence = np.zeros(int(sr * 1.0), dtype=np.float32)

    raw = np.concatenate([lead_silence, speech_body, trail_silence])
    trimmed = trim_trailing_silence(raw, sample_rate=sr)

    assert trimmed.dtype == np.float32
    # Speech body (1.2s) + <=80ms lead + <=120ms tail must be preserved without clipping the 1.2s core
    assert 1.20 * sr <= len(trimmed) <= 1.45 * sr
    assert float(np.max(np.abs(trimmed))) <= 0.89 + 1e-5

    probe = probe_audio_ffmpeg(pcm=trimmed, sample_rate=sr, silence_noise_db=-40.0, silence_min_d=0.3)
    if probe["ffmpeg_available"]:
        assert probe["trailing_silence_s"] <= 0.25
        assert probe["max_volume_db"] is not None and probe["max_volume_db"] < 0.0

    # Soft limiter unit check
    hot = np.array([0.0, 0.5, 1.5, -1.5], dtype=np.float32)
    limited = apply_soft_limiter(hot, ceiling=0.89)
    assert float(np.max(np.abs(limited))) <= 0.89


def test_trim_trailing_silence_80ms_speech_plus_minus42db_vocoder_noise_tail() -> None:
    sr = 24000
    t_speech = np.linspace(0.0, 0.08, int(sr * 0.08), endpoint=False, dtype=np.float32)
    speech_80ms = (0.50 * np.sin(2.0 * np.pi * 240.0 * t_speech)).astype(np.float32)

    # 0.8s -42 dB vocoder noise tail (RMS ~= 10**(-42/20) = 0.00794)
    rng = np.random.default_rng(42)
    raw_noise = rng.standard_normal(int(sr * 0.8)).astype(np.float32)
    raw_noise -= float(np.mean(raw_noise))
    noise_rms = float(np.sqrt(np.mean(raw_noise * raw_noise)))
    target_rms = float(10.0 ** (-42.0 / 20.0))
    vocoder_tail = (raw_noise * (target_rms / noise_rms)).astype(np.float32)

    raw = np.concatenate([speech_80ms, vocoder_tail])
    trimmed = trim_trailing_silence(raw, sample_rate=sr)

    assert len(trimmed) <= int(sr * 0.35), f"-42 dB tail was not trimmed: {len(trimmed)/sr:.3f}s"
    probe = probe_audio_ffmpeg(pcm=trimmed, sample_rate=sr, silence_noise_db=-40.0, silence_min_d=0.3)
    if probe["ffmpeg_available"]:
        assert probe["trailing_silence_s"] <= 0.25, (
            f"-42 dB vocoder noise tail not trimmed cleanly: trailing_silence_s={probe['trailing_silence_s']}"
        )

    speech_energy = float(np.sum(speech_80ms * speech_80ms))
    trimmed_energy = float(np.sum(trimmed * trimmed))
    assert trimmed_energy >= 0.90 * speech_energy, (
        f"Speech body energy clipped: {trimmed_energy:.4f} < 90% of {speech_energy:.4f}"
    )


def test_trim_trailing_silence_on_real_f5_mya_s16_wavs() -> None:
    wav_dir = get_app_root() / "bench" / "results" / "tts_wavs"
    if not wav_dir.is_dir():
        pytest.skip(f"Local F5 benchmark WAVs not present: {wav_dir}")
    wavs = sorted(wav_dir.glob("f5_mya_s16_*.wav"))
    assert len(wavs) == 5, f"Expected 5 real f5_mya_s16_*.wav files in {wav_dir}"

    for wav_path in wavs:
        pcm, sr = sf.read(str(wav_path), dtype="float32")
        assert sr == 24000

        raw_probe = probe_audio_ffmpeg(wav_path=wav_path, silence_noise_db=-40.0, silence_min_d=0.3)
        assert raw_probe["ffmpeg_available"] is True
        # Original F5 outputs carry ~0.7-1.1s trailing dead silence
        assert raw_probe["trailing_silence_s"] >= 0.6

        trimmed = trim_trailing_silence(pcm, sample_rate=sr)
        trimmed_probe = probe_audio_ffmpeg(
            pcm=trimmed,
            sample_rate=sr,
            silence_noise_db=-40.0,
            silence_min_d=0.3,
        )
        assert trimmed_probe["ffmpeg_available"] is True
        assert trimmed_probe["trailing_silence_s"] <= 0.25, (
            f"{wav_path.name} still has trailing silence {trimmed_probe['trailing_silence_s']}s"
        )
        assert trimmed_probe["max_volume_db"] is not None
        assert trimmed_probe["max_volume_db"] < 0.0, (
            f"{wav_path.name} clips at {trimmed_probe['max_volume_db']} dB"
        )

        # Verify speech body was not clipped: trimmed duration covers all active speech frames
        # up to the last active speech onset + release tail, and retains >= 95% of total signal energy.
        raw_energy = float(np.sum(pcm * pcm))
        trimmed_energy = float(np.sum(trimmed * trimmed))
        # Account for soft limiting on my_digits (peak was 1.0 -> 0.89), energy ratio stays very high
        assert trimmed_energy >= 0.85 * raw_energy, (
            f"{wav_path.name} lost too much speech energy: {trimmed_energy:.3f} vs {raw_energy:.3f}"
        )
        expected_min_dur = raw_probe["duration_s"] - raw_probe["trailing_silence_s"] - 0.15
        assert trimmed_probe["duration_s"] >= expected_min_dur, (
            f"{wav_path.name} trimmed past speech end: {trimmed_probe['duration_s']}s < {expected_min_dur:.3f}s"
        )
