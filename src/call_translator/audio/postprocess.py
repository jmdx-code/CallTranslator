"""Post-synthesis TTS audio post-processing: leading/trailing silence trim, fade, and soft limiter."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


def apply_soft_limiter(
    pcm: np.ndarray,
    ceiling: float = 0.89,
    knee: float = 0.78,
) -> np.ndarray:
    """Apply a transparent soft-knee peak limiter keeping peak <= ceiling (~ -1.0 dBFS)."""
    wav = np.asarray(pcm, dtype=np.float32)
    if wav.size == 0:
        return wav.copy()
    if not np.all(np.isfinite(wav)):
        wav = np.nan_to_num(wav, nan=0.0, posinf=ceiling, neginf=-ceiling)

    abs_w = np.abs(wav)
    if float(np.max(abs_w)) <= ceiling:
        return wav.copy()

    out = wav.copy()
    headroom = max(1e-4, ceiling - knee)
    mask = abs_w > knee
    if np.any(mask):
        over = abs_w[mask] - knee
        compressed = knee + headroom * np.tanh(over / headroom)
        out[mask] = np.sign(wav[mask]) * compressed
    return np.clip(out, -ceiling, ceiling).astype(np.float32, copy=False)


def trim_trailing_silence(
    pcm_24k: np.ndarray,
    sample_rate: int = 24000,
    frame_ms: float = 10.0,
    rel_threshold_db: float = -35.0,
    abs_floor_db: float = -39.5,
    max_leading_silence_ms: float = 80.0,
    tail_release_ms: float = 115.0,
    fade_out_ms: float = 15.0,
    fade_in_ms: float = 5.0,
    peak_ceiling: float = 0.89,
) -> np.ndarray:
    """Trim excess leading/trailing silence from TTS output without clipping final syllables.

    Analyzes audio in 10 ms RMS frames, preserves ~120 ms natural release tail + 15 ms cosine
    fade-out, trims leading dead silence beyond 80 ms, and applies a soft -1 dBFS peak limiter.
    """
    wav = np.asarray(pcm_24k, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1) if wav.shape[1] <= 8 else wav.mean(axis=0)
    if wav.size == 0:
        return np.zeros(0, dtype=np.float32)
    if not np.all(np.isfinite(wav)):
        wav = np.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)

    # Remove tiny DC offset before RMS analysis
    wav = wav - float(np.mean(wav))
    peak_abs = float(np.max(np.abs(wav)))
    if peak_abs < 1e-6:
        return np.zeros(0, dtype=np.float32)

    frame_len = max(1, int(round(sample_rate * (frame_ms / 1000.0))))
    n_frames = (len(wav) + frame_len - 1) // frame_len
    padded_len = n_frames * frame_len
    padded = np.zeros(padded_len, dtype=np.float32)
    padded[: len(wav)] = wav
    frames = padded.reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames * frames, axis=1))

    peak_rms = float(np.max(frame_rms))
    if peak_rms < 1e-6:
        return np.zeros(0, dtype=np.float32)

    thresh = max(
        (10.0 ** (rel_threshold_db / 20.0)) * peak_rms,
        10.0 ** (abs_floor_db / 20.0),
    )
    active_idx = np.where(frame_rms >= thresh)[0]
    if active_idx.size == 0:
        return apply_soft_limiter(wav, ceiling=peak_ceiling)

    first_frame = int(active_idx[0])
    last_frame = int(active_idx[-1])

    lead_keep_samples = int(round(sample_rate * (max_leading_silence_ms / 1000.0)))
    tail_keep_samples = int(round(sample_rate * (tail_release_ms / 1000.0)))

    start_sample = max(0, first_frame * frame_len - lead_keep_samples)
    end_sample = min(len(wav), (last_frame + 1) * frame_len + tail_keep_samples)
    if end_sample <= start_sample:
        return apply_soft_limiter(wav, ceiling=peak_ceiling)

    trimmed = wav[start_sample:end_sample].astype(np.float32, copy=True)

    # Smooth cosine fade-in if front was trimmed
    if start_sample > 0 and fade_in_ms > 0:
        fi_len = min(len(trimmed) // 4, int(round(sample_rate * (fade_in_ms / 1000.0))))
        if fi_len > 1:
            t = np.linspace(0.0, np.pi, fi_len, dtype=np.float32)
            fade_in = 0.5 * (1.0 - np.cos(t))
            trimmed[:fi_len] *= fade_in

    # Smooth 15 ms cosine fade-out at release tail
    if fade_out_ms > 0:
        fo_len = min(len(trimmed), int(round(sample_rate * (fade_out_ms / 1000.0))))
        if fo_len > 1:
            t = np.linspace(0.0, np.pi, fo_len, dtype=np.float32)
            fade_out = 0.5 * (1.0 + np.cos(t))
            trimmed[-fo_len:] *= fade_out

    return apply_soft_limiter(trimmed, ceiling=peak_ceiling)


def _find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    win_default = Path(r"D:\software\audiokit\ffmpeg_win\ffmpeg.exe")
    if win_default.is_file():
        return str(win_default)
    return None


def probe_audio_ffmpeg(
    wav_path: Path | str | None = None,
    pcm: np.ndarray | None = None,
    sample_rate: int = 24000,
    silence_noise_db: float = -40.0,
    silence_min_d: float = 0.3,
) -> dict[str, Any]:
    """Probe volume and silence characteristics via ffmpeg volumedetect + silencedetect."""
    ffmpeg = _find_ffmpeg()
    if ffmpeg is None:
        return {"ffmpeg_available": False}

    tmp_path: Path | None = None
    target_path: Path
    try:
        if wav_path is not None:
            target_path = Path(wav_path)
            info = sf.info(str(target_path))
            dur_s = float(info.duration)
        elif pcm is not None:
            arr = np.asarray(pcm, dtype=np.float32)
            dur_s = float(len(arr)) / float(sample_rate) if sample_rate > 0 else 0.0
            fd, tmp_name = tempfile.mkstemp(suffix=".wav", prefix="ct_probe_")
            os.close(fd)
            tmp_path = Path(tmp_name)
            sf.write(str(tmp_path), arr, int(sample_rate))
            target_path = tmp_path
        else:
            raise ValueError("Either wav_path or pcm must be provided")

        cmd = [
            ffmpeg,
            "-hide_banner",
            "-i",
            str(target_path),
            "-af",
            f"volumedetect,silencedetect=noise={silence_noise_db}dB:d={silence_min_d}",
            "-f",
            "null",
            "-",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        stderr = res.stderr or ""
        mean_m = re.search(r"mean_volume:\s*([-\d.]+)\s*dB", stderr)
        max_m = re.search(r"max_volume:\s*([-\d.]+)\s*dB", stderr)

        starts = [float(x) for x in re.findall(r"silence_start:\s*([\d.]+)", stderr)]
        ends_durs = [
            (float(e), float(d))
            for e, d in re.findall(r"silence_end:\s*([\d.]+)\s*\|\s*silence_duration:\s*([\d.]+)", stderr)
        ]
        segments: list[dict[str, float]] = []
        for idx, (e_val, d_val) in enumerate(ends_durs):
            s_val = starts[idx] if idx < len(starts) else max(0.0, e_val - d_val)
            segments.append({"start": round(s_val, 3), "end": round(e_val, 3), "duration": round(d_val, 3)})
        # Handle unclosed trailing silence_start if ffmpeg didn't print silence_end
        if len(starts) > len(ends_durs):
            s_val = starts[-1]
            d_val = max(0.0, dur_s - s_val)
            segments.append({"start": round(s_val, 3), "end": round(dur_s, 3), "duration": round(d_val, 3)})

        trailing_silence = 0.0
        for seg in segments:
            if abs(seg["end"] - dur_s) <= 0.05:
                trailing_silence = seg["duration"]

        return {
            "ffmpeg_available": True,
            "duration_s": round(dur_s, 3),
            "mean_volume_db": float(mean_m.group(1)) if mean_m else None,
            "max_volume_db": float(max_m.group(1)) if max_m else None,
            "silence_segments": segments,
            "trailing_silence_s": round(trailing_silence, 3),
        }
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
