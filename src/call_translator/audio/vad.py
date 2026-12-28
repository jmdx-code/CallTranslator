"""Two-stage adaptive RMS + Silero ONNX VAD with dynamic noise-floor, speech-rate hangover & valley backtracking."""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ..core.config import get_app_root
from ..core.types import SpeechSegment


@dataclass(frozen=True, slots=True)
class VadPresetConfig:
    """User-selectable VAD pacing preset."""

    name: str
    hangover_scale: float
    min_hangover_ms: float
    max_hangover_ms: float
    soft_max_ms: float
    backtrack_window_ms: float
    dip_silence_ms: float
    adaptive_rate: bool


VAD_PRESETS: dict[str, VadPresetConfig] = {
    "auto_adaptive": VadPresetConfig(
        name="auto_adaptive",
        hangover_scale=1.0,
        min_hangover_ms=288.0,
        max_hangover_ms=576.0,
        soft_max_ms=9000.0,
        backtrack_window_ms=2200.0,
        dip_silence_ms=160.0,
        adaptive_rate=True,
    ),
    "fast_video": VadPresetConfig(
        name="fast_video",
        hangover_scale=0.72,
        min_hangover_ms=280.0,
        max_hangover_ms=360.0,
        soft_max_ms=5600.0,
        backtrack_window_ms=2400.0,
        dip_silence_ms=128.0,
        adaptive_rate=True,
    ),
    "slow_call": VadPresetConfig(
        name="slow_call",
        hangover_scale=1.15,
        min_hangover_ms=450.0,
        max_hangover_ms=650.0,
        soft_max_ms=9600.0,
        backtrack_window_ms=1800.0,
        dip_silence_ms=192.0,
        adaptive_rate=False,
    ),
}


def gentle_low_rms_gain(
    pcm_16k: np.ndarray,
    *,
    low_rms_threshold: float = 0.015,
    target_rms: float = 0.035,
    max_gain: float = 3.0,
    peak_limit: float = 0.85,
) -> np.ndarray:
    """Gently boost genuinely quiet speech (0.0005 < rms < low_rms_threshold) with soft peak ceiling.

    Leaves normal-volume audio (rms >= low_rms_threshold) and digital silence (rms <= 0.0005)
    completely untouched — 0 VRAM, pure NumPy, zero spectral filtering distortion.
    """
    arr = np.asarray(pcm_16k, dtype=np.float32)
    if arr.size == 0:
        return arr
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 0.0005 or rms >= float(low_rms_threshold):
        return arr

    gain = min(float(max_gain), float(target_rms) / rms)
    if gain <= 1.0:
        return arr

    boosted = (arr * np.float32(gain)).astype(np.float32, copy=False)
    peak = float(np.max(np.abs(boosted)))
    ceil = max(0.1, float(peak_limit))
    if peak > ceil:
        # Smooth soft limiter keeps transient peaks strictly <= peak_limit without harsh clipping
        boosted = (np.float32(ceil) * np.tanh(boosted / np.float32(ceil))).astype(np.float32, copy=False)
    return np.ascontiguousarray(boosted, dtype=np.float32)


_NARROWBAND_NFFT = 512
_NARROWBAND_HANN = np.hanning(_NARROWBAND_NFFT).astype(np.float32)
_NARROWBAND_MAX_FRAMES = 64


def is_narrowband_phone_audio(
    audio: np.ndarray,
    sample_rate: int = 16000,
    *,
    high_band_ratio_threshold: float = 3e-5,
    min_rms: float = 0.003,
    min_samples: int = 1600,
) -> bool:
    """Detect narrowband 8 kHz telephony audio (<3.4 kHz brick-wall rolloff) in <0.5ms using pure NumPy.

    Compares averaged Hann-windowed spectral power in HighBand (3.8–7.8 kHz) against LowBand
    (0.1–3.4 kHz). Real 8 kHz narrowband calls exhibit ratios <1e-6 (<-60 dB), whereas wideband
    16 kHz studio/video/mic speech consistently exceeds 1.4e-4 (>-38.5 dB).
    Returns False on silence/near-zero clips (rms < min_rms) or very short clips.
    """
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    arr = np.reshape(arr, (-1,))
    if arr.size < int(min_samples):
        return False
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32, copy=False)

    # Remove DC offset so microphone DC bias / constant signals don't leak Hann sidelobes into 100-3400 Hz
    arr = arr - np.float32(np.mean(arr))
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms < float(min_rms):
        return False

    sr = int(sample_rate)
    if sr <= 0:
        return False
    if sr < 10000:
        return True

    n_frames = arr.size // _NARROWBAND_NFFT
    if n_frames <= 0:
        return False
    frames = arr[: n_frames * _NARROWBAND_NFFT].reshape(n_frames, _NARROWBAND_NFFT)
    if n_frames > _NARROWBAND_MAX_FRAMES:
        idx = np.linspace(0, n_frames - 1, _NARROWBAND_MAX_FRAMES, dtype=np.intp)
        frames = frames[idx]

    windowed = frames * _NARROWBAND_HANN[None, :]
    psd = np.sum(np.abs(np.fft.rfft(windowed, axis=1)) ** 2, axis=0)
    freqs = np.fft.rfftfreq(_NARROWBAND_NFFT, d=1.0 / float(sr))

    low_energy = float(np.sum(psd[(freqs >= 100.0) & (freqs <= 3400.0)]))
    if low_energy <= 1e-12:
        return False
    high_energy = float(np.sum(psd[(freqs >= 3800.0) & (freqs <= 7800.0)]))
    return (high_energy / low_energy) < float(high_band_ratio_threshold)


def _normalize_preset(preset: str | None) -> str:
    key = (preset or "auto_adaptive").strip().lower()
    if key in VAD_PRESETS:
        return key
    return "auto_adaptive"


def _get_profile_field(profile: Any, *names: str, default: Any = None) -> Any:
    if profile is None:
        return default
    if isinstance(profile, dict):
        for name in names:
            if name in profile and profile[name] is not None:
                return profile[name]
        return default
    for name in names:
        val = getattr(profile, name, None)
        if val is not None:
            return val
    return default


def _find_silero_onnx_path() -> Path:
    """Locate silero_vad.onnx without importing silero_vad (avoiding torch import)."""
    candidates: list[Path] = []
    app_dir = get_app_root()
    candidates.append(app_dir / "assets" / "silero_vad.onnx")
    candidates.append(app_dir / "_internal" / "silero_vad" / "data" / "silero_vad.onnx")

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp = Path(meipass)
        candidates.append(mp / "assets" / "silero_vad.onnx")
        candidates.append(mp / "silero_vad" / "data" / "silero_vad.onnx")

    spec = importlib.util.find_spec("silero_vad")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / "data" / "silero_vad.onnx")

    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        "Unable to locate silero_vad.onnx in app assets, _internal, or silero_vad package data."
    )


class _PureOnnxSileroVAD:
    """Pure NumPy + ONNX Runtime Silero VAD inference wrapper (zero torch dependency)."""

    def __init__(self, onnx_path: Path | str):
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(onnx_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self.sample_rates = (8000, 16000)
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((0,), dtype=np.float32)
        self._last_sr = 0
        self._last_batch_size = 0
        self.reset_states()

    def reset_states(self, batch_size: int = 1) -> None:
        self._state = np.zeros((2, int(batch_size), 128), dtype=np.float32)
        self._context = np.zeros((0,), dtype=np.float32)
        self._last_sr = 0
        self._last_batch_size = 0

    def _validate_input(self, x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        elif arr.ndim > 2:
            raise ValueError(f"Too many dimensions for input audio chunk {arr.ndim}")

        if sr != 16000 and (sr % 16000 == 0):
            step = sr // 16000
            arr = arr[:, ::step]
            sr = 16000

        if sr not in self.sample_rates:
            raise ValueError(f"Supported sampling rates: {list(self.sample_rates)} (or multiple of 16000)")
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError("audio frame must not be empty")
        if sr / arr.shape[1] > 31.25:
            raise ValueError("Input audio chunk is too short")

        return np.ascontiguousarray(arr, dtype=np.float32), sr

    def __call__(self, x: np.ndarray, sr: int) -> np.ndarray:
        arr, sr = self._validate_input(x, sr)
        num_samples = 512 if sr == 16000 else 256
        if arr.shape[-1] != num_samples:
            raise ValueError(
                f"Provided number of samples is {arr.shape[-1]} "
                "(Supported values: 256 for 8000 sample rate, 512 for 16000)"
            )

        batch_size = arr.shape[0]
        context_size = 64 if sr == 16000 else 32

        if not self._last_batch_size or self._last_sr != sr or self._last_batch_size != batch_size:
            self.reset_states(batch_size)
        if self._context.size == 0:
            self._context = np.zeros((batch_size, context_size), dtype=np.float32)

        x_ctx = np.concatenate((self._context, arr), axis=1)
        ort_inputs = {
            "input": x_ctx,
            "state": self._state,
            "sr": np.array(sr, dtype=np.int64),
        }
        out, state = self.session.run(None, ort_inputs)
        self._state = np.asarray(state, dtype=np.float32)
        self._context = x_ctx[..., -context_size:].copy()
        self._last_sr = sr
        self._last_batch_size = batch_size
        return np.asarray(out, dtype=np.float32)


def _load_silero_onnx_cpu() -> _PureOnnxSileroVAD:
    """Load Silero VAD ONNX model on CPU using pure onnxruntime (no torch)."""
    return _PureOnnxSileroVAD(_find_silero_onnx_path())


class TwoStageSileroVAD:
    """CPU-only two-stage adaptive VAD: fast RMS gate -> dynamic noise-floor + speech-rate Silero ONNX."""

    SAMPLE_RATE: int = 16000
    FRAME_SAMPLES: int = 512
    FRAME_MS: float = 32.0

    def __init__(
        self,
        rms_floor: float = 0.004,
        speech_threshold: float = 0.45,
        neg_threshold: float = 0.30,
        preroll_frames: int = 10,
        min_speech_ms: int = 450,
        hangover_silence_ms: int = 450,
        max_utterance_ms: int = 9000,
        soft_max_utterance_ms: int | None = None,
        dip_silence_ms: int = 160,
        backtrack_window_ms: int = 1500,
        model=None,
        *,
        adaptive: bool = True,
        preset: str = "auto_adaptive",
        sov_clause_guard: bool = False,
        noise_floor_margin: float = 1.6,
        fast_hangover_ms: float | None = None,
        slow_hangover_ms: float | None = None,
        clause_grace_ms: float | None = None,
        vad_profile: Any | None = None,
    ):
        self.rms_floor = float(rms_floor)
        self.speech_threshold = float(speech_threshold)
        self.neg_threshold = float(neg_threshold)
        self.preroll_frames = max(0, int(preroll_frames))
        self.min_speech_ms = float(min_speech_ms)
        self.hangover_silence_ms = float(hangover_silence_ms)
        self.max_utterance_ms = float(max_utterance_ms)

        self._explicit_soft_max = soft_max_utterance_ms is not None
        if soft_max_utterance_ms is None:
            self.soft_max_utterance_ms = min(7500.0, self.max_utterance_ms * 0.83)
        else:
            self.soft_max_utterance_ms = float(soft_max_utterance_ms)
        self.dip_silence_ms = max(64.0, float(dip_silence_ms))
        self.backtrack_window_ms = max(0.0, float(backtrack_window_ms))

        self.adaptive = bool(adaptive)
        self.preset = _normalize_preset(preset)
        self.sov_clause_guard = bool(sov_clause_guard)
        self.noise_floor_margin = max(1.1, float(noise_floor_margin))
        self._fast_hangover_ms = float(fast_hangover_ms) if fast_hangover_ms is not None else 310.0
        self._slow_hangover_ms = float(slow_hangover_ms) if slow_hangover_ms is not None else max(500.0, self.hangover_silence_ms)
        self._explicit_clause_grace = clause_grace_ms is not None
        if clause_grace_ms is not None:
            self.clause_grace_ms = max(0.0, float(clause_grace_ms))
        elif self.sov_clause_guard:
            self.clause_grace_ms = 1200.0
        else:
            self.clause_grace_ms = 0.0

        self._lock = threading.Lock()
        self._model = model if model is not None else _load_silero_onnx_cpu()

        self._preroll: deque[np.ndarray] = deque(maxlen=self.preroll_frames)
        self._remainder = np.zeros(0, dtype=np.float32)

        self._in_speech = False
        self._speech_frames: list[np.ndarray] = []
        self._frame_rms: list[float] = []
        self._frame_prob: list[float] = []
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._trailing_silent_frames = 0
        self._low_rms_streak = 0
        self._idle_silent_frames = 0
        self._peak_rms = 0.0
        self._internal_pause_count = 0
        self._was_in_dip = False
        self._in_clause_grace = False

        # Dynamic noise-floor tracker (rolling non-speech RMS percentile + EMA)
        self._bg_rms_window: deque[float] = deque(maxlen=125)
        self._noise_floor_rms: float = self.rms_floor
        self._noise_update_counter: int = 0

        # Speech-rate cadence tracker across recent utterances
        self._recent_densities: deque[float] = deque(maxlen=6)
        self._recent_durations_ms: deque[float] = deque(maxlen=6)
        self._speech_rate_index: float = 0.45

        if vad_profile is not None:
            self.apply_vad_profile(vad_profile, preset=self.preset)

    @classmethod
    def from_profile(
        cls,
        vad_profile: Any,
        *,
        preset: str = "auto_adaptive",
        model=None,
        **kwargs: Any,
    ) -> "TwoStageSileroVAD":
        """Construct a TwoStageSileroVAD configured from a LanguageVadProfile."""
        return cls(vad_profile=vad_profile, preset=preset, model=model, **kwargs)

    def apply_vad_profile(self, vad_profile: Any, *, preset: str | None = None) -> None:
        """Apply per-language LanguageVadProfile parameters cleanly under lock."""
        with self._lock:
            if preset is not None:
                self.preset = _normalize_preset(preset)
            if vad_profile is None:
                return

            base_hang = _get_profile_field(vad_profile, "base_hangover_ms", "hangover_silence_ms")
            if base_hang is not None:
                self.hangover_silence_ms = max(160.0, float(base_hang))

            fast_hang = _get_profile_field(vad_profile, "fast_hangover_ms")
            if fast_hang is not None:
                self._fast_hangover_ms = max(220.0, float(fast_hang))

            slow_hang = _get_profile_field(vad_profile, "slow_hangover_ms")
            if slow_hang is not None:
                self._slow_hangover_ms = max(self.hangover_silence_ms, float(slow_hang))

            hard_s = _get_profile_field(vad_profile, "hard_max_s")
            hard_ms = _get_profile_field(vad_profile, "max_utterance_ms", "vad_max_utterance_ms")
            if hard_s is not None:
                self.max_utterance_ms = max(2500.0, float(hard_s) * 1000.0)
            elif hard_ms is not None:
                self.max_utterance_ms = max(2500.0, float(hard_ms))

            soft_s = _get_profile_field(vad_profile, "soft_max_s")
            soft_ms = _get_profile_field(vad_profile, "soft_max_utterance_ms")
            if soft_s is not None:
                self.soft_max_utterance_ms = max(2000.0, min(self.max_utterance_ms * 0.92, float(soft_s) * 1000.0))
                self._explicit_soft_max = False
            elif soft_ms is not None:
                self.soft_max_utterance_ms = max(2000.0, min(self.max_utterance_ms * 0.92, float(soft_ms)))
                self._explicit_soft_max = False

            bt_s = _get_profile_field(vad_profile, "backtrack_window_s")
            bt_ms = _get_profile_field(vad_profile, "backtrack_window_ms")
            if bt_s is not None:
                self.backtrack_window_ms = max(500.0, float(bt_s) * 1000.0)
            elif bt_ms is not None:
                self.backtrack_window_ms = max(500.0, float(bt_ms))

            min_sp = _get_profile_field(vad_profile, "min_speech_ms")
            if min_sp is not None:
                self.min_speech_ms = max(128.0, float(min_sp))

            dip_ms = _get_profile_field(vad_profile, "dip_silence_ms")
            if dip_ms is not None:
                self.dip_silence_ms = max(64.0, float(dip_ms))

            sov = _get_profile_field(vad_profile, "sov_clause_guard")
            if sov is not None:
                self.sov_clause_guard = bool(sov)

            nfm = _get_profile_field(vad_profile, "noise_floor_margin")
            if nfm is not None:
                self.noise_floor_margin = max(1.1, float(nfm))

            st = _get_profile_field(vad_profile, "vad_speech_threshold", "speech_threshold")
            if st is not None:
                self.speech_threshold = float(st)

            nt = _get_profile_field(vad_profile, "vad_neg_threshold", "neg_threshold")
            if nt is not None:
                self.neg_threshold = float(nt)

            grace_ms = _get_profile_field(vad_profile, "clause_grace_ms")
            grace_s = _get_profile_field(vad_profile, "clause_grace_s")
            if grace_ms is not None:
                self.clause_grace_ms = max(0.0, float(grace_ms))
            elif grace_s is not None:
                self.clause_grace_ms = max(0.0, float(grace_s) * 1000.0)
            elif not self._explicit_clause_grace:
                # Default +1.2s clause-completion grace window for profile-backed streaming VAD
                self.clause_grace_ms = 1200.0

    @property
    def in_speech(self) -> bool:
        with self._lock:
            return self._in_speech

    @property
    def noise_floor_rms(self) -> float:
        with self._lock:
            return float(self._noise_floor_rms)

    @property
    def telemetry(self) -> dict[str, Any]:
        """Diagnostic snapshot of adaptive VAD thresholds and speech-rate state."""
        with self._lock:
            eff_sp, eff_neg = self._effective_thresholds_locked()
            return {
                "preset": self.preset,
                "adaptive": self.adaptive,
                "sov_clause_guard": self.sov_clause_guard,
                "noise_floor_rms": round(self._noise_floor_rms, 6),
                "speech_rate_index": round(self._speech_rate_index, 3),
                "effective_speech_threshold": round(eff_sp, 3),
                "effective_neg_threshold": round(eff_neg, 3),
                "effective_hangover_ms": round(self._effective_hangover_ms_locked(), 1),
                "effective_soft_max_ms": round(self._effective_soft_max_ms_locked(), 1),
                "effective_backtrack_ms": round(self._effective_backtrack_ms_locked(), 1),
            }

    def reset(self) -> None:
        with self._lock:
            self._preroll.clear()
            self._remainder = np.zeros(0, dtype=np.float32)
            self._clear_speech_locked()
            self._idle_silent_frames = 0
            self._bg_rms_window.clear()
            self._noise_floor_rms = self.rms_floor
            self._noise_update_counter = 0
            self._recent_densities.clear()
            self._recent_durations_ms.clear()
            self._speech_rate_index = 0.45
            self._reset_model_states_locked()

    def _reset_model_states_locked(self) -> None:
        if hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def _clear_speech_locked(self) -> None:
        self._in_speech = False
        self._speech_frames.clear()
        self._frame_rms.clear()
        self._frame_prob.clear()
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._trailing_silent_frames = 0
        self._low_rms_streak = 0
        self._peak_rms = 0.0
        self._internal_pause_count = 0
        self._was_in_dip = False
        self._in_clause_grace = False

    def _infer_prob_locked(self, frame: np.ndarray) -> float:
        arr = np.asarray(frame, dtype=np.float32)
        prob = self._model(arr, self.SAMPLE_RATE)
        return float(prob.item() if hasattr(prob, "item") else prob)

    def _update_noise_floor_locked(self, rms: float) -> None:
        if not self.adaptive:
            return
        self._bg_rms_window.append(float(rms))
        self._noise_update_counter += 1
        if len(self._bg_rms_window) >= 8 and (self._noise_update_counter % 4 == 0 or len(self._bg_rms_window) == 8):
            # 25th percentile tracks steady BGM/room noise bed without being pulled up by speech peaks
            p25 = float(np.percentile(np.fromiter(self._bg_rms_window, dtype=np.float32), 25))
            target = max(self.rms_floor, min(0.08, p25))
            alpha = 0.22 if target < self._noise_floor_rms else 0.14
            self._noise_floor_rms = (1.0 - alpha) * self._noise_floor_rms + alpha * target

    def _effective_thresholds_locked(self) -> tuple[float, float]:
        """Adapt Silero onset/offset hysteresis slightly when loud BGM/noise is present."""
        if not self.adaptive:
            return self.speech_threshold, self.neg_threshold
        ratio = self._noise_floor_rms / max(self.rms_floor, 1e-6)
        if ratio <= 2.2:
            return self.speech_threshold, self.neg_threshold
        # Smooth ramp up in loud BGM (e.g. ratio 3..10) so BGM melody doesn't trap VAD forever
        bump = min(0.12, 0.022 * (ratio - 2.2))
        eff_sp = min(0.64, self.speech_threshold + bump)
        eff_neg = min(0.44, self.neg_threshold + bump * 0.75)
        return eff_sp, eff_neg

    def _compute_speech_rate_index_locked(self) -> float:
        """Estimate live speech pace in [0.0=slow conversational, 1.0=fast continuous narration]."""
        cur_frames = len(self._speech_frames)
        cur_total_ms = cur_frames * self.FRAME_MS
        if cur_frames >= 16:
            cur_density = min(1.0, self._voiced_ms / max(self.FRAME_MS, cur_total_ms))
            # Long utterances with very few internal pauses indicate fast continuous narration
            dur_factor = min(1.0, max(0.0, (cur_total_ms - 1800.0) / 3600.0))
            pause_penalty = min(0.35, 0.10 * self._internal_pause_count)
            cur_idx = max(0.0, min(1.0, 0.65 * max(0.0, (cur_density - 0.50) / 0.45) + 0.35 * dur_factor - pause_penalty))
        else:
            cur_idx = self._speech_rate_index

        if self._recent_densities:
            hist_density = sum(self._recent_densities) / float(len(self._recent_densities))
            hist_dur = sum(self._recent_durations_ms) / float(len(self._recent_durations_ms))
            hist_idx = max(
                0.0,
                min(
                    1.0,
                    0.65 * max(0.0, (hist_density - 0.50) / 0.45)
                    + 0.35 * min(1.0, max(0.0, (hist_dur - 2200.0) / 4000.0)),
                ),
            )
            return 0.60 * cur_idx + 0.40 * hist_idx if cur_frames >= 16 else hist_idx
        return cur_idx

    def _effective_hangover_ms_locked(self) -> float:
        p_cfg = VAD_PRESETS[self.preset]
        if not self.adaptive:
            return self.hangover_silence_ms

        if self.preset == "slow_call":
            base = max(self.hangover_silence_ms * p_cfg.hangover_scale, p_cfg.min_hangover_ms)
            return min(p_cfg.max_hangover_ms, base + (40.0 if self.sov_clause_guard else 0.0))

        rate = self._compute_speech_rate_index_locked()
        self._speech_rate_index = rate

        # Interpolate smoothly between slow conversational hangover and fast narration hangover
        fast_h = max(p_cfg.min_hangover_ms, min(self._fast_hangover_ms, 340.0))
        slow_h = min(p_cfg.max_hangover_ms, max(self._slow_hangover_ms, self.hangover_silence_ms))
        if self.preset == "fast_video":
            hang = fast_h + (1.0 - rate) * (p_cfg.max_hangover_ms - fast_h)
        else:
            # auto_adaptive: fast continuous speech -> ~288-340ms; slow calls -> ~450-550ms
            hang = slow_h - rate * (slow_h - fast_h)

        # SOV languages (my/ja/ko): guard short utterances (<1.4s) against chopping before clause-final verb,
        # while allowing fast continuous narration (rate >= 0.58) to honor genuine 288ms sentence pauses
        # instead of gluing two sentences together and slicing mid-word later.
        if rate >= 0.58:
            fast_floor = max(256.0, min(self._fast_hangover_ms, 320.0))
            if self.sov_clause_guard:
                cur_ms = len(self._speech_frames) * self.FRAME_MS
                if cur_ms < 1400.0:
                    return max(fast_floor, 384.0)
                return max(fast_floor, 288.0)
            return fast_floor

        if self.sov_clause_guard:
            hang = max(hang, min(self.hangover_silence_ms, 352.0))
            if len(self._speech_frames) * self.FRAME_MS < 2400.0:
                hang = max(hang, min(slow_h, self.hangover_silence_ms * 0.92))

        return max(p_cfg.min_hangover_ms, min(p_cfg.max_hangover_ms, hang))

    def _effective_soft_max_ms_locked(self) -> float:
        if not self.adaptive or self._explicit_soft_max:
            return self.soft_max_utterance_ms

        p_cfg = VAD_PRESETS[self.preset]
        if self.preset == "fast_video":
            return min(self.max_utterance_ms * 0.85, p_cfg.soft_max_ms)
        if self.preset == "slow_call":
            return min(self.max_utterance_ms * 0.88, max(self.soft_max_utterance_ms, p_cfg.soft_max_ms))

        # auto_adaptive: respect relaxed per-language soft_max_s (~9.0s) so complex long clauses
        # finish naturally without premature mid-clause cuts, while preserving fast_video & legacy caps.
        rate = self._speech_rate_index
        profile_soft = self.soft_max_utterance_ms
        slow_soft = min(self.max_utterance_ms * 0.85, max(7500.0, profile_soft))
        base_fast = 5800.0 if not self.sov_clause_guard else 6100.0
        fast_soft = min(slow_soft, max(base_fast, profile_soft * 0.88))
        soft = slow_soft - rate * max(0.0, slow_soft - fast_soft)
        return max(4800.0, min(self.max_utterance_ms * 0.88, soft))

    def _effective_backtrack_ms_locked(self) -> float:
        if not self.adaptive:
            return self.backtrack_window_ms
        p_cfg = VAD_PRESETS[self.preset]
        if self.preset == "fast_video" or self._speech_rate_index >= 0.60:
            return max(self.backtrack_window_ms, min(2500.0, p_cfg.backtrack_window_ms))
        return max(self.backtrack_window_ms, 1800.0)

    def _effective_dip_ms_locked(self) -> float:
        if not self.adaptive:
            return self.dip_silence_ms
        p_cfg = VAD_PRESETS[self.preset]
        dip = min(self.dip_silence_ms, p_cfg.dip_silence_ms) if self.preset == "fast_video" else self.dip_silence_ms
        if self.sov_clause_guard:
            dip = max(dip, 160.0)
        return dip

    def _finalize_segment_locked(
        self,
        trim_hangover: bool = True,
        cut_idx: int | None = None,
        carry_over: bool = False,
    ) -> SpeechSegment | None:
        if not self._speech_frames:
            self._clear_speech_locked()
            return None

        n_total = len(self._speech_frames)
        split_at = n_total if cut_idx is None else max(1, min(n_total, int(cut_idx)))
        frames = self._speech_frames[:split_at]
        rem_frames = self._speech_frames[split_at:] if carry_over else []
        rem_rms = self._frame_rms[split_at:] if carry_over else []
        rem_prob = self._frame_prob[split_at:] if carry_over else []

        if trim_hangover and not carry_over and self._trailing_silent_frames > 5:
            # Retain 5 trailing frames (160 ms) as natural acoustic release tail
            keep = len(frames) - (self._trailing_silent_frames - 5)
            if keep > 0:
                frames = frames[:keep]

        voiced_ok = self._voiced_ms >= self.min_speech_ms
        peak_rms = self._peak_rms

        segment: SpeechSegment | None = None
        if voiced_ok and frames:
            pcm = np.concatenate(frames).astype(np.float32, copy=False)
            dur_ms = (len(pcm) / float(self.SAMPLE_RATE)) * 1000.0
            segment = SpeechSegment(
                pcm_16k=pcm,
                duration_ms=dur_ms,
                peak_rms=peak_rms,
                timestamp=time.time(),
            )
            # Record utterance cadence statistics for adaptive pacing
            density = min(1.0, self._voiced_ms / max(self.FRAME_MS, n_total * self.FRAME_MS))
            self._recent_densities.append(density)
            self._recent_durations_ms.append(dur_ms)

        if carry_over and rem_frames:
            # Keep 5 frames (160 ms) acoustic onset overlap so no soft initial consonant is clipped on forced split
            ov = min(5, len(frames))
            self._speech_frames = frames[-ov:] + rem_frames
            self._frame_rms = self._frame_rms[split_at - ov : split_at] + rem_rms
            self._frame_prob = self._frame_prob[split_at - ov : split_at] + rem_prob
            self._in_speech = True
            _eff_sp, eff_neg = self._effective_thresholds_locked()
            self._voiced_ms = sum(self.FRAME_MS for p in self._frame_prob if p >= eff_neg)
            self._silence_ms = 0.0
            self._trailing_silent_frames = 0
            self._low_rms_streak = 0
            self._internal_pause_count = 0
            self._was_in_dip = False
            self._in_clause_grace = False
            self._peak_rms = max(self._frame_rms) if self._frame_rms else 0.0
        else:
            self._clear_speech_locked()
            self._reset_model_states_locked()

        return segment

    def _find_energy_valley_locked(self, backtrack_ms: float | None = None) -> int:
        """Backtrack over trailing window using multiplicative 5-frame prob*RMS valley scoring."""
        n = len(self._speech_frames)
        bt_ms = self._effective_backtrack_ms_locked() if backtrack_ms is None else float(backtrack_ms)
        if bt_ms <= 0 or n < 16:
            return n
        back_n = max(6, int(bt_ms / self.FRAME_MS))
        min_keep = max(int(self.min_speech_ms / self.FRAME_MS) + 4, n - back_n)
        if min_keep >= n - 2:
            return n

        # Subtract tracked BGM noise floor so music-floor valleys stand out clearly
        floor_base = self._noise_floor_rms * 0.85 if self.adaptive else 0.0
        excess_denom = max(1e-6, self._peak_rms - floor_base)

        best_idx = n
        best_score = float("inf")
        max_score = 0.0
        for k in range(min_keep, n - 2):
            # 5-frame (160ms) centered window favors real breath/clause pauses over brief stop consonants
            lo = max(0, k - 2)
            hi = min(n, k + 3)
            w_rms = sum(self._frame_rms[lo:hi]) / float(hi - lo)
            w_prob = sum(self._frame_prob[lo:hi]) / float(hi - lo)
            rel_rms = max(0.0, w_rms - floor_base) / excess_denom
            score = w_prob * (0.35 + 0.65 * rel_rms) + 0.15 * rel_rms
            if score > max_score:
                max_score = score
            if score < best_score:
                best_score = score
                best_idx = k + 1

        # Only backtrack when a genuine breath/energy valley exists; on flat continuous energy, split at n.
        if max_score <= 0.0 or best_score >= max_score * 0.72:
            return n
        return best_idx

    def _process_frame_locked(self, frame: np.ndarray) -> SpeechSegment | None:
        rms = float(np.sqrt(np.mean(frame * frame)))

        # Stage 1: Fast RMS energy gate (never skips frames >= rms_floor so quiet syllables are preserved)
        if rms < self.rms_floor:
            prob = 0.0
            self._update_noise_floor_locked(rms)
            if not self._in_speech:
                self._idle_silent_frames += 1
                if self._idle_silent_frames == 10:
                    self._reset_model_states_locked()
        else:
            self._idle_silent_frames = 0
            # Stage 2: Silero ONNX inference on CPU
            prob = self._infer_prob_locked(frame)

        eff_speech_th, eff_neg_th = self._effective_thresholds_locked()

        if not self._in_speech:
            if prob < eff_neg_th:
                self._update_noise_floor_locked(rms)
            # In loud BGM, also require minimal acoustic presence above 0.85*noise_floor for onset
            onset_energy_ok = True
            if self.adaptive and self._noise_floor_rms > self.rms_floor * 3.0:
                onset_energy_ok = rms >= self._noise_floor_rms * 0.90
            if prob >= eff_speech_th and onset_energy_ok:
                self._in_speech = True
                pr = list(self._preroll)
                self._speech_frames = pr + [frame]
                self._frame_rms = [float(np.sqrt(np.mean(x * x))) for x in pr] + [rms]
                self._frame_prob = [0.0] * len(pr) + [prob]
                self._preroll.clear()
                self._voiced_ms = self.FRAME_MS
                self._silence_ms = 0.0
                self._trailing_silent_frames = 0
                self._low_rms_streak = 0
                self._internal_pause_count = 0
                self._was_in_dip = False
                self._in_clause_grace = False
                self._peak_rms = max(self._frame_rms)
            else:
                if self.preroll_frames > 0:
                    self._preroll.append(frame)
            return None

        # Currently inside active speech
        self._speech_frames.append(frame)
        self._frame_rms.append(rms)
        self._frame_prob.append(prob)
        if rms > self._peak_rms:
            self._peak_rms = rms

        if prob >= eff_neg_th:
            if self._was_in_dip:
                self._internal_pause_count += 1
                self._was_in_dip = False
            self._voiced_ms += self.FRAME_MS
            self._silence_ms = 0.0
            self._trailing_silent_frames = 0
        else:
            self._silence_ms += self.FRAME_MS
            self._trailing_silent_frames += 1
            if self._silence_ms >= 64.0:
                self._was_in_dip = True
            if prob < eff_neg_th * 0.65:
                self._update_noise_floor_locked(rms)

        # Noise-floor-adjusted low-energy valley detection (works cleanly even over loud BGM!)
        floor_base = self._noise_floor_rms * 0.85 if self.adaptive else 0.0
        excess_rms = max(0.0, rms - floor_base)
        excess_peak = max(1e-6, self._peak_rms - floor_base)
        bgm_valley = (
            self.adaptive
            and self._noise_floor_rms > self.rms_floor * 2.2
            and rms <= self._noise_floor_rms * self.noise_floor_margin
            and prob < eff_speech_th
        )
        if rms < max(self.rms_floor * 1.5, self._peak_rms * 0.22) or excess_rms < excess_peak * 0.22 or bgm_valley:
            self._low_rms_streak += 1
        else:
            self._low_rms_streak = 0

        eff_hangover_ms = self._effective_hangover_ms_locked()
        if self._silence_ms >= eff_hangover_ms:
            return self._finalize_segment_locked(trim_hangover=True)

        total_ms = len(self._speech_frames) * self.FRAME_MS
        eff_soft_max_ms = self._effective_soft_max_ms_locked()
        eff_dip_ms = self._effective_dip_ms_locked()

        if 0 < eff_soft_max_ms <= total_ms < self.max_utterance_ms:
            # Require genuine Silero non-speech dip (never cut mid-word on RMS-only consonant dip while voiced!)
            if self._silence_ms >= eff_dip_ms or (self._silence_ms >= 96.0 and self._low_rms_streak >= 3):
                return self._finalize_segment_locked(trim_hangover=False)

        if total_ms >= self.max_utterance_ms:
            abs_max_ms = self.max_utterance_ms + self.clause_grace_ms
            if self.clause_grace_ms > 0.0 and total_ms < abs_max_ms:
                if not self._in_clause_grace:
                    if prob >= eff_speech_th:
                        # Speaker is actively mid-word at hard_max_s: enter bounded clause-completion grace window
                        self._in_clause_grace = True
                        return None
                else:
                    if self._silence_ms >= 96.0 or prob < eff_neg_th:
                        # First genuine dip inside grace window -> cut cleanly at clause end
                        return self._finalize_segment_locked(trim_hangover=False)
                    return None

            cut_idx = self._find_energy_valley_locked()
            return self._finalize_segment_locked(
                trim_hangover=False,
                cut_idx=cut_idx,
                carry_over=(cut_idx < len(self._speech_frames)),
            )

        return None

    def feed_audio(self, pcm_16k: np.ndarray) -> list[SpeechSegment]:
        """Feed arbitrary-length 16 kHz mono float32 audio and return finalized SpeechSegments."""
        arr = np.asarray(pcm_16k, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
        if arr.size == 0:
            return []
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)

        segments: list[SpeechSegment] = []
        with self._lock:
            buf = np.concatenate((self._remainder, arr)) if self._remainder.size else arr
            n_frames = len(buf) // self.FRAME_SAMPLES
            consumed = n_frames * self.FRAME_SAMPLES
            for idx in range(n_frames):
                start = idx * self.FRAME_SAMPLES
                frame = buf[start : start + self.FRAME_SAMPLES].copy()
                seg = self._process_frame_locked(frame)
                if seg is not None:
                    segments.append(seg)
            self._remainder = buf[consumed:].copy() if consumed < len(buf) else np.zeros(0, dtype=np.float32)
        return segments

    def flush(self) -> SpeechSegment | None:
        """Finalize any in-flight speech segment (used by loopback silence watchdog & stop)."""
        with self._lock:
            if self._remainder.size > 0:
                padded = np.zeros(self.FRAME_SAMPLES, dtype=np.float32)
                copy_len = min(self._remainder.size, self.FRAME_SAMPLES)
                padded[:copy_len] = self._remainder[:copy_len]
                self._remainder = np.zeros(0, dtype=np.float32)
                seg = self._process_frame_locked(padded)
                if seg is not None:
                    return seg
            if not self._in_speech:
                self._preroll.clear()
                return None
            return self._finalize_segment_locked(trim_hangover=True)
