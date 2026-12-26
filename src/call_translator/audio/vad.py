"""Two-stage RMS + Silero ONNX VAD with 256ms pre-roll ring buffer and streaming feed_audio()."""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..core.config import get_app_root
from ..core.types import SpeechSegment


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
    """CPU-only two-stage VAD: fast float32 RMS gate -> Silero ONNX hysteresis state machine."""

    SAMPLE_RATE: int = 16000
    FRAME_SAMPLES: int = 512
    FRAME_MS: float = 32.0

    def __init__(
        self,
        rms_floor: float = 0.004,
        speech_threshold: float = 0.45,
        neg_threshold: float = 0.30,
        preroll_frames: int = 8,
        min_speech_ms: int = 450,
        hangover_silence_ms: int = 450,
        max_utterance_ms: int = 9000,
        soft_max_utterance_ms: int | None = None,
        dip_silence_ms: int = 160,
        backtrack_window_ms: int = 1500,
        model=None,
    ):
        self.rms_floor = float(rms_floor)
        self.speech_threshold = float(speech_threshold)
        self.neg_threshold = float(neg_threshold)
        self.preroll_frames = max(0, int(preroll_frames))
        self.min_speech_ms = float(min_speech_ms)
        self.hangover_silence_ms = float(hangover_silence_ms)
        self.max_utterance_ms = float(max_utterance_ms)
        if soft_max_utterance_ms is None:
            # Gentle long-utterance guard: never chops normal sentences, only splits continuous
            # monologues past ~83% of max_utterance_ms at natural breath valleys.
            self.soft_max_utterance_ms = min(7500.0, self.max_utterance_ms * 0.83)
        else:
            self.soft_max_utterance_ms = float(soft_max_utterance_ms)
        self.dip_silence_ms = max(64.0, float(dip_silence_ms))
        self.backtrack_window_ms = max(0.0, float(backtrack_window_ms))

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

    @property
    def in_speech(self) -> bool:
        with self._lock:
            return self._in_speech

    def reset(self) -> None:
        with self._lock:
            self._preroll.clear()
            self._remainder = np.zeros(0, dtype=np.float32)
            self._clear_speech_locked()
            self._idle_silent_frames = 0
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

    def _infer_prob_locked(self, frame: np.ndarray) -> float:
        arr = np.asarray(frame, dtype=np.float32)
        prob = self._model(arr, self.SAMPLE_RATE)
        return float(prob.item() if hasattr(prob, "item") else prob)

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

        if trim_hangover and not carry_over and self._trailing_silent_frames > 4:
            # Retain 4 trailing frames (128 ms) as natural acoustic release tail
            keep = len(frames) - (self._trailing_silent_frames - 4)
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

        if carry_over and rem_frames:
            # Keep 2 frames (64 ms) acoustic onset overlap so no initial consonant is clipped
            ov = min(2, len(frames))
            self._speech_frames = frames[-ov:] + rem_frames
            self._frame_rms = self._frame_rms[split_at - ov : split_at] + rem_rms
            self._frame_prob = self._frame_prob[split_at - ov : split_at] + rem_prob
            self._in_speech = True
            self._voiced_ms = sum(self.FRAME_MS for p in self._frame_prob if p >= self.neg_threshold)
            self._silence_ms = 0.0
            self._trailing_silent_frames = 0
            self._low_rms_streak = 0
            self._peak_rms = max(self._frame_rms) if self._frame_rms else 0.0
        else:
            self._clear_speech_locked()
            self._reset_model_states_locked()

        return segment

    def _find_energy_valley_locked(self) -> int:
        """Backtrack over the trailing window to find the lowest RMS/prob breath valley."""
        n = len(self._speech_frames)
        if self.backtrack_window_ms <= 0 or n < 12:
            return n
        back_n = max(4, int(self.backtrack_window_ms / self.FRAME_MS))
        min_keep = max(int(self.min_speech_ms / self.FRAME_MS) + 2, n - back_n)
        if min_keep >= n - 1:
            return n
        best_idx = n
        best_score = float("inf")
        max_score = 0.0
        denom = self._peak_rms + 1e-6
        for k in range(min_keep, n - 1):
            lo = max(0, k - 1)
            hi = min(n, k + 2)
            w_rms = sum(self._frame_rms[lo:hi]) / float(hi - lo)
            w_prob = sum(self._frame_prob[lo:hi]) / float(hi - lo)
            score = (w_rms / denom) + 0.5 * w_prob
            if score > max_score:
                max_score = score
            if score < best_score:
                best_score = score
                best_idx = k + 1
        # Only backtrack when a genuine breath/energy valley exists; on flat continuous energy, split at n.
        if max_score <= 0.0 or best_score >= max_score * 0.85:
            return n
        return best_idx

    def _process_frame_locked(self, frame: np.ndarray) -> SpeechSegment | None:
        rms = float(np.sqrt(np.mean(frame * frame)))

        # Stage 1: Fast RMS energy gate
        if rms < self.rms_floor:
            prob = 0.0
            if not self._in_speech:
                self._idle_silent_frames += 1
                if self._idle_silent_frames == 10:
                    self._reset_model_states_locked()
        else:
            self._idle_silent_frames = 0
            # Stage 2: Silero ONNX inference on CPU
            prob = self._infer_prob_locked(frame)

        if not self._in_speech:
            if prob >= self.speech_threshold:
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

        if prob >= self.neg_threshold:
            self._voiced_ms += self.FRAME_MS
            self._silence_ms = 0.0
            self._trailing_silent_frames = 0
        else:
            self._silence_ms += self.FRAME_MS
            self._trailing_silent_frames += 1

        if rms < max(self.rms_floor * 1.5, self._peak_rms * 0.22):
            self._low_rms_streak += 1
        else:
            self._low_rms_streak = 0

        if self._silence_ms >= self.hangover_silence_ms:
            return self._finalize_segment_locked(trim_hangover=True)

        total_ms = len(self._speech_frames) * self.FRAME_MS
        if 0 < self.soft_max_utterance_ms <= total_ms < self.max_utterance_ms:
            if self._silence_ms >= self.dip_silence_ms or self._low_rms_streak >= 3:
                return self._finalize_segment_locked(trim_hangover=False)

        if total_ms >= self.max_utterance_ms:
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
