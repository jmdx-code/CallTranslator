"""Pure ONNX Runtime Myanmar Conformer CTC ASR engine (zero torch/torchaudio dependency)."""

from __future__ import annotations

import gc
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ..core.config import get_app_root
from ..core.model_paths import resolve_model_path
from ..text.burmese_numbers import merge_burmese_syllables

BLANK_ID = 0
UNK_ID = 1
_N_MELS = 80
_N_FFT = 400
_HOP_LENGTH = 160


@dataclass(slots=True)
class MyanmarASRResult:
    """Structured Myanmar ASR inference result."""

    raw_syllables: str
    merged_text: str
    latency_ms: float
    audio_duration_s: float = 0.0


def _prepare_pcm_16k(pcm_16k: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm_16k, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    arr = np.reshape(arr, (-1,))
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


def resolve_myanmar_asr_onnx_dir(model_dir: Path | str | None = None) -> Path:
    """Locate exported ONNX Myanmar ASR artifacts without requiring torch."""
    if model_dir is not None:
        return Path(model_dir)
    try:
        return resolve_model_path("myanmar_asr_onnx")
    except (KeyError, FileNotFoundError):
        pass

    app_root = get_app_root()
    candidates = [
        app_root / "models" / "myanmar_asr_onnx",
        app_root / "bench" / "models" / "myanmar_asr_onnx",
    ]
    if len(app_root.parents) >= 2:
        candidates.append(app_root.parents[1] / "bench" / "models" / "myanmar_asr_onnx")
    for cand in candidates:
        if (cand / "myanmar_asr_ctc.onnx").is_file():
            return cand

    raise FileNotFoundError(
        "Required ONNX Myanmar ASR artifacts ('myanmar_asr_ctc.onnx') not found."
    )


class MyanmarASROnnxEngine:
    """Pure ONNX Runtime + NumPy Myanmar Conformer CTC ASR engine."""

    SAMPLE_RATE = 16000
    MIN_PAD_SAMPLES = 8000
    MIN_VALID_SAMPLES = 1600
    SILENCE_RMS_FLOOR = 1e-5

    def __init__(self, model_dir: Path | str | None = None, device: str = "cuda"):
        self.model_dir = resolve_myanmar_asr_onnx_dir(model_dir)
        requested_device = str(device).lower()
        self._lock = threading.Lock()
        self._closed = False

        vocab_path = self.model_dir / "vocab.json"
        cmvn_path = self.model_dir / "cmvn.json"
        mel_fb_path = self.model_dir / "mel_fb.npy"
        hann_win_path = self.model_dir / "hann_win.npy"
        onnx_path = self.model_dir / "myanmar_asr_ctc.onnx"

        with vocab_path.open("r", encoding="utf-8") as f:
            self.token2id: dict[str, int] = json.load(f)
        self.id2token: dict[int, str] = {int(v): str(k) for k, v in self.token2id.items()}
        self.vocab_size = len(self.token2id)

        with cmvn_path.open("r", encoding="utf-8") as f:
            cmvn = json.load(f)
        self.cmvn_mean: np.ndarray | None = np.asarray(cmvn["mean"], dtype=np.float32)
        self.cmvn_std: np.ndarray | None = np.asarray(cmvn["std"], dtype=np.float32)

        self._mel_fb: np.ndarray | None = np.asarray(np.load(mel_fb_path, allow_pickle=False), dtype=np.float32)
        if hann_win_path.is_file():
            self._hann_win: np.ndarray | None = np.asarray(np.load(hann_win_path, allow_pickle=False), dtype=np.float32)
        else:
            n = np.arange(_N_FFT, dtype=np.float32)
            self._hann_win = (0.5 - 0.5 * np.cos(2.0 * np.pi * n / float(_N_FFT))).astype(np.float32)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if requested_device == "cpu":
            # Explicitly bound CPU threads so parallel Dual-ASR (CPU freococo + GPU CrispASR)
            # runs in ~35-45ms with 0 VRAM and zero thread contention.
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = min(4, max(1, os.cpu_count() or 4))

        available = ort.get_available_providers()
        self.session: ort.InferenceSession | None = None
        if requested_device != "cpu" and "CUDAExecutionProvider" in available:
            try:
                self.session = ort.InferenceSession(
                    str(onnx_path),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                    sess_options=opts,
                )
                self.device = "cuda" if "CUDAExecutionProvider" in self.session.get_providers() else "cpu"
            except Exception:
                self.session = None

        if self.session is None:
            self.device = "cpu"
            self.session = ort.InferenceSession(
                str(onnx_path),
                providers=["CPUExecutionProvider"],
                sess_options=opts,
            )

    def extract_log_mel(self, wav: np.ndarray) -> np.ndarray:
        """Compute CMVN-normalized log-mel features matching torchaudio MelSpectrogram."""
        if self._mel_fb is None or self._hann_win is None or self.cmvn_mean is None or self.cmvn_std is None:
            raise RuntimeError("MyanmarASROnnxEngine is closed.")

        pad = _N_FFT // 2
        if len(wav) <= pad:
            wav_padded = np.pad(wav, (pad, pad), mode="edge")
        else:
            wav_padded = np.pad(wav, (pad, pad), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(wav_padded, _N_FFT)[::_HOP_LENGTH]
        windowed = frames * self._hann_win[None, :]
        spec = np.fft.rfft(windowed, n=_N_FFT, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        mel = power @ self._mel_fb
        log_mel = np.log(np.maximum(mel, np.float32(1e-5))).astype(np.float32)
        norm_mel = (log_mel - self.cmvn_mean[None, :]) / (self.cmvn_std[None, :] + np.float32(1e-9))
        return np.ascontiguousarray(norm_mel[None, :, :], dtype=np.float32)

    def infer_logits(self, pcm_16k: np.ndarray) -> tuple[np.ndarray, int]:
        """Run raw CTC forward pass returning (logits [1, T', V], enc_len)."""
        wav = _prepare_pcm_16k(pcm_16k)
        if len(wav) < self.MIN_PAD_SAMPLES:
            wav = np.pad(wav, (0, self.MIN_PAD_SAMPLES - len(wav)), mode="constant")

        with self._lock:
            if self._closed or self.session is None:
                raise RuntimeError("MyanmarASROnnxEngine is closed.")
            xs = self.extract_log_mel(wav)
            ilens = np.array([xs.shape[1]], dtype=np.int64)
            logits, enc_lens = self.session.run(None, {"xs": xs, "ilens": ilens})
        return np.asarray(logits, dtype=np.float32), int(enc_lens[0])

    def transcribe(self, pcm_16k: np.ndarray) -> MyanmarASRResult:
        """Transcribe a 16 kHz mono float32 numpy waveform in memory."""
        t0 = time.perf_counter()

        wav = _prepare_pcm_16k(pcm_16k)
        audio_dur_s = len(wav) / float(self.SAMPLE_RATE)

        if len(wav) < self.MIN_VALID_SAMPLES:
            with self._lock:
                if self._closed or self.session is None:
                    raise RuntimeError("MyanmarASROnnxEngine is closed.")
            return MyanmarASRResult(
                raw_syllables="",
                merged_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        rms = float(np.sqrt(np.mean(wav * wav)))
        if rms < self.SILENCE_RMS_FLOOR:
            with self._lock:
                if self._closed or self.session is None:
                    raise RuntimeError("MyanmarASROnnxEngine is closed.")
            return MyanmarASRResult(
                raw_syllables="",
                merged_text="",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        if len(wav) < self.MIN_PAD_SAMPLES:
            wav = np.pad(wav, (0, self.MIN_PAD_SAMPLES - len(wav)), mode="constant")

        with self._lock:
            if (
                self._closed
                or self.session is None
                or self._mel_fb is None
                or self._hann_win is None
                or self.cmvn_mean is None
                or self.cmvn_std is None
            ):
                raise RuntimeError("MyanmarASROnnxEngine is closed.")
            xs = self.extract_log_mel(wav)
            ilens = np.array([xs.shape[1]], dtype=np.int64)
            logits, enc_lens = self.session.run(None, {"xs": xs, "ilens": ilens})
            best = np.argmax(logits[0, : int(enc_lens[0])], axis=-1).tolist()

        out_ids: list[int] = []
        prev = -1
        for tok_id in best:
            if tok_id != prev and tok_id != BLANK_ID:
                out_ids.append(tok_id)
            prev = tok_id

        tokens = [
            self.id2token[i]
            for i in out_ids
            if i in self.id2token and self.id2token[i] and i != UNK_ID
        ]
        raw_syllables = " ".join(tokens).strip()
        merged_text = merge_burmese_syllables(raw_syllables)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return MyanmarASRResult(
            raw_syllables=raw_syllables,
            merged_text=merged_text,
            latency_ms=latency_ms,
            audio_duration_s=audio_dur_s,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.session = None
            self._mel_fb = None
            self._hann_win = None
            self.cmvn_mean = None
            self.cmvn_std = None
        gc.collect()

    def __enter__(self) -> "MyanmarASROnnxEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
