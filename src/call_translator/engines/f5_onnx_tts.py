"""Pure ONNX Runtime F5-Myanmar-TTS v2 + Vocos 24kHz engine (zero PyTorch/f5_tts/vocos)."""

from __future__ import annotations

import gc
import json
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from ..audio.postprocess import apply_soft_limiter, trim_trailing_silence
from ..core.model_paths import resolve_model_path
from ..text.burmese_numbers import expand_burmese_numbers_and_tags
from .tts_types import TTSResult

_PRONOUNCEABLE_RE = re.compile(r"[\u1000-\u1021\u1023-\u1027\u1029-\u102a\u1040-\u1049A-Za-z0-9]")

_PREDEFINED_EPSS: dict[int, list[int]] = {
    5: [0, 2, 4, 8, 16, 32],
    6: [0, 2, 4, 6, 8, 16, 32],
    7: [0, 2, 4, 6, 8, 16, 24, 32],
    10: [0, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32],
    12: [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32],
    16: [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32],
}


def clean_burmese_text(
    text: str,
    sec_per_syllable: float = 0.28,
    tail_buffer: float = 0.45,
    speed: float = 1.0,
) -> tuple[str, float]:
    """Normalize Burmese orthography and estimate F5 target speech duration in seconds."""
    norm = unicodedata.normalize("NFC", text or "")
    norm = re.sub(r"\s+([\u1004][\u103a][\u1037]?)", r"\1", norm)
    norm = re.sub(r"\s+([\u1000-\u1021][\u103a][\u1037\u1038]?)", r"\1", norm)
    norm = re.sub(r"\s+([\u102b-\u103e])", r"\1", norm)
    norm = re.sub(r"(\u1031)([\u103b\u103c\u103d\u103e]+)", r"\2\1", norm)
    norm = re.sub(r"([၊။])(?=[^\s])", r"\1 ", norm)
    clean = re.sub(r"\s+", " ", norm).strip()
    if not clean or not _PRONOUNCEABLE_RE.search(clean):
        return "", 0.0

    initial_consonants = re.findall(r"[\u1000-\u1021](?!\u103a)|[\u1023-\u1027\u1029-\u102a]", clean)
    if not initial_consonants and not re.search(r"[A-Za-z0-9\u1040-\u1049]", clean):
        return "", 0.0
    syllable_count = max(1, len(initial_consonants))
    eff_speed = max(0.25, float(speed))
    target_sec = round(((syllable_count * sec_per_syllable) / eff_speed) + tail_buffer, 2)
    return clean, target_sec


def _get_epss_sway_timesteps(steps: int, sway_coef: float = -1.0) -> np.ndarray:
    pre = _PREDEFINED_EPSS.get(steps)
    if pre:
        t = (1.0 / 32.0) * np.asarray(pre, dtype=np.float32)
    else:
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    if sway_coef is not None:
        t = t + np.float32(sway_coef) * (np.cos((np.pi / 2.0) * t) - 1.0 + t)
    return t.astype(np.float32)


def _numpy_vocos_istft(
    real: np.ndarray,
    imag: np.ndarray,
    *,
    n_fft: int = 1024,
    hop_length: int = 256,
    padding: str = "center",
) -> np.ndarray:
    """Exact NumPy overlap-add ISTFT matching Vocos (max error ~1e-6 vs PyTorch)."""
    spec = real[0].astype(np.float64) + 1j * imag[0].astype(np.float64)
    n_frames = spec.shape[1]
    win = np.hanning(n_fft + 1)[:-1].astype(np.float64)
    frames = np.fft.irfft(spec, n=n_fft, axis=0) * win[:, None]
    win_sq = win * win

    if padding == "same":
        pad = (n_fft - hop_length) // 2
        out_len = n_frames * hop_length + 2 * pad
    else:
        pad = n_fft // 2
        out_len = (n_frames - 1) * hop_length + n_fft

    output = np.zeros(out_len, dtype=np.float64)
    win_env = np.zeros(out_len, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop_length
        output[s : s + n_fft] += frames[:, i]
        win_env[s : s + n_fft] += win_sq

    valid_out = output[pad : out_len - pad]
    valid_env = win_env[pad : out_len - pad]
    return (valid_out / np.maximum(valid_env, 1e-11)).astype(np.float32)


def _select_ort_providers(device: str) -> tuple[list[str], str]:
    avail = ort.get_available_providers()
    want_gpu = str(device).lower() != "cpu"
    if want_gpu:
        if "DmlExecutionProvider" in avail:
            return ["DmlExecutionProvider", "CPUExecutionProvider"], "dml"
        if "CUDAExecutionProvider" in avail:
            return ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"
    return ["CPUExecutionProvider"], "cpu"


def _load_vocab_map(vocab_path: Path) -> dict[str, int]:
    vocab_map: dict[str, int] = {}
    with vocab_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            token = line[:-1] if line.endswith("\n") else line
            vocab_map[token] = idx
    return vocab_map


def _encode_text_padded(text: str, vocab_map: dict[str, int], seq_len: int) -> np.ndarray:
    """Encode string into (1, seq_len) int64 with F5 +1 shift (0 = pad/filler)."""
    ids = [vocab_map.get(ch, 0) + 1 for ch in text]
    arr = np.zeros((1, seq_len), dtype=np.int64)
    n = min(len(ids), seq_len)
    if n > 0:
        arr[0, :n] = ids[:n]
    return arr


def can_use_f5_onnx(model_dir: Path | str | None = None) -> bool:
    if model_dir is not None:
        d = Path(model_dir)
        return all(
            (d / fn).is_file()
            for fn in ("f5_text_embed.onnx", "f5_dit_step.onnx", "vocos_decode.onnx", "ref_mel.npy", "vocab.txt", "config.json")
        )
    try:
        resolve_model_path("f5_myanmar_onnx")
        return True
    except Exception:
        return False


class F5MyanmarOnnxTtsEngine:
    """Zero-PyTorch pure ONNX Runtime F5-Myanmar-TTS v2 + Vocos 24kHz engine."""

    SAMPLE_RATE = 24000
    HOP_LENGTH = 256

    def __init__(
        self,
        device: str = "cuda",
        steps: int = 16,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        model_dir: Path | str | None = None,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else resolve_model_path("f5_myanmar_onnx")
        self.default_steps = max(4, int(steps))
        self.cfg_strength = float(cfg_strength)
        self.speed = float(speed)
        self._lock = threading.Lock()
        self._closed = False

        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.SAMPLE_RATE = int(cfg.get("sample_rate", 24000))
        self.HOP_LENGTH = int(cfg.get("hop_length", 256))
        self._n_fft = int(cfg.get("n_fft", 1024))
        self._vocos_padding = str(cfg.get("vocos_padding", "center"))
        self._sway_coef = float(cfg.get("sway_sampling_coef", -1.0))
        self.ref_text = str(cfg.get("ref_text", ""))
        self.ref_mel = np.load(str(self.model_dir / "ref_mel.npy"), allow_pickle=False).astype(np.float32)  # (1, ref_len, 100)
        self.ref_len = int(self.ref_mel.shape[1])
        self.n_mels = int(self.ref_mel.shape[2])
        self.vocab_map = _load_vocab_map(self.model_dir / "vocab.txt")

        providers, active_dev = _select_ort_providers(device)
        self.device = active_dev

        # Text embedding & Vocos are fast on CPU (avoids GPU transfer churn); DiT runs on GPU (DML/CUDA)
        cpu_opts = ort.SessionOptions()
        cpu_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._text_sess: ort.InferenceSession | None = ort.InferenceSession(
            str(self.model_dir / "f5_text_embed.onnx"),
            sess_options=cpu_opts,
            providers=["CPUExecutionProvider"],
        )
        self._vocos_sess: ort.InferenceSession | None = ort.InferenceSession(
            str(self.model_dir / "vocos_decode.onnx"),
            sess_options=cpu_opts,
            providers=["CPUExecutionProvider"],
        )

        dit_opts = ort.SessionOptions()
        dit_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        dit_opts.log_severity_level = 3
        if active_dev == "dml":
            dit_opts.enable_mem_pattern = False
            dit_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        self._dit_sess: ort.InferenceSession | None = ort.InferenceSession(
            str(self.model_dir / "f5_dit_step.onnx"),
            sess_options=dit_opts,
            providers=providers,
        )

    def synthesize(self, my_text: str, steps: int | None = None, seed: int | None = None) -> TTSResult:
        t0 = time.perf_counter()
        expanded = expand_burmese_numbers_and_tags(my_text)
        clean_target, target_sec = clean_burmese_text(expanded, speed=self.speed)

        if not expanded or not _PRONOUNCEABLE_RE.search(expanded) or not clean_target or target_sec <= 0.0:
            with self._lock:
                if self._closed or self._dit_sess is None:
                    raise RuntimeError("F5MyanmarOnnxTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros((0,), dtype=np.float32),
                sample_rate=self.SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="f5_onnx",
            )

        use_steps = self.default_steps if steps is None else max(4, int(steps))
        full_text = f"{self.ref_text} {clean_target}"
        gen_frames = max(1, int(target_sec * self.SAMPLE_RATE / self.HOP_LENGTH))
        raw_total = max(self.ref_len + gen_frames, len(full_text) + 1)
        # Bucket total_frames to multiples of 128 on DirectML so compiled GPU shaders are reused
        if self.device == "dml":
            total_frames = max(640, ((raw_total + 127) // 128) * 128)
        else:
            total_frames = raw_total

        text_padded = _encode_text_padded(full_text, self.vocab_map, total_frames)
        step_cond = np.zeros((1, total_frames, self.n_mels), dtype=np.float32)
        step_cond[:, : self.ref_len, :] = self.ref_mel

        rng = np.random.default_rng(seed)
        x = rng.standard_normal((1, total_frames, self.n_mels)).astype(np.float32)
        timesteps = _get_epss_sway_timesteps(use_steps, self._sway_coef)
        cfg_arr = np.array([self.cfg_strength], dtype=np.float32)

        with self._lock:
            if (
                self._closed
                or self._text_sess is None
                or self._dit_sess is None
                or self._vocos_sess is None
            ):
                raise RuntimeError("F5MyanmarOnnxTtsEngine is closed.")

            # 1. Text embedding (once per utterance)
            text_cond, text_uncond = self._text_sess.run(None, {"text_padded": text_padded})

            # 2. Euler ODE flow-matching loop (steps=16)
            for i in range(use_steps):
                t_cur = np.array([timesteps[i]], dtype=np.float32)
                dt = float(timesteps[i + 1] - timesteps[i])
                vel = self._dit_sess.run(
                    None,
                    {
                        "x": x,
                        "step_cond": step_cond,
                        "text_cond": text_cond,
                        "text_uncond": text_uncond,
                        "time_step": t_cur,
                        "cfg_strength": cfg_arr,
                    },
                )[0]
                x = x + vel * dt

            # 3. Slice only the requested generated mel frames & decode via Vocos ONNX + exact NumPy ISTFT
            gen_end = min(total_frames, self.ref_len + gen_frames + 16)
            gen_mel = np.transpose(x[:, self.ref_len : gen_end, :], (0, 2, 1)).astype(np.float32)
            stft_real, stft_imag = self._vocos_sess.run(None, {"mel": gen_mel})

        pcm = _numpy_vocos_istft(
            stft_real,
            stft_imag,
            n_fft=self._n_fft,
            hop_length=self.HOP_LENGTH,
            padding=self._vocos_padding,
        )
        pcm = trim_trailing_silence(pcm, self.SAMPLE_RATE)
        pcm = apply_soft_limiter(pcm)
        duration_s = float(len(pcm)) / float(self.SAMPLE_RATE)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TTSResult(
            pcm_24k=np.ascontiguousarray(pcm, dtype=np.float32),
            sample_rate=self.SAMPLE_RATE,
            tts_input_text=clean_target,
            duration_s=duration_s,
            latency_ms=latency_ms,
            backend="f5_onnx",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._text_sess = None
            self._dit_sess = None
            self._vocos_sess = None
        gc.collect()

    def __enter__(self) -> "F5MyanmarOnnxTtsEngine":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
