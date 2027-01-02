"""Chinese ASR engine (faster-whisper large-v3-turbo / small, direct float32 numpy input)."""

from __future__ import annotations

import base64
import gc
import io
import os
import re
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio.devices import clear_torch_cache_if_loaded, has_gpu_accelerator
from ..core.model_paths import resolve_model_path
from ..core.types import ModelTier
from .llama_runtime import ManagedLlamaServer, resolve_llama_server_path

DEFAULT_CHINESE_INITIAL_PROMPT = (
    "以下是中缅实时通话翻译的普通话口语对话，使用简体中文。"
    "常见词汇：缅甸语、缅文、中文、译文、翻译、表格、本地、声音。"
)
DEFAULT_CHINESE_HOTWORDS = "缅甸语 缅文 中文 译文 翻译 表格 本地 仰光 曼德勒"


@dataclass(slots=True)
class ChineseASRResult:
    """Structured Chinese ASR inference result."""

    text: str
    language: str
    latency_ms: float
    audio_duration_s: float = 0.0


def _resolve_whisper_model_dir(tier_or_model: ModelTier | str) -> tuple[str, Path]:
    if isinstance(tier_or_model, ModelTier):
        if tier_or_model == ModelTier.FLAGSHIP:
            return "turbo", resolve_model_path("faster_whisper_large_v3_turbo")
        return "small", resolve_model_path("faster_whisper_small")

    raw = str(tier_or_model).strip()
    low = raw.lower()
    if low in ("turbo", "large-v3-turbo", "whisper_turbo", "faster_whisper_large_v3_turbo", "flagship"):
        return "turbo", resolve_model_path("faster_whisper_large_v3_turbo")
    if low in ("small", "whisper_small", "faster_whisper_small", "low_vram", "cpu_fallback"):
        return "small", resolve_model_path("faster_whisper_small")

    candidate = Path(raw)
    if candidate.is_dir():
        return candidate.name, candidate
    return low, resolve_model_path(raw)


def _prepare_pcm_16k(pcm_16k: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm_16k, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1) if arr.shape[1] <= 8 else arr.mean(axis=0)
    arr = np.reshape(arr, (-1,))
    if not np.all(np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.ascontiguousarray(arr, dtype=np.float32)


class ChineseASREngine:
    """In-memory Chinese ASR engine using faster-whisper on numpy float32 audio."""

    SAMPLE_RATE = 16000
    MIN_VALID_SAMPLES = 1600
    SILENCE_RMS_FLOOR = 1e-5

    def __init__(
        self,
        tier_or_model: ModelTier | str = "turbo",
        device: str = "cuda",
        initial_prompt: str = DEFAULT_CHINESE_INITIAL_PROMPT,
        hotwords: str = DEFAULT_CHINESE_HOTWORDS,
        beam_size: int = 2,
        cpu_threads: int = 4,
    ):
        from faster_whisper import WhisperModel

        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and has_gpu_accelerator()) else "cpu"
        self.compute_type = "int8_float16" if self.device == "cuda" else "int8"
        self.model_key, self.model_dir = _resolve_whisper_model_dir(tier_or_model)
        self.initial_prompt = initial_prompt
        self.hotwords = (hotwords or "").strip()
        self.beam_size = max(1, int(beam_size))
        self._lock = threading.Lock()
        self._closed = False

        self.model: WhisperModel | None = WhisperModel(
            str(self.model_dir),
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=max(1, int(cpu_threads)),
            local_files_only=True,
        )

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
        language: str = "zh",
    ) -> ChineseASRResult:
        """Transcribe a 16 kHz mono float32 numpy waveform without touching disk."""
        t0 = time.perf_counter()
        lang_code = (language or "zh").strip().lower() or "zh"

        wav = _prepare_pcm_16k(pcm_16k)
        audio_dur_s = len(wav) / float(self.SAMPLE_RATE)

        if len(wav) < self.MIN_VALID_SAMPLES:
            with self._lock:
                if self._closed or self.model is None:
                    raise RuntimeError("ChineseASREngine is closed.")
            return ChineseASRResult(
                text="",
                language=lang_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        rms = float(np.sqrt(np.mean(wav * wav)))
        if rms < self.SILENCE_RMS_FLOOR:
            with self._lock:
                if self._closed or self.model is None:
                    raise RuntimeError("ChineseASREngine is closed.")
            return ChineseASRResult(
                text="",
                language=lang_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        prompt = (self.initial_prompt if initial_prompt is None else initial_prompt) if lang_code == "zh" else initial_prompt
        eff_hotwords = ((self.hotwords if hotwords is None else hotwords).strip() or None) if lang_code == "zh" else ((hotwords or "").strip() or None)
        with self._lock:
            if self._closed or self.model is None:
                raise RuntimeError("ChineseASREngine is closed.")
            segments, info = self.model.transcribe(
                wav,
                language=lang_code,
                initial_prompt=prompt,
                hotwords=eff_hotwords,
                beam_size=self.beam_size,
                vad_filter=False,
                condition_on_previous_text=False,
            )
            text = "".join(seg.text for seg in segments).strip()
            detected_lang = getattr(info, "language", lang_code) or lang_code

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ChineseASRResult(
            text=text,
            language=detected_lang,
            latency_ms=latency_ms,
            audio_duration_s=audio_dur_s,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.model is not None:
                del self.model
                self.model = None
        gc.collect()
        clear_torch_cache_if_loaded()

    def __enter__(self) -> "ChineseASREngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def _pcm_float32_to_wav_bytes(pcm_16k: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode 16 kHz mono float32 numpy waveform to in-memory 16-bit PCM WAV bytes."""
    clipped = np.clip(pcm_16k, -1.0, 1.0)
    pcm_i16 = (clipped * 32767.0).astype("<i2", copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_i16.tobytes())
    return buf.getvalue()


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>.*$", re.DOTALL | re.IGNORECASE)
_QWEN3_LANG_PREFIX_RE = re.compile(
    r"^(?:language|lang)\s+[A-Za-z][A-Za-z_\-\s]{0,24}?(?:\r?\n|:\s*|\s+(?=<asr_text>))",
    re.IGNORECASE,
)
_QWEN3_BARE_LANG_RE = re.compile(r"^(?:language|lang)\s+([A-Za-z][A-Za-z_\-]{0,24})$", re.IGNORECASE)
_KNOWN_QWEN3_BARE_LANGS: frozenset[str] = frozenset(
    {
        "none",
        "unknown",
        "english",
        "chinese",
        "mandarin",
        "cantonese",
        "burmese",
        "myanmar",
        "thai",
        "vietnamese",
        "japanese",
        "korean",
        "indonesian",
        "russian",
        "french",
        "german",
        "spanish",
        "portuguese",
        "italian",
        "arabic",
        "hindi",
        "malay",
        "turkish",
        "dutch",
        "polish",
        "swedish",
        "finnish",
        "czech",
        "danish",
        "persian",
        "greek",
        "hebrew",
        "hungarian",
        "filipino",
        "tagalog",
    }
)
_QWEN3_SPECIAL_END_RE = re.compile(r"(?:</asr_text>|<\|im_end\|>|<\|endoftext\|>)", re.IGNORECASE)


def clean_qwen3_asr_output(raw_text: str) -> str:
    """Clean <think>, <asr_text>, special EOS tokens, and 'language <Name>' prefixes from Qwen3-ASR."""
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    txt = _THINK_BLOCK_RE.sub("", txt).strip()
    txt = _THINK_UNCLOSED_RE.sub("", txt).strip()
    if "<asr_text>" in txt:
        txt = txt.split("<asr_text>", 1)[1].strip()
    txt = _QWEN3_SPECIAL_END_RE.sub("", txt).strip()
    # Strip explicit "language <Name>\n..." or "language <Name>: ..." prefixes
    while True:
        m = _QWEN3_LANG_PREFIX_RE.match(txt)
        if not m:
            break
        txt = txt[m.end() :].lstrip()
    # Strip standalone "language None" / "language <KnownLanguageName>" (never arbitrary phrases)
    bare = _QWEN3_BARE_LANG_RE.match(txt)
    if bare and bare.group(1).strip().lower() in _KNOWN_QWEN3_BARE_LANGS:
        return ""
    if txt.strip().lower() in ("language none", "none"):
        return ""
    return txt.strip()


_QWEN3_LANG_HINT_NAMES: dict[str, str] = {
    "en": "English",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "ko": "Korean",
    "id": "Indonesian",
    "ru": "Russian",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "pt": "Portuguese",
    "it": "Italian",
    "nl": "Dutch",
    "pl": "Polish",
    "cs": "Czech",
    "tr": "Turkish",
    "ar": "Arabic",
    "hi": "Hindi",
    "fa": "Persian",
    "ms": "Malay",
    "tl": "Filipino",
    "fil": "Filipino",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "el": "Greek",
    "hu": "Hungarian",
    "ro": "Romanian",
}


class Qwen3ASREngine:
    """In-memory Chinese ASR engine backed by Qwen3-ASR-0.6B-Q8_0 GGUF via local llama-server.

    Uses ~1.12 GiB Vulkan VRAM, ~400 ms latency, Apache-2.0 open weights, and excels at
    Mandarin homophones, proper nouns, and 22 Chinese dialects/accents.
    """

    SAMPLE_RATE = 16000
    MIN_VALID_SAMPLES = 1600
    SILENCE_RMS_FLOOR = 1e-5

    def __init__(
        self,
        model_dir: Path | str | None = None,
        device: str = "cpu",
        initial_prompt: str = "",
        hotwords: str = "",
        threads: int | None = None,
        warmup: bool = True,
    ):
        self.model_dir = Path(model_dir) if model_dir is not None else resolve_model_path("qwen3_asr_0_6b_gguf")
        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and has_gpu_accelerator()) else "cpu"
        self.initial_prompt = initial_prompt
        self.hotwords = (hotwords or "").strip()
        if threads is not None:
            self.threads = max(1, int(threads))
        elif self.device == "cpu":
            self.threads = min(8, max(4, (os.cpu_count() or 8) // 2))
        else:
            self.threads = 4
        self._lock = threading.Lock()
        self._closed = False

        gguf = self.model_dir / "Qwen3-ASR-0.6B-Q8_0.gguf"
        mmproj = self.model_dir / "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"
        self._server: ManagedLlamaServer | None = ManagedLlamaServer(
            model_path=gguf,
            mmproj_path=mmproj,
            device=self.device,
            n_gpu_layers=0 if self.device == "cpu" else 99,
            ctx_size=2048,
            threads=self.threads,
            parallel=1,
        )
        if warmup:
            self._run_warmup()

    def _run_warmup(self) -> None:
        """Pre-compile Vulkan audio/LLM shaders during load so first live utterance is ~200-400 ms."""
        try:
            silent = np.zeros(int(self.SAMPLE_RATE * 0.4), dtype=np.float32)
            b64 = base64.b64encode(_pcm_float32_to_wav_bytes(silent, self.SAMPLE_RATE)).decode("ascii")
            if self._server is not None:
                self._server.chat_completion(
                    [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}],
                    max_tokens=16,
                    temperature=0.0,
                    timeout_s=30.0,
                )
        except Exception:
            pass

    def transcribe(
        self,
        pcm_16k: np.ndarray,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
        language: str = "zh",
    ) -> ChineseASRResult:
        """Transcribe 16 kHz mono float32 audio via local Qwen3-ASR-0.6B-Q8_0 GGUF."""
        del initial_prompt, hotwords
        t0 = time.perf_counter()
        lang_code = (language or "zh").strip().lower() or "zh"
        wav = _prepare_pcm_16k(pcm_16k)
        audio_dur_s = len(wav) / float(self.SAMPLE_RATE)

        if len(wav) < self.MIN_VALID_SAMPLES:
            with self._lock:
                if self._closed or self._server is None:
                    raise RuntimeError("Qwen3ASREngine is closed.")
            return ChineseASRResult(
                text="",
                language=lang_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        rms = float(np.sqrt(np.mean(wav * wav)))
        if rms < self.SILENCE_RMS_FLOOR:
            with self._lock:
                if self._closed or self._server is None:
                    raise RuntimeError("Qwen3ASREngine is closed.")
            return ChineseASRResult(
                text="",
                language=lang_code,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                audio_duration_s=audio_dur_s,
            )

        b64 = base64.b64encode(_pcm_float32_to_wav_bytes(wav, self.SAMPLE_RATE)).decode("ascii")
        # Audio-only payload works natively for zh (0 regression); explicit language hint improves vi/id accuracy
        content: list[dict[str, object]] = [
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
        ]
        if lang_code != "zh" and lang_code in _QWEN3_LANG_HINT_NAMES:
            content.append({"type": "text", "text": f"language {_QWEN3_LANG_HINT_NAMES[lang_code]}"})
        messages = [
            {
                "role": "user",
                "content": content,
            }
        ]
        with self._lock:
            if self._closed or self._server is None:
                raise RuntimeError("Qwen3ASREngine is closed.")
            raw_txt = self._server.chat_completion(messages, max_tokens=256, temperature=0.0, timeout_s=30.0)

        txt = clean_qwen3_asr_output(raw_txt)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return ChineseASRResult(
            text=txt,
            language=lang_code,
            latency_ms=latency_ms,
            audio_duration_s=audio_dur_s,
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            srv = self._server
            self._server = None
        if srv is not None:
            srv.close()

    def __enter__(self) -> "Qwen3ASREngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


def can_use_qwen3_asr() -> bool:
    """Return True when both llama-server.exe and Qwen3-ASR-0.6B-Q8_0 GGUF are locally ready."""
    try:
        if resolve_llama_server_path() is None:
            return False
        resolve_model_path("qwen3_asr_0_6b_gguf")
        return True
    except Exception:
        return False
