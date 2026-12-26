"""Myanmar TTS engines: offline F5-Myanmar-TTS v2 (CUDA) and facebook/mms-tts-mya (CPU fallback)."""

from __future__ import annotations

import gc
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

from ..audio.postprocess import apply_soft_limiter, trim_trailing_silence
from ..core.compliance import install_f5_stubs
from ..core.model_paths import resolve_model_path
from ..text.burmese_numbers import expand_burmese_numbers_and_tags, normalize_for_mms_tts

# Must execute BEFORE importing f5_tts so zero Chinese libs or plotting/pydub bloat load
install_f5_stubs()

from f5_tts.infer.utils_infer import load_model as _f5_load_model  # noqa: E402
from f5_tts.infer.utils_infer import load_vocoder as _f5_load_vocoder  # noqa: E402
from f5_tts.model import DiT  # noqa: E402

DEFAULT_F5_REF_TEXT = "အပြင် မသွားရလို့ စိတ်ညစ်နေပါတယ် မိုးတွေ တအား ရွာနေပါတယ်"
_F5_DIT_CFG = dict(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512, conv_layers=4)
_PRONOUNCEABLE_RE = re.compile(r"[\u1000-\u1021\u1023-\u1027\u1029-\u102a\u1040-\u1049A-Za-z0-9]")


@dataclass(slots=True)
class TTSResult:
    """Structured Myanmar TTS synthesis output (always 24 kHz mono float32)."""

    pcm_24k: np.ndarray
    sample_rate: int
    tts_input_text: str
    duration_s: float
    latency_ms: float
    backend: str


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


def _load_and_prepare_ref_audio(ref_audio_path: Path, target_sr: int = 24000) -> np.ndarray:
    data, sr = sf.read(str(ref_audio_path), dtype="float32", always_2d=False)
    wav = np.asarray(data, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav = np.reshape(wav, (-1,))
    if int(sr) != target_sr:
        wav = soxr.resample(wav, int(sr), target_sr).astype(np.float32)

    amp = np.abs(wav)
    max_amp = float(np.max(amp)) if amp.size else 0.0
    if max_amp > 0.0:
        th = (10.0 ** (-35.0 / 20.0)) * max_amp
        non_silent = np.where(amp > th)[0]
        if non_silent.size > 0:
            margin = int(target_sr * 0.05)
            start = max(0, int(non_silent[0]) - margin)
            end = min(len(wav), int(non_silent[-1]) + margin)
            wav = wav[start:end]
    return np.ascontiguousarray(wav, dtype=np.float32)


class F5MyanmarTtsEngine:
    """100% offline local F5-Myanmar-TTS v2 engine with pre-cached reference mel tensor."""

    SAMPLE_RATE = 24000
    HOP_LENGTH = 256

    def __init__(
        self,
        device: str = "cuda",
        steps: int = 16,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        model_dir: Path | str | None = None,
        vocos_dir: Path | str | None = None,
        ref_text: str = DEFAULT_F5_REF_TEXT,
    ):
        install_f5_stubs()
        requested_device = str(device).lower()
        self.device = "cuda" if (requested_device == "cuda" and torch.cuda.is_available()) else "cpu"
        self.default_steps = max(4, int(steps))
        self.cfg_strength = float(cfg_strength)
        self.speed = float(speed)
        self.ref_text = ref_text
        self._lock = threading.Lock()
        self._closed = False

        self.model_dir = Path(model_dir) if model_dir is not None else resolve_model_path("f5_myanmar_tts")
        self.vocos_dir = Path(vocos_dir) if vocos_dir is not None else resolve_model_path("vocos_mel_24khz")

        model_path = self.model_dir / "model.safetensors"
        vocab_path = self.model_dir / "vocab.txt"
        ref_audio_path = self.model_dir / "ref_sample.wav"

        self.model = _f5_load_model(
            DiT,
            _F5_DIT_CFG,
            str(model_path),
            mel_spec_type="vocos",
            vocab_file=str(vocab_path),
            device=self.device,
        )
        self.vocoder = _f5_load_vocoder(
            "vocos",
            is_local=True,
            local_path=str(self.vocos_dir),
            device=self.device,
        )

        # Pre-compute & cache reference conditioning tensor once on target device
        ref_wav = _load_and_prepare_ref_audio(ref_audio_path, target_sr=self.SAMPLE_RATE)
        ref_wav_t = torch.from_numpy(ref_wav).unsqueeze(0).to(self.device)
        self.ref_len = int(ref_wav_t.shape[-1] // self.HOP_LENGTH)
        with torch.inference_mode():
            model_dtype = next(self.model.parameters()).dtype
            self.ref_cond: torch.Tensor | None = (
                self.model.mel_spec(ref_wav_t).permute(0, 2, 1).to(dtype=model_dtype, device=self.device)
            )
        del ref_wav_t

    @torch.inference_mode()
    def synthesize(self, my_text: str, steps: int | None = None) -> TTSResult:
        t0 = time.perf_counter()

        expanded = expand_burmese_numbers_and_tags(my_text)
        clean_target, target_sec = clean_burmese_text(expanded, speed=self.speed)
        if not expanded or not _PRONOUNCEABLE_RE.search(expanded) or not clean_target or target_sec <= 0.0:
            with self._lock:
                if self._closed or self.model is None or self.vocoder is None or self.ref_cond is None:
                    raise RuntimeError("F5MyanmarTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros((0,), dtype=np.float32),
                sample_rate=self.SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="f5",
            )

        use_steps = self.default_steps if steps is None else max(4, int(steps))
        full_text = [f"{self.ref_text} {clean_target}"]
        gen_frames = max(1, int(target_sec * self.SAMPLE_RATE / self.HOP_LENGTH))
        total_frames = self.ref_len + gen_frames

        with self._lock:
            if self._closed or self.model is None or self.vocoder is None or self.ref_cond is None:
                raise RuntimeError("F5MyanmarTtsEngine is closed.")
            generated, _ = self.model.sample(
                cond=self.ref_cond,
                text=full_text,
                duration=total_frames,
                steps=use_steps,
                cfg_strength=self.cfg_strength,
                sway_sampling_coef=-1.0,
            )
            mel = generated.to(torch.float32)[:, self.ref_len :, :].permute(0, 2, 1).to(self.device)
            wav_t = self.vocoder.decode(mel).squeeze()
            pcm = wav_t.detach().cpu().numpy().astype(np.float32, copy=False)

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
            backend="f5",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self.ref_cond = None
            if self.model is not None:
                del self.model
                self.model = None  # type: ignore[assignment]
            if self.vocoder is not None:
                del self.vocoder
                self.vocoder = None  # type: ignore[assignment]
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "F5MyanmarTtsEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class MmsCpuTtsEngine:
    """Zero-VRAM CPU fallback Myanmar TTS engine (facebook/mms-tts-mya, resampled to 24 kHz)."""

    TARGET_SAMPLE_RATE = 24000

    def __init__(self, model_dir: Path | str | None = None):
        from transformers import AutoTokenizer, VitsModel

        self.model_dir = Path(model_dir) if model_dir is not None else resolve_model_path("mms_tts_mya")
        self._lock = threading.Lock()
        self._closed = False

        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model: VitsModel | None = (
            VitsModel.from_pretrained(str(self.model_dir), local_files_only=True).to("cpu").eval()
        )
        self.valid_chars: set[str] = set(self.tokenizer.get_vocab().keys())
        self.native_sr = int(getattr(self.model.config, "sampling_rate", 16000))

    @torch.inference_mode()
    def synthesize(self, my_text: str, steps: int | None = None) -> TTSResult:
        del steps  # unused for VITS
        t0 = time.perf_counter()

        cleaned = normalize_for_mms_tts(my_text, self.valid_chars)
        if not cleaned:
            with self._lock:
                if self._closed or self.model is None or self.tokenizer is None:
                    raise RuntimeError("MmsCpuTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros(0, dtype=np.float32),
                sample_rate=self.TARGET_SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="mms",
            )

        with self._lock:
            if self._closed or self.model is None or self.tokenizer is None:
                raise RuntimeError("MmsCpuTtsEngine is closed.")
            inputs = self.tokenizer(cleaned, return_tensors="pt")
            wav_16k = self.model(**inputs).waveform[0].detach().cpu().numpy().astype(np.float32)

        if self.native_sr != self.TARGET_SAMPLE_RATE:
            wav_24k = soxr.resample(wav_16k, self.native_sr, self.TARGET_SAMPLE_RATE).astype(np.float32)
        else:
            wav_24k = wav_16k

        pcm = trim_trailing_silence(wav_24k, self.TARGET_SAMPLE_RATE)
        pcm = apply_soft_limiter(pcm)
        duration_s = float(len(pcm)) / float(self.TARGET_SAMPLE_RATE)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return TTSResult(
            pcm_24k=np.ascontiguousarray(pcm, dtype=np.float32),
            sample_rate=self.TARGET_SAMPLE_RATE,
            tts_input_text=cleaned,
            duration_s=duration_s,
            latency_ms=latency_ms,
            backend="mms",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self.model is not None:
                del self.model
                self.model = None
            if self.tokenizer is not None:
                del self.tokenizer
                self.tokenizer = None
        gc.collect()

    def __enter__(self) -> "MmsCpuTtsEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()


class MyanmarTTSEngine:
    """Unified Myanmar TTS engine selector ('f5' on CUDA/CPU or 'mms' on CPU)."""

    SAMPLE_RATE = 24000

    def __init__(
        self,
        backend: str = "f5",
        device: str = "cuda",
        steps: int = 16,
        cfg_strength: float = 2.0,
        speed: float = 1.0,
        model_dir: Path | str | None = None,
        vocos_dir: Path | str | None = None,
    ):
        chosen = str(backend).strip().lower()
        if chosen not in ("f5", "mms"):
            raise ValueError(f"Unsupported TTS backend: {backend!r}. Expected 'f5' or 'mms'.")
        self.backend = chosen

        if chosen == "f5":
            self._impl: F5MyanmarTtsEngine | MmsCpuTtsEngine = F5MyanmarTtsEngine(
                device=device,
                steps=steps,
                cfg_strength=cfg_strength,
                speed=speed,
                model_dir=model_dir,
                vocos_dir=vocos_dir,
            )
            self.device = self._impl.device
        else:
            self._impl = MmsCpuTtsEngine(model_dir=model_dir)
            self.device = "cpu"

    def synthesize(self, my_text: str, steps: int | None = None) -> TTSResult:
        return self._impl.synthesize(my_text, steps=steps)

    def close(self) -> None:
        self._impl.close()

    def __enter__(self) -> "MyanmarTTSEngine":
        return self

    def __exit__(self, *_args) -> None:
        self.close()
