"""Pure ONNX Runtime MMS-TTS VITS engine (zero PyTorch, zero transformers, 0 VRAM CPU)."""

from __future__ import annotations

import gc
import json
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import soxr

from ..audio.postprocess import apply_soft_limiter, trim_trailing_silence
from ..core.model_paths import resolve_model_path
from ..text.burmese_numbers import normalize_for_mms_tts
from .tts_types import TTSResult

MMS_ONNX_MODEL_KEYS: dict[str, str] = {
    "th": "mms_tts_tha_onnx",
    "ko": "mms_tts_kor_onnx",
    "my": "mms_tts_mya_onnx",
}


def can_use_mms_onnx(lang_code: str, model_dir: Path | str | None = None) -> bool:
    if model_dir is not None:
        d = Path(model_dir)
        return all((d / fn).is_file() for fn in ("model.onnx", "vocab.json", "config.json"))
    key = MMS_ONNX_MODEL_KEYS.get((lang_code or "").strip().lower())
    if not key:
        return False
    try:
        resolve_model_path(key)
        return True
    except Exception:
        return False


class MmsOnnxTtsEngine:
    """Zero-PyTorch, zero-transformers CPU ONNX Runtime MMS-TTS VITS engine."""

    TARGET_SAMPLE_RATE = 24000

    def __init__(
        self,
        lang_code: str = "my",
        *,
        model_dir: Path | str | None = None,
    ):
        self.lang_code = (lang_code or "my").strip().lower()
        key = MMS_ONNX_MODEL_KEYS.get(self.lang_code)
        if model_dir is not None:
            self.model_dir = Path(model_dir)
        elif key is not None:
            self.model_dir = resolve_model_path(key)
        else:
            raise ValueError(f"Unsupported MMS ONNX TTS language: {lang_code!r}")

        self._lock = threading.Lock()
        self._closed = False

        self.vocab: dict[str, int] = json.loads((self.model_dir / "vocab.json").read_text(encoding="utf-8"))
        self.valid_chars: set[str] = set(self.vocab.keys())
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        self.native_sr = int(cfg.get("sampling_rate", 16000))
        self.add_blank = bool(cfg.get("add_blank", True))
        self.normalize = bool(cfg.get("normalize", True))

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess: ort.InferenceSession | None = ort.InferenceSession(
            str(self.model_dir / "model.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _tokenize(self, text: str) -> list[int]:
        raw = unicodedata.normalize("NFC", text or "")
        if self.normalize:
            raw = raw.lower()
        ids: list[int] = []
        if self.add_blank:
            ids.append(0)
        for ch in raw:
            tok = self.vocab.get(ch)
            if tok is not None:
                ids.append(int(tok))
                if self.add_blank:
                    ids.append(0)
        return ids

    def _prepare_text(self, text: str) -> str:
        from ..languages.registry import get_rule_pack

        prepared = get_rule_pack(self.lang_code).prepare_for_tts(text or "")
        if self.lang_code == "my":
            return normalize_for_mms_tts(prepared, self.valid_chars)
        if self.lang_code == "ko":
            from .multilingual_tts import hangul_to_uroman

            prepared = hangul_to_uroman(prepared)
        return "".join(ch for ch in prepared.lower() if ch in self.valid_chars).strip()

    def synthesize(self, text: str, steps: int | None = None) -> TTSResult:
        del steps
        t0 = time.perf_counter()

        cleaned = self._prepare_text(text)
        ids = self._tokenize(cleaned) if cleaned else []
        if not cleaned or len(ids) <= 1:
            with self._lock:
                if self._closed or self._sess is None:
                    raise RuntimeError("MmsOnnxTtsEngine is closed.")
            return TTSResult(
                pcm_24k=np.zeros(0, dtype=np.float32),
                sample_rate=self.TARGET_SAMPLE_RATE,
                tts_input_text="",
                duration_s=0.0,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                backend="mms_onnx",
            )

        arr = np.asarray([ids], dtype=np.int64)
        with self._lock:
            if self._closed or self._sess is None:
                raise RuntimeError("MmsOnnxTtsEngine is closed.")
            wav_native = self._sess.run(None, {"input_ids": arr})[0][0].astype(np.float32)

        if self.native_sr != self.TARGET_SAMPLE_RATE and wav_native.size > 0:
            wav_24k = soxr.resample(wav_native, self.native_sr, self.TARGET_SAMPLE_RATE).astype(np.float32)
        else:
            wav_24k = wav_native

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
            backend="mms_onnx",
        )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._sess = None
        gc.collect()

    def __enter__(self) -> "MmsOnnxTtsEngine":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()
