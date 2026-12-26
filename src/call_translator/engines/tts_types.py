"""Shared lightweight TTS result dataclass (zero ML library imports)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class TTSResult:
    """Structured TTS synthesis output (always 24 kHz mono float32)."""

    pcm_24k: np.ndarray
    sample_rate: int
    tts_input_text: str
    duration_s: float
    latency_ms: float
    backend: str
