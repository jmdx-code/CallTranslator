"""Audio DSP utilities (VAD and post-processing)."""

from .vad import gentle_low_rms_gain, is_narrowband_phone_audio

__all__: list[str] = ["gentle_low_rms_gain", "is_narrowband_phone_audio"]
