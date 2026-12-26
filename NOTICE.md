# NOTICE — Local Chinese <-> Myanmar Voice Call Translator

**Intended Use:** Personal, free, non-commercial use only.

## Privacy & Local Execution Guarantee
- All speech recognition, translation, and speech synthesis execute **100% locally** on your machine.
- Zero external cloud translation/ASR/TTS APIs are used.
- Active-session bilingual subtitles remain in memory by default (`record_subtitles = False`) unless explicitly enabled and exported by the user.
- Zero Chinese-origin Python libraries, domestic PyPI/Hugging Face mirrors, or telemetry services are used.

## Local Models & Third-Party Component Attributions
Please ensure your usage complies with each upstream model and open-source project license:

1. **Silero VAD** (`snakers4/silero-vad`, MIT License) — CPU ONNX voice activity detection.
2. **Myanmar ASR** (`freococo/myanmar_asr`) — Conformer CTC Myanmar syllable ASR.
3. **Chinese ASR (Flagship)** (`ggml-org/Qwen3-ASR-0.6B-GGUF` / `Qwen/Qwen3-ASR-0.6B`, Apache-2.0 License) — Local GGUF Q8_0 inference via `llama.cpp` (MIT License).
4. **Chinese ASR (Low-VRAM / Fallback)** (`mobiuslabsgmbh/faster-whisper-large-v3-turbo`, `Systran/faster-whisper-small`, MIT / CTranslate2).
5. **Bidirectional Translation (Primary)** (`tencent/Hy-MT2-1.8B-GGUF`, Tencent Hunyuan Community License, personal/non-commercial local inference via `llama.cpp` MIT).
6. **Bidirectional Translation (Fallback)** (`OpenNMT/nllb-200-distilled-1.3B-ct2-int8`, `facebook/nllb-200-distilled-600M`, CC-BY-NC 4.0).
7. **Myanmar TTS (Primary)** (`freococo/F5-Myanmar-TTS` + `SWivid/F5-TTS` + `charactr/vocos-mel-24khz`, MIT / CC-BY-NC where applicable).
8. **Myanmar TTS (CPU Fallback)** (`facebook/mms-tts-mya`, CC-BY-NC 4.0).
9. **Local Inference & Audio/UI Stack**: `llama.cpp` (MIT), `PySide6-Essentials` (LGPLv3), `PyAudioWPatch`, `sounddevice`, `soundfile`, `soxr`, `RapidFuzz`.

## Architecture References
Design patterns synthesized from open-source real-time speech systems:
- `RealtimeSTT` (two-stage RMS + Silero VAD with pre-roll ring buffer)
- `LiveLingo` (bounded queues + persistent audio output stream)
- `TranscribePro` (Windows Endpoint WASAPI Loopback, echo guard, directional glossary)
- `Speech-Translate` (always-on-top translucent subtitle overlay)
- `huggingface/speech-to-speech` (barge-in/interruption & tier management)
