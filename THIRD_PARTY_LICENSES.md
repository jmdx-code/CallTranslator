# Third-Party Licenses & Compliance Notice

CallTranslator is built for personal free non-commercial use. The portable binary distribution bundles third-party open-source packages and native runtimes under their respective licenses below.

## Strong Copyleft (GPL-3.0) Runtime Dependencies
The following bundled Python packages are licensed under **GNU GPL v3.0**:

- **`piper-tts`** (GPL-3.0) — local ONNX neural TTS runtime
- **`phonemizer`** (GPL-3.0) — grapheme-to-phoneme frontend
- **`pykakasi`** (GPL-3.0) — Japanese Kana/Romaji conversion
- **`espeak-ng` data/library** via `espeakng-loader` (GPL-3.0) — phoneme synthesis backend

> **Distribution Compliance Note**: When redistributing frozen/portable binaries that bundle GPL-3.0 components, the complete corresponding source code of CallTranslator is publicly available at <https://github.com/jmdx-code/CallTranslator> in accordance with GPL-3.0 obligations.

## Permissive / LGPL Core Dependencies & Native Runtimes
- **`PySide6-Essentials`** — LGPL-3.0
- **`onnxruntime-directml`** — MIT
- **`numpy`** — BSD-3-Clause
- **`sounddevice`** — MIT
- **`soundfile`** (`libsndfile`) — BSD-3-Clause / LGPL-2.1+
- **`soxr`** (`libsoxr`) — LGPL-2.1+
- **`PyAudioWPatch`** — MIT
- **`RapidFuzz`** — MIT
- **`huggingface_hub`** — Apache-2.0
- **`kokoro-onnx`** — MIT
- **`llama.cpp`** (`llama-server.exe`, Vulkan build) — MIT
- **`CrispASR`** (`crispasr.exe`, Vulkan build) — MIT

## Offline AI Models (Downloaded Separately by User)
Model weights are NOT bundled inside the application release archives and are downloaded directly by the user under each upstream model's license (Apache-2.0 / MIT / CC-BY-NC-4.0 / CC-BY-4.0, e.g., Hy-MT3, Qwen3-ASR, OmniASR-CTC-v2, freococo/myanmar_asr, MMS-TTS, Piper voices, Kokoro-82M, F5-Myanmar-TTS).
