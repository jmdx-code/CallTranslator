"""Offline-first local model artifact resolver, downloader, offline importer, and cleanup."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import inspect
import os
import re
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from .compliance import configure_offline_env
from .config import get_app_root, load_config
from .portable import get_cache_dir, get_models_dir, is_strict_portable_mode
from .types import ModelArtifactStatus, ModelTier, UsageScenario, normalize_usage_scenario


class DownloadCancelledError(RuntimeError):
    """Raised when a model download is aborted cleanly via cancel_event."""


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    """Structured live byte-level download progress for UI and batch downloaders."""

    model_key: str
    model_name_zh: str
    file_name: str
    item_index: int
    item_total: int
    downloaded_bytes: int = 0
    total_bytes: int = 0
    speed_bps: float = 0.0
    eta_s: float | None = None
    percent: float = 0.0
    status_zh: str = ""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    key: str
    repo_id: str
    description: str
    required_files: tuple[str, ...]
    required_tiers: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    size_hint_mb: int = 0
    is_custom_repo: bool = False
    hf_subpath: str = ""
    zh_name: str = ""
    direct_archive_url: str = ""
    expected_sha256: str = ""


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="freococo_myanmar_asr",
        repo_id="freococo/myanmar_asr",
        description="Myanmar Conformer CTC ASR",
        required_files=("model.safetensors", "vocab.json", "cmvn.json", "model.py"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("myanmar_asr",),
        size_hint_mb=95,
        zh_name="缅语语音识别 (Conformer CTC)",
    ),
    ModelSpec(
        key="faster_whisper_large_v3_turbo",
        repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        description="Chinese ASR (Flagship large-v3-turbo)",
        required_files=("config.json", "model.bin", "tokenizer.json"),
        required_tiers=(ModelTier.FLAGSHIP.value,),
        aliases=("whisper_turbo", "large-v3-turbo"),
        size_hint_mb=1600,
        zh_name="中文语音识别 (Whisper 备用旗舰版)",
    ),
    ModelSpec(
        key="faster_whisper_small",
        repo_id="Systran/faster-whisper-small",
        description="Chinese ASR (Low-VRAM / CPU small)",
        required_files=("config.json", "model.bin", "tokenizer.json"),
        required_tiers=(ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("whisper_small", "small"),
        size_hint_mb=480,
        zh_name="中文语音识别 (省显存轻量版)",
    ),
    ModelSpec(
        key="nllb_200_1_3b_ct2_int8",
        repo_id="OpenNMT/nllb-200-distilled-1.3B-ct2-int8",
        description="NLLB-200 1.3B CTranslate2 INT8 Translator",
        required_files=("config.json", "model.bin", "shared_vocabulary.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("nllb_ct2",),
        size_hint_mb=1350,
        zh_name="中↔缅翻译备用模型 (NLLB)",
    ),
    ModelSpec(
        key="nllb_200_tokenizer",
        repo_id="facebook/nllb-200-distilled-600M",
        description="NLLB-200 SentencePiece Tokenizer",
        required_files=("sentencepiece.bpe.model", "tokenizer.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("nllb_tokenizer",),
        size_hint_mb=5,
        zh_name="NLLB 翻译分词器",
    ),
    ModelSpec(
        key="f5_myanmar_tts",
        repo_id="freococo/F5-Myanmar-TTS",
        description="F5-Myanmar-TTS v2 (CUDA)",
        required_files=("model.safetensors", "vocab.txt", "ref_sample.wav"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("f5_tts",),
        size_hint_mb=1280,
        zh_name="缅语自然人声发音 (F5-TTS 旗舰版)",
    ),
    ModelSpec(
        key="vocos_mel_24khz",
        repo_id="charactr/vocos-mel-24khz",
        description="Vocos 24kHz Vocoder",
        required_files=("config.yaml", "pytorch_model.bin"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("vocos",),
        size_hint_mb=55,
        zh_name="24kHz 高清人声解码器 (Vocos)",
    ),
    ModelSpec(
        key="qwen3_asr_0_6b_gguf",
        repo_id="ggml-org/Qwen3-ASR-0.6B-GGUF",
        description="Chinese ASR (Flagship Qwen3-ASR-0.6B Q8_0 GGUF)",
        required_files=("Qwen3-ASR-0.6B-Q8_0.gguf", "mmproj-Qwen3-ASR-0.6B-Q8_0.gguf"),
        required_tiers=(ModelTier.FLAGSHIP.value,),
        aliases=("qwen3_asr",),
        size_hint_mb=980,
        zh_name="多语种语音识别主模型 (Qwen3-ASR 0.6B)",
    ),
    ModelSpec(
        key="hy_mt2_1_8b_gguf",
        repo_id="tencent/Hy-MT2-1.8B-GGUF",
        description="Direct ZH<->MY Translator (Hy-MT2-1.8B Q4_K_M GGUF)",
        required_files=("Hy-MT2-1.8B-Q4_K_M.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("hy_mt2",),
        size_hint_mb=1080,
        zh_name="多语种直译主模型 (Hy-MT2 1.8B)",
    ),
    ModelSpec(
        key="mms_tts_mya",
        repo_id="facebook/mms-tts-mya",
        description="MMS-TTS Myanmar (CPU Fallback)",
        required_files=("config.json", "model.safetensors", "vocab.json"),
        required_tiers=(ModelTier.CPU_FALLBACK.value,),
        aliases=("mms_tts",),
        size_hint_mb=140,
        zh_name="缅语 CPU 备用发音模型 (MMS-TTS)",
    ),
)

LEGACY_MODEL_KEYS: tuple[str, ...] = tuple(spec.key for spec in MODEL_SPECS)

_EXTRA_SPEC_LIST: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="myanmar_asr_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="Myanmar Conformer CTC ASR (Pure ONNX)",
        required_files=("myanmar_asr_ctc.onnx", "vocab.json", "cmvn.json", "mel_fb.npy"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("myanmar_conformer_onnx",),
        size_hint_mb=78,
        is_custom_repo=True,
        hf_subpath="asr/myanmar_conformer_onnx",
        zh_name="缅语语音识别 (ONNX 轻量化版)",
    ),
    ModelSpec(
        key="piper_en_us_onnx",
        repo_id="rhasspy/piper-voices",
        description="English US CPU TTS (Piper ONNX)",
        required_files=("en_US-lessac-medium.onnx", "en_US-lessac-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_en",),
        size_hint_mb=65,
        hf_subpath="en/en_US/lessac/medium",
        zh_name="英语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_vi_vn_onnx",
        repo_id="rhasspy/piper-voices",
        description="Vietnamese CPU TTS (Piper ONNX)",
        required_files=("vi_VN-vais1000-medium.onnx", "vi_VN-vais1000-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_vi",),
        size_hint_mb=65,
        hf_subpath="vi/vi_VN/vais1000/medium",
        zh_name="越南语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_id_id_onnx",
        repo_id="rhasspy/piper-voices",
        description="Indonesian CPU TTS (Piper ONNX)",
        required_files=("id_ID-news_tts-medium.onnx", "id_ID-news_tts-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_id",),
        size_hint_mb=65,
        hf_subpath="id/id_ID/news_tts/medium",
        zh_name="印尼语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ru_ru_onnx",
        repo_id="rhasspy/piper-voices",
        description="Russian CPU TTS (Piper ONNX)",
        required_files=("ru_RU-irina-medium.onnx", "ru_RU-irina-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ru",),
        size_hint_mb=65,
        hf_subpath="ru/ru_RU/irina/medium",
        zh_name="俄语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="kokoro_82m_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="Kokoro-82M Multilingual CPU TTS (ONNX)",
        required_files=("kokoro-v1.0.onnx", "voices-v1.0.bin"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("kokoro_onnx",),
        size_hint_mb=340,
        is_custom_repo=True,
        hf_subpath="tts/kokoro_82m_onnx",
        zh_name="中/日自然人声 (Kokoro-82M ONNX 0显存)",
    ),
    ModelSpec(
        key="f5_myanmar_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="F5-Myanmar-TTS v2 + Vocos (Pure ONNX DirectML/CPU)",
        required_files=(
            "f5_text_embed.onnx",
            "f5_dit_step.onnx",
            "vocos_decode.onnx",
            "ref_mel.npy",
            "vocab.txt",
            "config.json",
        ),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("f5_onnx",),
        size_hint_mb=760,
        is_custom_repo=True,
        hf_subpath="tts/f5_myanmar_onnx",
        zh_name="缅语自然人声 (F5-TTS ONNX 零PyTorch)",
    ),
    ModelSpec(
        key="mms_tts_tha_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="MMS-TTS Thai (Pure ONNX CPU)",
        required_files=("model.onnx", "vocab.json", "config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_th_onnx",),
        size_hint_mb=109,
        is_custom_repo=True,
        hf_subpath="tts/mms_tts_tha_onnx",
        zh_name="泰语发音模型 (MMS ONNX 0显存)",
    ),
    ModelSpec(
        key="mms_tts_kor_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="MMS-TTS Korean (Pure ONNX CPU)",
        required_files=("model.onnx", "vocab.json", "config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_ko_onnx",),
        size_hint_mb=109,
        is_custom_repo=True,
        hf_subpath="tts/mms_tts_kor_onnx",
        zh_name="韩语发音模型 (MMS ONNX 0显存)",
    ),
    ModelSpec(
        key="mms_tts_mya_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="MMS-TTS Myanmar (Pure ONNX CPU Fallback)",
        required_files=("model.onnx", "vocab.json", "config.json"),
        required_tiers=(ModelTier.CPU_FALLBACK.value,),
        aliases=("mms_my_onnx",),
        size_hint_mb=109,
        is_custom_repo=True,
        hf_subpath="tts/mms_tts_mya_onnx",
        zh_name="缅语极省 CPU 发音 (MMS ONNX 0显存)",
    ),
    ModelSpec(
        key="mms_tts_tha",
        repo_id="facebook/mms-tts-tha",
        description="MMS-TTS Thai (CPU VITS)",
        required_files=("config.json", "model.safetensors", "vocab.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_th",),
        size_hint_mb=140,
        zh_name="泰语发音模型 (MMS-TTS 0显存)",
    ),
    ModelSpec(
        key="mms_tts_kor",
        repo_id="facebook/mms-tts-kor",
        description="MMS-TTS Korean (CPU VITS)",
        required_files=("config.json", "model.safetensors", "vocab.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_ko",),
        size_hint_mb=140,
        zh_name="韩语发音模型 (MMS-TTS 0显存)",
    ),
    ModelSpec(
        key="mms_tts_eng",
        repo_id="facebook/mms-tts-eng",
        description="MMS-TTS English Fallback (CPU VITS)",
        required_files=("config.json", "model.safetensors", "vocab.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_en",),
        size_hint_mb=140,
        zh_name="英语备用发音模型 (MMS-TTS)",
    ),
    ModelSpec(
        key="mms_tts_vie",
        repo_id="facebook/mms-tts-vie",
        description="MMS-TTS Vietnamese Fallback (CPU VITS)",
        required_files=("config.json", "model.safetensors", "vocab.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_vi",),
        size_hint_mb=140,
        zh_name="越南语备用发音模型 (MMS-TTS)",
    ),
    ModelSpec(
        key="mms_tts_ind",
        repo_id="facebook/mms-tts-ind",
        description="MMS-TTS Indonesian Fallback (CPU VITS)",
        required_files=("config.json", "model.safetensors", "vocab.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_id",),
        size_hint_mb=140,
        zh_name="印尼语备用发音模型 (MMS-TTS)",
    ),
    ModelSpec(
        key="mms_tts_rus",
        repo_id="facebook/mms-tts-rus",
        description="MMS-TTS Russian Fallback (CPU VITS)",
        required_files=("config.json", "model.safetensors", "vocab.json", "tokenizer_config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_ru",),
        size_hint_mb=140,
        zh_name="俄语备用发音模型 (MMS-TTS)",
    ),
    ModelSpec(
        key="hy_mt3_7b_iq3_gguf",
        repo_id="Xylolabs/Hy-MT3-7B-GGUF",
        description="Flagship Direct Multilingual Translator (Hy-MT3-7B IQ3_XXS GGUF)",
        required_files=("Hy-MT3-7B-IQ3_XXS.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("hy_mt3_7b", "hy_mt3_7b_iq3", "hymt3_7b"),
        size_hint_mb=2908,
        zh_name="旗舰多语种翻译模型 (Hy-MT3 7B IQ3_XXS)",
    ),
    ModelSpec(
        key="hy_mt3_1_8b_gguf",
        repo_id="tencent/Hy-MT3-1.8B-GGUF",
        description="Low-VRAM Direct Multilingual Translator (Hy-MT3-1.8B Q8_0 GGUF)",
        required_files=("Hy-MT3-1.8B-Q8_0.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("hy_mt3_1_8b", "hy_mt3_1_8b_q8", "hymt3_1_8b"),
        size_hint_mb=1820,
        zh_name="轻量化多语种翻译模型 (Hy-MT3 1.8B Q8_0)",
    ),
    ModelSpec(
        key="hy_mt2_7b_iq3_gguf",
        repo_id="unsloth/Hy-MT2-7B-GGUF",
        description="Legacy Direct Multilingual Translator (Hy-MT2-7B UD-IQ3_XXS GGUF)",
        required_files=("Hy-MT2-7B-UD-IQ3_XXS.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("hy_mt2_7b", "hy_mt2_7b_iq3", "hymt2_7b"),
        size_hint_mb=2982,
        zh_name="备用多语种翻译模型 (Hy-MT2 7B IQ3_XXS)",
    ),
    ModelSpec(
        key="crispasr_runtime",
        repo_id="CrispStrobe/CrispASR",
        description="CrispASR Vulkan Runtime (Windows x86_64, MIT)",
        required_files=(
            "crispasr.exe",
            "crispasr.dll",
            "ggml.dll",
            "ggml-base.dll",
            "ggml-cpu.dll",
            "ggml-vulkan.dll",
            "whisper.dll",
        ),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("crispasr", "crispasr_vulkan", "crispasr-windows-x86_64-vulkan"),
        size_hint_mb=40,
        zh_name="CrispASR Vulkan 推理引擎 (OmniASR 专用)",
        direct_archive_url="https://github.com/CrispStrobe/CrispASR/releases/download/v0.8.61/crispasr-windows-x86_64-vulkan.zip",
        expected_sha256="528de6bcf1c98691a7c6900ab2599c194725b62613b77429ea534b43b70a8071",
    ),
    ModelSpec(
        key="omniasr_ctc_1b_v2_gguf",
        repo_id="cstr/omniASR-CTC-1B-v2-GGUF",
        description="Fast Multilingual CTC ASR (OmniASR-CTC-1B-v2 Q4_K GGUF)",
        required_files=("omniasr-ctc-1b-v2-q4_k.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("omniasr_ctc_1b", "omniasr_ctc_1b_v2", "omniasr_ctc"),
        size_hint_mb=659,
        zh_name="高速多语种语音识别模型 (OmniASR-CTC 1B)",
    ),
    ModelSpec(
        key="omniasr_llm_1b_gguf",
        repo_id="cstr/omniasr-llm-1b-GGUF",
        description="Legacy Secondary Multilingual ASR (OmniASR-LLM-1B Q4_K GGUF)",
        required_files=("omniasr-llm-1b-q4_k.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value,),
        aliases=("omniasr_1b", "omniasr_llm_1b"),
        size_hint_mb=1375,
        zh_name="备用语音识别模型 (OmniASR-LLM 1B)",
    ),
    ModelSpec(
        key="omniasr_llm_300m_gguf",
        repo_id="cstr/omniasr-llm-300m-v2-GGUF",
        description="Secondary Balanced Multilingual ASR (OmniASR-LLM-300M-v2 Q4_K GGUF)",
        required_files=("omniasr-llm-300m-v2-q4_k.gguf",),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value),
        aliases=("omniasr_300m", "omniasr_llm_300m_v2", "omniasr_llm_300m_v2_gguf"),
        size_hint_mb=1018,
        zh_name="第二路语音识别均衡模型 (OmniASR-LLM 300M)",
    ),
    # ------------------------------------------------------------------
    # Phase 2 Verified Piper ONNX CPU Voices (rhasspy/piper-voices, 0 VRAM)
    # ------------------------------------------------------------------
    ModelSpec(
        key="piper_fr_fr_onnx",
        repo_id="rhasspy/piper-voices",
        description="French CPU TTS (Piper ONNX)",
        required_files=("fr_FR-siwis-medium.onnx", "fr_FR-siwis-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_fr",),
        size_hint_mb=65,
        hf_subpath="fr/fr_FR/siwis/medium",
        zh_name="法语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_de_de_onnx",
        repo_id="rhasspy/piper-voices",
        description="German CPU TTS (Piper ONNX)",
        required_files=("de_DE-thorsten-high.onnx", "de_DE-thorsten-high.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_de",),
        size_hint_mb=110,
        hf_subpath="de/de_DE/thorsten/high",
        zh_name="德语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_es_es_onnx",
        repo_id="rhasspy/piper-voices",
        description="Spanish CPU TTS (Piper ONNX)",
        required_files=("es_ES-davefx-medium.onnx", "es_ES-davefx-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_es",),
        size_hint_mb=65,
        hf_subpath="es/es_ES/davefx/medium",
        zh_name="西班牙语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_pt_br_onnx",
        repo_id="rhasspy/piper-voices",
        description="Portuguese BR CPU TTS (Piper ONNX)",
        required_files=("pt_BR-faber-medium.onnx", "pt_BR-faber-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_pt",),
        size_hint_mb=65,
        hf_subpath="pt/pt_BR/faber/medium",
        zh_name="葡萄牙语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_it_it_onnx",
        repo_id="rhasspy/piper-voices",
        description="Italian CPU TTS (Piper ONNX)",
        required_files=("it_IT-paola-medium.onnx", "it_IT-paola-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_it",),
        size_hint_mb=65,
        hf_subpath="it/it_IT/paola/medium",
        zh_name="意大利语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_nl_nl_onnx",
        repo_id="rhasspy/piper-voices",
        description="Dutch CPU TTS (Piper ONNX)",
        required_files=("nl_NL-pim-medium.onnx", "nl_NL-pim-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_nl",),
        size_hint_mb=65,
        hf_subpath="nl/nl_NL/pim/medium",
        zh_name="荷兰语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_pl_pl_onnx",
        repo_id="rhasspy/piper-voices",
        description="Polish CPU TTS (Piper ONNX)",
        required_files=("pl_PL-gosia-medium.onnx", "pl_PL-gosia-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_pl",),
        size_hint_mb=65,
        hf_subpath="pl/pl_PL/gosia/medium",
        zh_name="波兰语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_cs_cz_onnx",
        repo_id="rhasspy/piper-voices",
        description="Czech CPU TTS (Piper ONNX)",
        required_files=("cs_CZ-jirka-medium.onnx", "cs_CZ-jirka-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_cs",),
        size_hint_mb=65,
        hf_subpath="cs/cs_CZ/jirka/medium",
        zh_name="捷克语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_tr_tr_onnx",
        repo_id="rhasspy/piper-voices",
        description="Turkish CPU TTS (Piper ONNX)",
        required_files=("tr_TR-dfki-medium.onnx", "tr_TR-dfki-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_tr",),
        size_hint_mb=65,
        hf_subpath="tr/tr_TR/dfki/medium",
        zh_name="土耳其语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ar_jo_onnx",
        repo_id="rhasspy/piper-voices",
        description="Arabic CPU TTS (Piper ONNX)",
        required_files=("ar_JO-kareem-medium.onnx", "ar_JO-kareem-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ar",),
        size_hint_mb=65,
        hf_subpath="ar/ar_JO/kareem/medium",
        zh_name="阿拉伯语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_hi_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Hindi CPU TTS (Piper ONNX)",
        required_files=("hi_IN-pratham-medium.onnx", "hi_IN-pratham-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_hi",),
        size_hint_mb=65,
        hf_subpath="hi/hi_IN/pratham/medium",
        zh_name="印地语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_fa_ir_onnx",
        repo_id="rhasspy/piper-voices",
        description="Persian CPU TTS (Piper ONNX)",
        required_files=("fa_IR-amir-medium.onnx", "fa_IR-amir-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_fa",),
        size_hint_mb=65,
        hf_subpath="fa/fa_IR/amir/medium",
        zh_name="波斯语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_uk_ua_onnx",
        repo_id="rhasspy/piper-voices",
        description="Ukrainian CPU TTS (Piper ONNX)",
        required_files=("uk_UA-mykyta-high.onnx", "uk_UA-mykyta-high.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_uk",),
        size_hint_mb=110,
        hf_subpath="uk/uk_UA/mykyta/high",
        zh_name="乌克兰语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_he_il_onnx",
        repo_id="rhasspy/piper-voices",
        description="Hebrew CPU TTS (Piper ONNX)",
        required_files=("he_IL-saspeech-medium.onnx", "he_IL-saspeech-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_he",),
        size_hint_mb=65,
        hf_subpath="he/he_IL/saspeech/medium",
        zh_name="希伯来语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_bn_bd_onnx",
        repo_id="rhasspy/piper-voices",
        description="Bengali CPU TTS (Piper ONNX)",
        required_files=("bn_BD-google-medium.onnx", "bn_BD-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_bn",),
        size_hint_mb=65,
        hf_subpath="bn/bn_BD/google/medium",
        zh_name="孟加拉语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ur_pk_onnx",
        repo_id="rhasspy/piper-voices",
        description="Urdu CPU TTS (Piper ONNX)",
        required_files=("ur_PK-fasih-medium.onnx", "ur_PK-fasih-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ur",),
        size_hint_mb=65,
        hf_subpath="ur/ur_PK/fasih/medium",
        zh_name="乌尔都语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ta_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Tamil CPU TTS (Piper ONNX)",
        required_files=("ta_IN-google-medium.onnx", "ta_IN-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ta",),
        size_hint_mb=65,
        hf_subpath="ta/ta_IN/google/medium",
        zh_name="泰米尔语自然人声 (Piper ONNX 0显存)",
    ),
    # ------------------------------------------------------------------
    # Phase 2C SEA MMS-TTS ONNX CPU Voices (dagiaelgag/CallTranslator-Models, 0 VRAM)
    # ------------------------------------------------------------------
    ModelSpec(
        key="mms_tts_zlm_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="MMS-TTS Malay (Pure ONNX CPU)",
        required_files=("model.onnx", "vocab.json", "config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_ms_onnx", "mms_zlm_onnx"),
        size_hint_mb=114,
        is_custom_repo=True,
        hf_subpath="tts/mms_tts_zlm_onnx",
        zh_name="马来语发音模型 (MMS ONNX 0显存)",
    ),
    ModelSpec(
        key="mms_tts_tgl_onnx",
        repo_id="dagiaelgag/CallTranslator-Models",
        description="MMS-TTS Filipino / Tagalog (Pure ONNX CPU)",
        required_files=("model.onnx", "vocab.json", "config.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("mms_tl_onnx", "mms_fil_onnx"),
        size_hint_mb=114,
        is_custom_repo=True,
        hf_subpath="tts/mms_tts_tgl_onnx",
        zh_name="菲律宾语发音模型 (MMS ONNX 0显存)",
    ),
    # ------------------------------------------------------------------
    # Phase 3 Low-Cost 35-Language Expansion Piper ONNX CPU Voices (0 VRAM)
    # ------------------------------------------------------------------
    ModelSpec(
        key="piper_sv_se_onnx",
        repo_id="rhasspy/piper-voices",
        description="Swedish CPU TTS (Piper ONNX)",
        required_files=("sv_SE-alma-medium.onnx", "sv_SE-alma-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_sv",),
        size_hint_mb=64,
        hf_subpath="sv/sv_SE/alma/medium",
        zh_name="瑞典语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_da_dk_onnx",
        repo_id="rhasspy/piper-voices",
        description="Danish CPU TTS (Piper ONNX)",
        required_files=("da_DK-talesyntese-medium.onnx", "da_DK-talesyntese-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_da",),
        size_hint_mb=64,
        hf_subpath="da/da_DK/talesyntese/medium",
        zh_name="丹麦语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_fi_fi_onnx",
        repo_id="rhasspy/piper-voices",
        description="Finnish CPU TTS (Piper ONNX)",
        required_files=("fi_FI-harri-medium.onnx", "fi_FI-harri-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_fi",),
        size_hint_mb=64,
        hf_subpath="fi/fi_FI/harri/medium",
        zh_name="芬兰语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_el_gr_onnx",
        repo_id="rhasspy/piper-voices",
        description="Greek CPU TTS (Piper ONNX)",
        required_files=("el_GR-joy-medium.onnx", "el_GR-joy-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_el",),
        size_hint_mb=64,
        hf_subpath="el/el_GR/joy/medium",
        zh_name="希腊语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_hu_hu_onnx",
        repo_id="rhasspy/piper-voices",
        description="Hungarian CPU TTS (Piper ONNX)",
        required_files=("hu_HU-anna-medium.onnx", "hu_HU-anna-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_hu",),
        size_hint_mb=64,
        hf_subpath="hu/hu_HU/anna/medium",
        zh_name="匈牙利语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ro_ro_onnx",
        repo_id="rhasspy/piper-voices",
        description="Romanian CPU TTS (Piper ONNX)",
        required_files=("ro_RO-mihai-medium.onnx", "ro_RO-mihai-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ro",),
        size_hint_mb=64,
        hf_subpath="ro/ro_RO/mihai/medium",
        zh_name="罗马尼亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_sw_cd_onnx",
        repo_id="rhasspy/piper-voices",
        description="Swahili CPU TTS (Piper ONNX)",
        required_files=("sw_CD-lanfrica-medium.onnx", "sw_CD-lanfrica-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_sw",),
        size_hint_mb=64,
        hf_subpath="sw/sw_CD/lanfrica/medium",
        zh_name="斯瓦西里语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_af_za_onnx",
        repo_id="rhasspy/piper-voices",
        description="Afrikaans CPU TTS (Piper ONNX)",
        required_files=("af_ZA-google-medium.onnx", "af_ZA-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_af",),
        size_hint_mb=77,
        hf_subpath="af/af_ZA/google/medium",
        zh_name="南非荷兰语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_no_no_onnx",
        repo_id="rhasspy/piper-voices",
        description="Norwegian Bokmal CPU TTS (Piper ONNX)",
        required_files=("no_NO-nvcc-medium.onnx", "no_NO-nvcc-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_no", "piper_nb"),
        size_hint_mb=77,
        hf_subpath="no/no_NO/nvcc/medium",
        zh_name="挪威语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_is_is_onnx",
        repo_id="rhasspy/piper-voices",
        description="Icelandic CPU TTS (Piper ONNX)",
        required_files=("is_IS-bui-medium.onnx", "is_IS-bui-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_is",),
        size_hint_mb=77,
        hf_subpath="is/is_IS/bui/medium",
        zh_name="冰岛语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ca_es_onnx",
        repo_id="rhasspy/piper-voices",
        description="Catalan CPU TTS (Piper ONNX)",
        required_files=("ca_ES-upc_ona-medium.onnx", "ca_ES-upc_ona-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ca",),
        size_hint_mb=64,
        hf_subpath="ca/ca_ES/upc_ona/medium",
        zh_name="加泰罗尼亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_eu_es_onnx",
        repo_id="rhasspy/piper-voices",
        description="Basque CPU TTS (Piper ONNX)",
        required_files=("eu_ES-antton-medium.onnx", "eu_ES-antton-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_eu",),
        size_hint_mb=64,
        hf_subpath="eu/eu_ES/antton/medium",
        zh_name="巴斯克语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_cy_gb_onnx",
        repo_id="rhasspy/piper-voices",
        description="Welsh CPU TTS (Piper ONNX)",
        required_files=("cy_GB-bu_tts-medium.onnx", "cy_GB-bu_tts-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_cy",),
        size_hint_mb=77,
        hf_subpath="cy/cy_GB/bu_tts/medium",
        zh_name="威尔士语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_lb_lu_onnx",
        repo_id="rhasspy/piper-voices",
        description="Luxembourgish CPU TTS (Piper ONNX)",
        required_files=("lb_LU-marylux-medium.onnx", "lb_LU-marylux-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_lb",),
        size_hint_mb=64,
        hf_subpath="lb/lb_LU/marylux/medium",
        zh_name="卢森堡语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_sk_sk_onnx",
        repo_id="rhasspy/piper-voices",
        description="Slovak CPU TTS (Piper ONNX)",
        required_files=("sk_SK-lili-medium.onnx", "sk_SK-lili-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_sk",),
        size_hint_mb=64,
        hf_subpath="sk/sk_SK/lili/medium",
        zh_name="斯洛伐克语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_bg_bg_onnx",
        repo_id="rhasspy/piper-voices",
        description="Bulgarian CPU TTS (Piper ONNX)",
        required_files=("bg_BG-dimitar-medium.onnx", "bg_BG-dimitar-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_bg",),
        size_hint_mb=64,
        hf_subpath="bg/bg_BG/dimitar/medium",
        zh_name="保加利亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_sr_rs_onnx",
        repo_id="rhasspy/piper-voices",
        description="Serbian Cyrillic CPU TTS (Piper ONNX)",
        required_files=("sr_RS-serbski_institut-medium.onnx", "sr_RS-serbski_institut-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_sr",),
        size_hint_mb=77,
        hf_subpath="sr/sr_RS/serbski_institut/medium",
        zh_name="塞尔维亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_sl_si_onnx",
        repo_id="rhasspy/piper-voices",
        description="Slovenian CPU TTS (Piper ONNX)",
        required_files=("sl_SI-artur-medium.onnx", "sl_SI-artur-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_sl",),
        size_hint_mb=64,
        hf_subpath="sl/sl_SI/artur/medium",
        zh_name="斯洛文尼亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_sq_al_onnx",
        repo_id="rhasspy/piper-voices",
        description="Albanian CPU TTS (Piper ONNX)",
        required_files=("sq_AL-edon-medium.onnx", "sq_AL-edon-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_sq",),
        size_hint_mb=64,
        hf_subpath="sq/sq_AL/edon/medium",
        zh_name="阿尔巴尼亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_lt_lt_onnx",
        repo_id="rhasspy/piper-voices",
        description="Lithuanian CPU TTS (Piper ONNX)",
        required_files=("lt_LT-ingute-medium.onnx", "lt_LT-ingute-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_lt",),
        size_hint_mb=64,
        hf_subpath="lt/lt_LT/ingute/medium",
        zh_name="立陶宛语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_lv_lv_onnx",
        repo_id="rhasspy/piper-voices",
        description="Latvian CPU TTS (Piper ONNX)",
        required_files=("lv_LV-aivars-medium.onnx", "lv_LV-aivars-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_lv",),
        size_hint_mb=64,
        hf_subpath="lv/lv_LV/aivars/medium",
        zh_name="拉脱维亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_et_ee_onnx",
        repo_id="rhasspy/piper-voices",
        description="Estonian CPU TTS (Piper ONNX)",
        required_files=("et_EE-news-medium.onnx", "et_EE-news-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_et",),
        size_hint_mb=77,
        hf_subpath="et/et_EE/news/medium",
        zh_name="爱沙尼亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_kk_kz_onnx",
        repo_id="rhasspy/piper-voices",
        description="Kazakh Cyrillic CPU TTS (Piper ONNX)",
        required_files=("kk_KZ-issai-high.onnx", "kk_KZ-issai-high.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_kk",),
        size_hint_mb=128,
        hf_subpath="kk/kk_KZ/issai/high",
        zh_name="哈萨克语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ka_ge_onnx",
        repo_id="rhasspy/piper-voices",
        description="Georgian CPU TTS (Piper ONNX)",
        required_files=("ka_GE-natia-medium.onnx", "ka_GE-natia-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ka",),
        size_hint_mb=64,
        hf_subpath="ka/ka_GE/natia/medium",
        zh_name="格鲁吉亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_hy_am_onnx",
        repo_id="rhasspy/piper-voices",
        description="Armenian CPU TTS (Piper ONNX)",
        required_files=("hy_AM-gor-medium.onnx", "hy_AM-gor-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_hy",),
        size_hint_mb=64,
        hf_subpath="hy/hy_AM/gor/medium",
        zh_name="亚美尼亚语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ku_tr_onnx",
        repo_id="rhasspy/piper-voices",
        description="Kurmanji Kurdish CPU TTS (Piper ONNX)",
        required_files=("ku_TR-berfin_renas-medium.onnx", "ku_TR-berfin_renas-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ku",),
        size_hint_mb=77,
        hf_subpath="ku/ku_TR/berfin_renas/medium",
        zh_name="库尔德语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_tt_ru_onnx",
        repo_id="rhasspy/piper-voices",
        description="Tatar CPU TTS (Piper ONNX)",
        required_files=("tt_RU-issai_female-medium.onnx", "tt_RU-issai_female-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_tt",),
        size_hint_mb=64,
        hf_subpath="tt/tt_RU/issai_female/medium",
        zh_name="鞑靼语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_gu_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Gujarati CPU TTS (Piper ONNX)",
        required_files=("gu_IN-google-medium.onnx", "gu_IN-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_gu",),
        size_hint_mb=77,
        hf_subpath="gu/gu_IN/google/medium",
        zh_name="古吉拉特语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_te_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Telugu CPU TTS (Piper ONNX)",
        required_files=("te_IN-google-medium.onnx", "te_IN-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_te",),
        size_hint_mb=77,
        hf_subpath="te/te_IN/google/medium",
        zh_name="泰卢固语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_mr_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Marathi CPU TTS (Piper ONNX)",
        required_files=("mr_IN-google-medium.onnx", "mr_IN-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_mr",),
        size_hint_mb=77,
        hf_subpath="mr/mr_IN/google/medium",
        zh_name="马拉地语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_kn_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Kannada CPU TTS (Piper ONNX)",
        required_files=("kn_IN-google-medium.onnx", "kn_IN-google-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_kn",),
        size_hint_mb=77,
        hf_subpath="kn/kn_IN/google/medium",
        zh_name="卡纳达语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ml_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Malayalam CPU TTS (Piper ONNX)",
        required_files=("ml_IN-arjun-medium.onnx", "ml_IN-arjun-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ml",),
        size_hint_mb=64,
        hf_subpath="ml/ml_IN/arjun/medium",
        zh_name="马拉雅拉姆语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_ne_np_onnx",
        repo_id="rhasspy/piper-voices",
        description="Nepali CPU TTS (Piper ONNX)",
        required_files=("ne_NP-chitwan-medium.onnx", "ne_NP-chitwan-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_ne",),
        size_hint_mb=64,
        hf_subpath="ne/ne_NP/chitwan/medium",
        zh_name="尼泊尔语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_as_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Assamese CPU TTS (Piper ONNX)",
        required_files=("as_IN-rasa_female-medium.onnx", "as_IN-rasa_female-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_as",),
        size_hint_mb=64,
        hf_subpath="as/as_IN/rasa_female/medium",
        zh_name="阿萨姆语自然人声 (Piper ONNX 0显存)",
    ),
    ModelSpec(
        key="piper_or_in_onnx",
        repo_id="rhasspy/piper-voices",
        description="Odia CPU TTS (Piper ONNX)",
        required_files=("or_IN-rasa_female-medium.onnx", "or_IN-rasa_female-medium.onnx.json"),
        required_tiers=(ModelTier.FLAGSHIP.value, ModelTier.LOW_VRAM.value, ModelTier.CPU_FALLBACK.value),
        aliases=("piper_or",),
        size_hint_mb=64,
        hf_subpath="or/or_IN/rasa_female/medium",
        zh_name="奥里亚语自然人声 (Piper ONNX 0显存)",
    ),
)

EXTRA_MODEL_SPECS: dict[str, ModelSpec] = {spec.key: spec for spec in _EXTRA_SPEC_LIST}
MODEL_SPECS_MAP: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}
ALL_MODEL_SPECS: dict[str, ModelSpec] = {**MODEL_SPECS_MAP, **EXTRA_MODEL_SPECS}

_SPEC_LOOKUP: dict[str, ModelSpec] = {}
for _spec in (*MODEL_SPECS, *_EXTRA_SPEC_LIST):
    _SPEC_LOOKUP[_spec.key] = _spec
    for _alias in _spec.aliases:
        _SPEC_LOOKUP.setdefault(_alias, _spec)
    _SPEC_LOOKUP.setdefault(_spec.repo_id, _spec)


def get_model_spec(key_or_repo: str) -> ModelSpec:
    spec = _SPEC_LOOKUP.get(key_or_repo)
    if spec is None:
        raise KeyError(f"Unknown model key or repo_id: {key_or_repo!r}")
    return spec


def get_hf_hub_cache_dir() -> Path:
    if env_hub := os.environ.get("HF_HUB_CACHE", "").strip():
        return Path(env_hub)
    if env_home := os.environ.get("HF_HOME", "").strip():
        return Path(env_home) / "hub"
    return get_cache_dir() / "huggingface" / "hub"


def _get_models_root(app_root: Path | None) -> Path:
    if app_root is not None:
        return Path(app_root) / "models"
    return get_models_dir()


def _get_hf_hub_roots(app_root: Path | None) -> list[Path]:
    roots: list[Path] = []
    env_hub = os.environ.get("HF_HUB_CACHE", "").strip()
    env_home = os.environ.get("HF_HOME", "").strip()

    if app_root is not None:
        if env_hub:
            roots.append(Path(env_hub))
        elif env_home:
            roots.append(Path(env_home) / "hub")
        app_hub = Path(app_root) / "cache" / "huggingface" / "hub"
        if app_hub not in roots:
            roots.append(app_hub)
        return roots

    primary = get_hf_hub_cache_dir()
    roots.append(primary)
    if not is_strict_portable_mode() and not env_hub and not env_home:
        host_hub = Path.home() / ".cache" / "huggingface" / "hub"
        if host_hub not in roots:
            roots.append(host_hub)
    return roots


def _missing_files(directory: Path, required_files: Iterable[str]) -> list[str]:
    if not directory.is_dir():
        return list(required_files)
    return [fname for fname in required_files if not (directory / fname).is_file()]


def _find_hf_snapshot(
    repo_ids: Iterable[str],
    required_files: tuple[str, ...],
    *,
    hf_subpath: str = "",
    hub_dirs: Iterable[Path] | None = None,
) -> Path | None:
    subpath = hf_subpath.strip("/")
    search_hubs = list(hub_dirs) if hub_dirs is not None else [get_hf_hub_cache_dir()]

    for hub_dir in search_hubs:
        for repo_id in repo_ids:
            if not repo_id:
                continue
            repo_dir = hub_dir / f"models--{repo_id.replace('/', '--')}"
            snapshots_dir = repo_dir / "snapshots"
            if not snapshots_dir.is_dir():
                continue

            ordered_snaps: list[Path] = []
            ref_main = repo_dir / "refs" / "main"
            if ref_main.is_file():
                rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
                if rev:
                    ordered_snaps.append(snapshots_dir / rev)

            ordered_snaps.extend(
                sorted(
                    (p for p in snapshots_dir.iterdir() if p.is_dir() and p not in ordered_snaps),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
            )
            for cand in ordered_snaps:
                if not cand.is_dir():
                    continue
                if subpath:
                    sub_dir = cand / subpath
                    if sub_dir.is_dir() and not _missing_files(sub_dir, required_files):
                        return sub_dir
                if not _missing_files(cand, required_files):
                    return cand
    return None


def _candidate_local_dirs(app_root: Path | None, spec: ModelSpec) -> list[tuple[str, Path]]:
    raw_names = [spec.key, *spec.aliases, spec.repo_id.replace("/", "_"), spec.repo_id.split("/")[-1]]
    names: list[str] = []
    for n in raw_names:
        if n and n not in names:
            names.append(n)

    out: list[tuple[str, Path]] = []
    models_root = _get_models_root(app_root)
    # 1. <models_dir>/<local_key>/
    for n in names:
        out.append(("app_models", models_root / n))

    # 2. <WORKSPACE>/bench/models/<local_key>/ ONLY in non-frozen, non-strict dev mode
    if not getattr(sys, "frozen", False) and not is_strict_portable_mode():
        base_root = Path(app_root) if app_root is not None else get_app_root()
        bench_roots = [base_root / "bench" / "models"]
        if app_root is None and len(base_root.parents) >= 2:
            bench_roots.append(base_root.parents[1] / "bench" / "models")
        for br in bench_roots:
            for n in names:
                out.append(("bench_models", br / n))

        # 3. Optional dev-only local artifact directories (never used when frozen, strict portable, or explicit app_root)
        if app_root is None:
            dev_roots: list[Path] = []
            env_dev = os.environ.get("CALL_TRANSLATOR_DEV_MODEL_DIRS", "").strip()
            if env_dev:
                for piece in env_dev.split(os.pathsep):
                    if piece.strip():
                        dev_roots.append(Path(piece.strip()))
            for lab_name in ("v042_lab_models", "v041_lab_models"):
                lab_models_dir = base_root / "cache" / lab_name
                if lab_models_dir.is_dir():
                    out.append(("dev_local", lab_models_dir))
                    dev_roots.append(lab_models_dir)
            for dr in dev_roots:
                if not dr.is_dir():
                    continue
                for n in names:
                    out.append(("dev_local", dr / n))
    return out


_HF_REPO_SLUG_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _validate_hf_repo_slug(repo_id: str) -> str:
    """Validate HuggingFace owner/repo slug (reject path separators, traversal, and malformed slugs)."""
    cleaned = str(repo_id or "").strip()
    if not cleaned or "\\" in cleaned or ".." in cleaned or not _HF_REPO_SLUG_RE.match(cleaned):
        raise ValueError(f"非法的 HuggingFace 模型仓库标识: {repo_id!r}")
    owner, name = cleaned.split("/", 1)
    if owner in (".", "..") or name in (".", ".."):
        raise ValueError(f"非法的 HuggingFace 模型仓库标识: {repo_id!r}")
    return cleaned


def _effective_repo_candidates(spec: ModelSpec) -> list[str]:
    repos = [spec.repo_id]
    if spec.is_custom_repo:
        try:
            cfg_repo = load_config().hf_model_repo.strip()
        except Exception:
            cfg_repo = ""
        if cfg_repo:
            try:
                cfg_repo = _validate_hf_repo_slug(cfg_repo)
            except ValueError:
                cfg_repo = ""
        if cfg_repo and cfg_repo not in repos:
            repos.insert(0, cfg_repo)
    return repos


def resolve_model_status(key_or_repo: str, app_root: Path | None = None) -> ModelArtifactStatus:
    spec = get_model_spec(key_or_repo)

    for source, cand_dir in _candidate_local_dirs(app_root, spec):
        if cand_dir.is_dir() and not _missing_files(cand_dir, spec.required_files):
            return ModelArtifactStatus(
                key=spec.key,
                repo_id=spec.repo_id,
                description=spec.description,
                required_tiers=spec.required_tiers,
                resolved_path=cand_dir,
                source=source,
                is_ready=True,
                missing_files=[],
            )

    hf_snap = _find_hf_snapshot(
        _effective_repo_candidates(spec),
        spec.required_files,
        hf_subpath=spec.hf_subpath,
        hub_dirs=_get_hf_hub_roots(app_root),
    )
    if hf_snap is not None:
        return ModelArtifactStatus(
            key=spec.key,
            repo_id=spec.repo_id,
            description=spec.description,
            required_tiers=spec.required_tiers,
            resolved_path=hf_snap,
            source="hf_cache",
            is_ready=True,
            missing_files=[],
        )

    return ModelArtifactStatus(
        key=spec.key,
        repo_id=spec.repo_id,
        description=spec.description,
        required_tiers=spec.required_tiers,
        resolved_path=None,
        source="missing",
        is_ready=False,
        missing_files=list(spec.required_files),
    )


def resolve_model_path(key_or_repo: str, app_root: Path | None = None) -> Path:
    """Resolve an existing local/cached model directory or raise FileNotFoundError."""
    status = resolve_model_status(key_or_repo, app_root=app_root)
    if not status.is_ready or status.resolved_path is None:
        raise FileNotFoundError(
            f"Required local model '{status.repo_id}' ({status.key}) is missing. "
            f"Expected files: {status.missing_files}"
        )
    return status.resolved_path


def get_required_model_keys(tier: ModelTier | str = ModelTier.FLAGSHIP) -> list[str]:
    tier_val = tier.value if isinstance(tier, ModelTier) else str(tier)
    return [spec.key for spec in MODEL_SPECS if tier_val in spec.required_tiers]


def get_required_models_for_pair(
    local_lang: str,
    remote_lang: str,
    *,
    listen_only: bool = False,
    tier: ModelTier | str | None = None,
) -> tuple[str, ...]:
    """Return minimal required model keys for (local_lang, remote_lang, listen_only, tier)."""
    from ..languages.registry import compute_required_models

    plan = compute_required_models(local_lang, remote_lang, listen_only=listen_only)
    keys = list(plan.required_model_keys)
    if tier is None:
        return tuple(keys)

    tier_val = tier.value if isinstance(tier, ModelTier) else str(tier)
    loc = (local_lang or "").strip().lower()
    rem = (remote_lang or "").strip().lower()

    adjusted: list[str] = []
    for k in keys:
        if tier_val == ModelTier.CPU_FALLBACK.value:
            if k in ("f5_myanmar_onnx", "f5_myanmar_tts"):
                k = "mms_tts_mya_onnx"
            elif k == "vocos_mel_24khz":
                continue
        if k not in adjusted:
            adjusted.append(k)
    return tuple(adjusted)


def inspect_all_models(
    app_root: Path | None = None,
    *,
    include_extra: bool = False,
) -> list[ModelArtifactStatus]:
    specs = ALL_MODEL_SPECS.values() if include_extra else MODEL_SPECS
    return [resolve_model_status(spec.key, app_root=app_root) for spec in specs]


def inspect_required_models(
    local_lang: str,
    remote_lang: str,
    *,
    listen_only: bool = False,
    tier: ModelTier | str | None = None,
    app_root: Path | None = None,
) -> list[ModelArtifactStatus]:
    keys = get_required_models_for_pair(
        local_lang,
        remote_lang,
        listen_only=listen_only,
        tier=tier,
    )
    return [resolve_model_status(k, app_root=app_root) for k in keys]


def all_required_models_cached(
    tier: ModelTier | str | None = None,
    app_root: Path | None = None,
    *,
    local_lang: str | None = None,
    remote_lang: str | None = None,
    listen_only: bool = False,
    include_extra: bool = False,
) -> bool:
    if local_lang is not None and remote_lang is not None:
        keys = get_required_models_for_pair(
            local_lang,
            remote_lang,
            listen_only=listen_only,
            tier=tier,
        )
        return all(resolve_model_status(k, app_root=app_root).is_ready for k in keys)

    if tier is None:
        return all(
            st.is_ready for st in inspect_all_models(app_root=app_root, include_extra=include_extra)
        )
    keys = get_required_model_keys(tier)
    return all(resolve_model_status(k, app_root=app_root).is_ready for k in keys)


class _DownloadSpeedMeter:
    """EWMA download throughput (bytes/sec), ETA (seconds), and percentage tracker."""

    def __init__(self, *, alpha: float = 0.30, now: float | None = None) -> None:
        self._alpha = max(0.05, min(0.95, float(alpha)))
        t0 = time.monotonic() if now is None else float(now)
        self._start_time = t0
        self._last_time = t0
        self._start_bytes = 0
        self._last_bytes = 0
        self.speed_bps: float = 0.0

    def reset(self, *, initial_bytes: int = 0, now: float | None = None) -> None:
        t0 = time.monotonic() if now is None else float(now)
        b0 = max(0, int(initial_bytes))
        self._start_time = t0
        self._last_time = t0
        self._start_bytes = b0
        self._last_bytes = b0
        self.speed_bps = 0.0

    def update(
        self,
        downloaded_bytes: int,
        total_bytes: int,
        *,
        now: float | None = None,
    ) -> tuple[float, float | None, float]:
        cur_bytes = max(0, int(downloaded_bytes))
        tot_bytes = max(0, int(total_bytes))
        t = time.monotonic() if now is None else float(now)

        if cur_bytes < self._last_bytes:
            # Restarted stream (e.g. after retry or new file)
            self.reset(initial_bytes=cur_bytes, now=t)

        dt = t - self._last_time
        dbytes = cur_bytes - self._last_bytes
        if dt >= 0.05 and dbytes > 0:
            inst_bps = dbytes / dt
            if self.speed_bps <= 0.0:
                self.speed_bps = inst_bps
            else:
                self.speed_bps = (self._alpha * inst_bps) + ((1.0 - self._alpha) * self.speed_bps)
            self._last_time = t
            self._last_bytes = cur_bytes
        elif self.speed_bps <= 0.0 and cur_bytes > self._start_bytes:
            elapsed = t - self._start_time
            if elapsed >= 0.05:
                self.speed_bps = (cur_bytes - self._start_bytes) / elapsed

        if tot_bytes > 0:
            percent = max(0.0, min(100.0, (cur_bytes / tot_bytes) * 100.0))
        else:
            percent = 0.0

        if tot_bytes > 0 and cur_bytes >= tot_bytes:
            eta_s: float | None = 0.0
        elif tot_bytes > 0 and self.speed_bps > 0.0:
            eta_s = max(0.0, (tot_bytes - cur_bytes) / self.speed_bps)
        else:
            eta_s = None

        return self.speed_bps, eta_s, percent


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise DownloadCancelledError("已取消模型下载")


def _is_transient_network_error(exc: BaseException) -> bool:
    """Return True only for retryable transient network/HTTP errors (never cancel/disk-full/missing)."""
    if isinstance(
        exc,
        (
            DownloadCancelledError,
            KeyboardInterrupt,
            FileNotFoundError,
            PermissionError,
            ValueError,
            KeyError,
            zipfile.BadZipFile,
        ),
    ):
        return False
    if isinstance(exc, OSError):
        if getattr(exc, "errno", None) == 28 or getattr(exc, "winerror", None) in (112, 39):
            return False
    if isinstance(exc, urllib.error.HTTPError):
        return int(getattr(exc, "code", 0) or 0) in (408, 429, 500, 502, 503, 504)
    if isinstance(
        exc,
        (
            urllib.error.URLError,
            TimeoutError,
            ConnectionError,
            socket.timeout,
            http.client.HTTPException,
        ),
    ):
        return True

    # Handle httpx / requests / huggingface_hub network exceptions without hard-importing them
    cls_name = type(exc).__name__
    mod_name = type(exc).__module__ or ""
    if any(pkg in mod_name for pkg in ("httpx", "httpcore", "requests", "urllib3", "huggingface_hub")):
        status_code = getattr(getattr(exc, "response", None), "status_code", None)
        if status_code is not None:
            return int(status_code) in (408, 429, 500, 502, 503, 504)
        transient_names = (
            "Timeout",
            "ConnectError",
            "ReadError",
            "WriteError",
            "RemoteProtocolError",
            "NetworkError",
            "ConnectionError",
            "ChunkedEncodingError",
            "ProtocolError",
            "ProxyError",
            "SSLError",
        )
        return any(tok in cls_name for tok in transient_names)
    return False


def _sleep_with_cancel(seconds: float, cancel_event: threading.Event | None) -> None:
    if seconds <= 0:
        _check_cancelled(cancel_event)
        return
    if cancel_event is not None:
        if cancel_event.wait(timeout=seconds):
            raise DownloadCancelledError("已取消模型下载")
    else:
        time.sleep(seconds)


def _dispatch_download_progress(
    progress_cb: Callable[..., Any] | None,
    progress: DownloadProgress,
    *,
    prefer_structured: bool = False,
) -> None:
    """Dispatch DownloadProgress to structured 1-arg callbacks or legacy 2-arg (key, msg) callbacks."""
    if progress_cb is None:
        return
    try:
        sig = inspect.signature(progress_cb)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if len(pos_params) == 1 and not has_varargs:
            progress_cb(progress)
            return
        if len(pos_params) >= 2 and not has_varargs:
            progress_cb(progress.model_key, progress.status_zh)
            return
    except (TypeError, ValueError):
        pass

    if prefer_structured:
        progress_cb(progress)
        return
    try:
        progress_cb(progress.model_key, progress.status_zh)
    except TypeError:
        progress_cb(progress)


def _emit_progress(progress_cb: Callable[..., Any] | None, key: str, message: str) -> None:
    if progress_cb is None:
        return
    try:
        progress_cb(key, message)
    except TypeError:
        progress_cb(message)


def _find_file_in_source(source_dir: Path, filename: str, hf_subpath: str = "") -> Path | None:
    sub = hf_subpath.strip("/")
    if sub:
        sub_cand = source_dir / sub / filename
        if sub_cand.is_file():
            return sub_cand
    direct = source_dir / filename
    if direct.is_file():
        return direct
    for match in sorted(source_dir.rglob(filename)):
        if match.is_file():
            return match
    return None


def _copy_and_verify_files(
    file_map: dict[str, Path],
    target_dir: Path,
    required_files: tuple[str, ...],
    *,
    cancel_event: threading.Event | None = None,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in required_files:
        _check_cancelled(cancel_event)
        src_file = file_map.get(fname)
        if src_file is None or not src_file.is_file():
            raise FileNotFoundError(f"缺少必要模型文件: {fname}")
        if src_file.stat().st_size <= 0:
            raise ValueError(f"模型文件为空 (0 字节): {src_file}")

        dest_file = target_dir / fname
        if src_file.resolve() == dest_file.resolve():
            continue
        tmp_dest = target_dir / f".{fname}.part"
        try:
            with src_file.open("rb") as src_fh, tmp_dest.open("wb") as dst_fh:
                while True:
                    _check_cancelled(cancel_event)
                    chunk = src_fh.read(1024 * 1024)
                    if not chunk:
                        break
                    dst_fh.write(chunk)
            if tmp_dest.stat().st_size <= 0:
                raise ValueError(f"复制后的模型文件为空 (0 字节): {dest_file}")
            os.replace(tmp_dest, dest_file)
        finally:
            tmp_dest.unlink(missing_ok=True)

    for fname in required_files:
        final_file = target_dir / fname
        if not final_file.is_file() or final_file.stat().st_size <= 0:
            raise FileNotFoundError(f"模型文件校验失败（缺失或为空）: {final_file}")


def get_required_models_for_scenario(
    remote_lang: str,
    scenario: UsageScenario | str,
    *,
    available_vram_mib: int | None = None,
    requested_tier: str | None = None,
    local_lang: str = "zh",
) -> tuple[str, ...]:
    """Return exact deduplicated model keys required by plan_scenario(remote_lang, scenario, ...)."""
    from ..languages.planner import plan_scenario

    plan = plan_scenario(
        remote_lang,
        normalize_usage_scenario(scenario),
        available_vram_mib=available_vram_mib,
        requested_tier=requested_tier,
        local_lang=local_lang,
    )
    return plan.required_model_keys


_MAX_ARCHIVE_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB zip-bomb guard


def _validate_download_url(url: str) -> str:
    """Allow only HTTPS URLs (or HTTP on loopback for local tests) for archive downloads."""
    cleaned = str(url or "").strip()
    parsed = urllib.parse.urlparse(cleaned)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"非法的下载地址（缺少主机名）: {url!r}")
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in ("127.0.0.1", "localhost", "::1"):
        return cleaned
    raise ValueError(f"不安全的下载地址协议（仅允许 HTTPS）: {url!r}")


class _SafeDownloadRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Validate every HTTP redirect target (block HTTPS->HTTP downgrade & non-HTTPS redirects)."""

    def __init__(self, initial_url: str) -> None:
        super().__init__()
        self._initial_scheme = (urllib.parse.urlparse(initial_url).scheme or "").lower()

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target = urllib.parse.urljoin(req.full_url, str(newurl))
        safe_target = _validate_download_url(target)
        target_scheme = (urllib.parse.urlparse(safe_target).scheme or "").lower()
        if self._initial_scheme == "https" and target_scheme != "https":
            raise ValueError(f"拒绝从 HTTPS 降级重定向到非 HTTPS 地址: {target!r}")
        return super().redirect_request(req, fp, code, msg, headers, safe_target)


_ORIG_URLOPEN = urllib.request.urlopen


def _build_download_opener(url: str) -> urllib.request.OpenerDirector:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    redirect_handler = _SafeDownloadRedirectHandler(url)
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}), redirect_handler)
    return urllib.request.build_opener(redirect_handler)


def _safe_extract_zip(archive_path: Path, dest_dir: Path) -> None:
    """Two-pass safe zip extraction rejecting zip-slip, symlinks, and zip bombs."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(archive_path, "r") as zf:
        validated: list[tuple[zipfile.ZipInfo, Path | None]] = []
        total_uncompressed = 0
        for info in zf.infolist():
            mode_type = (info.external_attr >> 16) & 0o170000
            if mode_type == 0o120000:
                raise ValueError(f"拒绝解压包含符号链接的压缩包条目: {info.filename!r}")
            total_uncompressed += max(0, int(info.file_size))
            if total_uncompressed > _MAX_ARCHIVE_EXTRACT_BYTES:
                raise ValueError("压缩包解压总体积超出安全上限，已拒绝解压")
            norm = str(info.filename or "").replace("\\", "/").strip()
            if not norm or norm.strip("/") == "":
                validated.append((info, None))
                continue
            if norm.startswith("/") or re.match(r"^[A-Za-z]:", norm):
                raise ValueError(f"拒绝绝对路径压缩包条目: {info.filename!r}")
            parts = [p for p in norm.split("/") if p not in ("", ".")]
            if not parts or any(p == ".." for p in parts):
                raise ValueError(f"拒绝路径穿越压缩包条目: {info.filename!r}")
            target = (dest_resolved.joinpath(*parts)).resolve()
            try:
                target.relative_to(dest_resolved)
            except ValueError as exc:
                raise ValueError(f"拒绝逃逸目标目录的压缩包条目: {info.filename!r}") from exc
            validated.append((info, target))

        actual_extracted = 0
        for info, target in validated:
            if target is None:
                continue
            if info.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    actual_extracted += len(chunk)
                    if actual_extracted > _MAX_ARCHIVE_EXTRACT_BYTES:
                        raise ValueError("压缩包实际解压总体积超出安全上限，已拒绝解压")
                    dst.write(chunk)


def download_model(
    key: str,
    hf_model_repo: str | None = None,
    app_root: Path | None = None,
    progress_cb: Callable[..., Any] | None = None,
    *,
    cancel_event: threading.Event | None = None,
    max_retries: int = 2,
    item_index: int = 1,
    item_total: int = 1,
    retry_backoff_s: float = 1.5,
    _prefer_structured: bool = False,
) -> ModelArtifactStatus:
    """Resumable HuggingFace or direct-archive download materialized into <models_dir>/<key>/.

    Supports live byte-level ``DownloadProgress`` callbacks (EWMA speed + ETA),
    clean ``cancel_event`` abort with ``.part`` cleanup, and automatic retries on
    transient network errors. Fully backward-compatible with legacy 2-arg
    ``progress_cb(key, message)`` callers.
    """
    _check_cancelled(cancel_event)
    spec = get_model_spec(key)
    models_root = _get_models_root(app_root)
    target_dir = models_root / spec.key
    model_name_zh = spec.zh_name or spec.key
    default_file_name = (
        spec.required_files[0]
        if len(spec.required_files) == 1
        else f"{len(spec.required_files)} 个文件"
    )
    hint_total_bytes = max(0, int(spec.size_hint_mb)) * 1024 * 1024
    eff_retries = max(0, int(max_retries))
    idx = max(1, int(item_index))
    tot_items = max(idx, int(item_total))

    def _emit(
        status_zh: str,
        *,
        file_name: str = default_file_name,
        downloaded_bytes: int = 0,
        total_bytes: int = hint_total_bytes,
        speed_bps: float = 0.0,
        eta_s: float | None = None,
        percent: float = 0.0,
    ) -> None:
        prog = DownloadProgress(
            model_key=spec.key,
            model_name_zh=model_name_zh,
            file_name=file_name,
            item_index=idx,
            item_total=tot_items,
            downloaded_bytes=max(0, int(downloaded_bytes)),
            total_bytes=max(0, int(total_bytes)),
            speed_bps=max(0.0, float(speed_bps)),
            eta_s=eta_s,
            percent=max(0.0, min(100.0, float(percent))),
            status_zh=status_zh,
        )
        _dispatch_download_progress(progress_cb, prog, prefer_structured=_prefer_structured)

    if spec.direct_archive_url:
        safe_archive_url = _validate_download_url(spec.direct_archive_url)
        cache_root = (Path(app_root) / "cache") if app_root is not None else get_cache_dir()
        dl_dir = cache_root / "downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        archive_path = dl_dir / f"{spec.key}.zip"
        archive_file_name = f"{spec.key}.zip"
        tmp_zip = dl_dir / f".{spec.key}.zip.part"

        for attempt in range(eff_retries + 1):
            _check_cancelled(cancel_event)
            meter = _DownloadSpeedMeter()
            _emit(
                f"正在下载运行库压缩包 {model_name_zh}...",
                file_name=archive_file_name,
                downloaded_bytes=0,
                total_bytes=hint_total_bytes,
                percent=0.0,
            )
            req = urllib.request.Request(
                safe_archive_url,
                headers={"User-Agent": "CallTranslator/0.4"},
            )
            _MAX_ARCHIVE_DOWNLOAD_BYTES = 1024 * 1024 * 1024  # 1 GiB hard cap on direct archive downloads
            downloaded = 0
            total_bytes = hint_total_bytes
            last_emit_ts = 0.0
            try:
                if urllib.request.urlopen is not _ORIG_URLOPEN:
                    resp_ctx = urllib.request.urlopen(req, timeout=120)
                else:
                    resp_ctx = _build_download_opener(safe_archive_url).open(req, timeout=120)
                with resp_ctx as resp:
                    header_len = resp.headers.get("Content-Length") if resp.headers else None
                    if header_len:
                        try:
                            parsed_len = int(header_len)
                            if parsed_len > _MAX_ARCHIVE_DOWNLOAD_BYTES:
                                raise ValueError(
                                    f"压缩包声明大小超过安全上限 ({parsed_len} > {_MAX_ARCHIVE_DOWNLOAD_BYTES} bytes)"
                                )
                            if parsed_len > 0:
                                total_bytes = parsed_len
                        except ValueError as len_exc:
                            if "安全上限" in str(len_exc):
                                raise
                    hasher = hashlib.sha256()
                    with tmp_zip.open("wb") as fh:
                        while True:
                            _check_cancelled(cancel_event)
                            chunk = resp.read(64 * 1024)
                            if not chunk:
                                break
                            downloaded += len(chunk)
                            if downloaded > _MAX_ARCHIVE_DOWNLOAD_BYTES:
                                raise ValueError(
                                    f"压缩包下载体积超过安全上限 ({_MAX_ARCHIVE_DOWNLOAD_BYTES} bytes)，已中止"
                                )
                            fh.write(chunk)
                            hasher.update(chunk)
                            now = time.monotonic()
                            speed_bps, eta_s, pct = meter.update(downloaded, total_bytes, now=now)
                            if (now - last_emit_ts) >= 0.10 or (total_bytes > 0 and downloaded >= total_bytes):
                                last_emit_ts = now
                                _emit(
                                    f"正在下载 {model_name_zh}...",
                                    file_name=archive_file_name,
                                    downloaded_bytes=downloaded,
                                    total_bytes=total_bytes,
                                    speed_bps=speed_bps,
                                    eta_s=eta_s,
                                    percent=pct,
                                )
                _check_cancelled(cancel_event)
                if not tmp_zip.is_file() or tmp_zip.stat().st_size <= 0:
                    raise ValueError(f"下载的压缩包为空 (0 字节): {spec.direct_archive_url}")
                expected_hash = str(spec.expected_sha256 or "").strip().lower()
                if expected_hash:
                    actual_hash = hasher.hexdigest().lower()
                    if not hmac.compare_digest(actual_hash, expected_hash):
                        tmp_zip.unlink(missing_ok=True)
                        archive_path.unlink(missing_ok=True)
                        raise ValueError(
                            f"压缩包 SHA-256 校验失败，已拒绝解压 ({spec.key}): "
                            f"期望 {expected_hash}，实际 {actual_hash}"
                        )
                os.replace(tmp_zip, archive_path)
                break
            except Exception as exc:
                tmp_zip.unlink(missing_ok=True)
                if isinstance(exc, DownloadCancelledError):
                    raise
                if attempt < eff_retries and _is_transient_network_error(exc):
                    _emit(
                        f"网络波动，正在进行第 {attempt + 1}/{eff_retries} 次自动重试 {model_name_zh}...",
                        file_name=archive_file_name,
                        downloaded_bytes=0,
                        total_bytes=total_bytes,
                        percent=0.0,
                    )
                    _sleep_with_cancel(min(retry_backoff_s * (attempt + 1), 3.0), cancel_event)
                    continue
                raise
            finally:
                tmp_zip.unlink(missing_ok=True)

        _check_cancelled(cancel_event)
        archive_size = archive_path.stat().st_size if archive_path.is_file() else hint_total_bytes
        _emit(
            f"正在解压并校验 {model_name_zh}...",
            file_name=archive_file_name,
            downloaded_bytes=archive_size,
            total_bytes=archive_size,
            percent=99.0,
            eta_s=0.0,
        )
        tmp_extract_root = cache_root / "tmp"
        tmp_extract_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(tmp_extract_root)) as ext_dir_str:
            ext_dir = Path(ext_dir_str)
            _safe_extract_zip(archive_path, ext_dir)
            _check_cancelled(cancel_event)
            file_map: dict[str, Path] = {}
            missing: list[str] = []
            for fname in spec.required_files:
                found = _find_file_in_source(ext_dir, fname)
                if found is None:
                    missing.append(fname)
                else:
                    file_map[fname] = found
            if missing:
                raise FileNotFoundError(
                    f"压缩包解压完成但缺少必要文件: {', '.join(missing)}"
                )
            _copy_and_verify_files(
                file_map, target_dir, spec.required_files, cancel_event=cancel_event
            )
        final_bytes = sum((target_dir / f).stat().st_size for f in spec.required_files)
        _emit(
            f"已完成 {model_name_zh}",
            file_name=archive_file_name,
            downloaded_bytes=final_bytes,
            total_bytes=final_bytes,
            percent=100.0,
            eta_s=0.0,
        )
        return resolve_model_status(spec.key, app_root=app_root)

    import huggingface_hub
    import huggingface_hub.constants as hf_constants
    from huggingface_hub.utils import tqdm as hf_tqdm_base

    if app_root is not None:
        hf_hub_cache = Path(app_root) / "cache" / "huggingface" / "hub"
    else:
        hf_hub_cache = get_cache_dir() / "huggingface" / "hub"
    hf_hub_cache.mkdir(parents=True, exist_ok=True)

    repo_id = spec.repo_id
    if spec.is_custom_repo:
        override = (hf_model_repo or "").strip()
        if override:
            repo_id = _validate_hf_repo_slug(override)
        else:
            try:
                cfg_repo = load_config().hf_model_repo.strip()
                if cfg_repo:
                    repo_id = _validate_hf_repo_slug(cfg_repo)
            except ValueError:
                raise
            except Exception:
                pass

    sub = spec.hf_subpath.strip("/")
    if sub:
        allow_patterns = [f"{sub}/{fname}" for fname in spec.required_files] + list(spec.required_files)
    else:
        allow_patterns = list(spec.required_files)

    prev_const_offline = getattr(hf_constants, "HF_HUB_OFFLINE", False)
    configure_offline_env(False)
    hf_constants.HF_HUB_OFFLINE = False

    try:
        snapshot_dir: Path | None = None
        for attempt in range(eff_retries + 1):
            _check_cancelled(cancel_event)
            meter = _DownloadSpeedMeter()
            meter_lock = threading.Lock()
            last_emit_holder = [0.0]

            _emit(
                f"正在连接 HuggingFace 下载 {repo_id}...",
                file_name=default_file_name,
                downloaded_bytes=0,
                total_bytes=hint_total_bytes,
                percent=0.0,
            )

            class _HfProgressTqdm(hf_tqdm_base):
                def __init__(self, *args: Any, **kwargs: Any) -> None:
                    self._bar_name = str(kwargs.get("name", "") or "")
                    self._is_byte_bar = (
                        kwargs.get("unit") == "B"
                        and self._bar_name != "huggingface_hub.snapshot_download.transfer"
                    )
                    self._tracked_n = max(0, int(kwargs.get("initial") or 0))
                    kwargs["disable"] = True
                    super().__init__(*args, **kwargs)
                    if self._is_byte_bar and self._tracked_n > 0:
                        with meter_lock:
                            meter.reset(initial_bytes=self._tracked_n)
                    _check_cancelled(cancel_event)

                def _resolve_file_label(self) -> str:
                    raw_desc = str(getattr(self, "desc", "") or "").strip()
                    if (
                        raw_desc
                        and not raw_desc.startswith("Reconstructing")
                        and not raw_desc.startswith("Downloading")
                        and not raw_desc.startswith("Fetching")
                    ):
                        return raw_desc
                    return default_file_name

                def update(self, n: int | float | None = 1) -> bool | None:
                    _check_cancelled(cancel_event)
                    delta = int(n or 0)
                    if delta > 0:
                        self._tracked_n += delta
                    res = super().update(n)
                    if self._is_byte_bar:
                        super_n = int(getattr(self, "n", 0) or 0)
                        downloaded = max(self._tracked_n, super_n)
                        self.n = downloaded
                        tot = max(0, int(getattr(self, "total", 0) or 0))
                        eff_tot = tot if tot > 0 else hint_total_bytes
                        with meter_lock:
                            now = time.monotonic()
                            speed_bps, eta_s, pct = meter.update(downloaded, eff_tot, now=now)
                            should_emit = (
                                (now - last_emit_holder[0]) >= 0.10
                                or (eff_tot > 0 and downloaded >= eff_tot)
                                or (last_emit_holder[0] == 0.0 and downloaded > 0)
                            )
                            if should_emit:
                                last_emit_holder[0] = now
                        if should_emit:
                            _emit(
                                f"正在下载 {model_name_zh}...",
                                file_name=self._resolve_file_label(),
                                downloaded_bytes=downloaded,
                                total_bytes=eff_tot,
                                speed_bps=speed_bps,
                                eta_s=eta_s,
                                percent=pct,
                            )
                    return res

                def refresh(self, *args: Any, **kwargs: Any) -> bool | None:
                    _check_cancelled(cancel_event)
                    return super().refresh(*args, **kwargs)

            try:
                try:
                    snap_path = huggingface_hub.snapshot_download(
                        repo_id=repo_id,
                        cache_dir=str(hf_hub_cache),
                        allow_patterns=allow_patterns,
                        tqdm_class=_HfProgressTqdm,
                    )
                except TypeError as type_err:
                    if "tqdm_class" in str(type_err):
                        snap_path = huggingface_hub.snapshot_download(
                            repo_id=repo_id,
                            cache_dir=str(hf_hub_cache),
                            allow_patterns=allow_patterns,
                        )
                    else:
                        raise
                snapshot_dir = Path(snap_path)
                break
            except Exception as exc:
                if isinstance(exc, DownloadCancelledError):
                    raise
                if attempt < eff_retries and _is_transient_network_error(exc):
                    _emit(
                        f"网络波动，正在进行第 {attempt + 1}/{eff_retries} 次自动重试 {model_name_zh}...",
                        file_name=default_file_name,
                        downloaded_bytes=0,
                        total_bytes=hint_total_bytes,
                        percent=0.0,
                    )
                    _sleep_with_cancel(min(retry_backoff_s * (attempt + 1), 3.0), cancel_event)
                    continue
                raise

        _check_cancelled(cancel_event)
        assert snapshot_dir is not None
        _emit(
            f"正在校验并写入本地模型目录 {target_dir.name}...",
            file_name=default_file_name,
            downloaded_bytes=hint_total_bytes,
            total_bytes=hint_total_bytes,
            percent=99.0,
            eta_s=0.0,
        )

        file_map = {}
        missing = []
        for fname in spec.required_files:
            found = _find_file_in_source(snapshot_dir, fname, hf_subpath=spec.hf_subpath)
            if found is None:
                missing.append(fname)
            else:
                file_map[fname] = found
        if missing:
            raise FileNotFoundError(
                f"仓库 {repo_id} 下载完成但缺少必要文件: {', '.join(missing)}"
            )

        _copy_and_verify_files(
            file_map, target_dir, spec.required_files, cancel_event=cancel_event
        )
        final_bytes = sum((target_dir / f).stat().st_size for f in spec.required_files)
        _emit(
            f"已完成 {model_name_zh}",
            file_name=default_file_name,
            downloaded_bytes=final_bytes,
            total_bytes=final_bytes,
            percent=100.0,
            eta_s=0.0,
        )
    finally:
        hf_constants.HF_HUB_OFFLINE = prev_const_offline
        configure_offline_env(True)

    return resolve_model_status(spec.key, app_root=app_root)


def download_models_batch(
    model_keys: Iterable[str],
    *,
    hf_model_repo: str | None = None,
    progress_cb: Callable[..., Any] | None = None,
    cancel_event: threading.Event | None = None,
    app_root: Path | None = None,
    max_retries: int = 2,
    skip_ready: bool = True,
    retry_backoff_s: float = 1.5,
) -> list[ModelArtifactStatus]:
    """Download multiple model artifacts sequentially with unified 1..N DownloadProgress & cancellation."""
    _check_cancelled(cancel_event)
    dedup_keys: list[str] = []
    for raw_key in model_keys:
        canon = get_model_spec(raw_key).key
        if canon not in dedup_keys:
            dedup_keys.append(canon)

    initial_statuses: dict[str, ModelArtifactStatus] = {
        k: resolve_model_status(k, app_root=app_root) for k in dedup_keys
    }
    to_download = [
        k for k in dedup_keys if (not skip_ready) or (not initial_statuses[k].is_ready)
    ]
    total_to_dl = len(to_download)

    for idx, key in enumerate(to_download, start=1):
        _check_cancelled(cancel_event)
        initial_statuses[key] = download_model(
            key,
            hf_model_repo=hf_model_repo,
            app_root=app_root,
            progress_cb=progress_cb,
            cancel_event=cancel_event,
            max_retries=max_retries,
            item_index=idx,
            item_total=total_to_dl,
            retry_backoff_s=retry_backoff_s,
            _prefer_structured=True,
        )

    return [initial_statuses[k] for k in dedup_keys]


def import_local_model(
    key: str,
    source_path: Path | str,
    app_root: Path | None = None,
) -> ModelArtifactStatus:
    """Validate and copy local model folder or file(s) into <models_dir>/<key>/."""
    spec = get_model_spec(key)
    src = Path(source_path).expanduser().resolve()
    if not src.exists():
        raise FileNotFoundError(f"导入路径不存在: {src}")

    target_dir = _get_models_root(app_root) / spec.key
    file_map: dict[str, Path] = {}

    if src.is_file():
        if src.name not in spec.required_files:
            raise ValueError(
                f"所选文件 '{src.name}' 不符合模型 '{spec.key}' 所需文件 {spec.required_files}"
            )
        if src.stat().st_size <= 0:
            raise ValueError(f"所选模型文件为空 (0 字节): {src}")
        parent_dir = src.parent
        missing: list[str] = []
        for fname in spec.required_files:
            cand = src if fname == src.name else parent_dir / fname
            if not cand.is_file():
                missing.append(fname)
            else:
                file_map[fname] = cand
        if missing:
            raise FileNotFoundError(
                f"模型 '{spec.key}' 同目录缺少配套文件: {', '.join(missing)}"
            )
    elif src.is_dir():
        missing = []
        for fname in spec.required_files:
            found = _find_file_in_source(src, fname, hf_subpath=spec.hf_subpath)
            if found is None:
                missing.append(fname)
            else:
                file_map[fname] = found
        if missing:
            raise FileNotFoundError(
                f"所选文件夹 '{src}' 缺少模型 '{spec.key}' 必要文件: {', '.join(missing)}"
            )
    else:
        raise ValueError(f"不支持的导入路径类型: {src}")

    _copy_and_verify_files(file_map, target_dir, spec.required_files)
    return resolve_model_status(spec.key, app_root=app_root)


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            try:
                total += fp.stat().st_size
            except OSError:
                pass
    return total


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def _safe_delete_path(target: Path, allowed_roots: tuple[Path, ...], app_root: Path | None) -> int:
    resolved = target.resolve()

    host_cache = (Path.home() / ".cache").resolve()
    if _is_relative_to(resolved, host_cache):
        raise RuntimeError(f"Refusing to delete inside host cache: {resolved}")

    bench_roots = [(get_app_root() / "bench" / "models").resolve()]
    if app_root is not None:
        bench_roots.append((Path(app_root) / "bench" / "models").resolve())
    for br in bench_roots:
        if _is_relative_to(resolved, br):
            raise RuntimeError(f"Refusing to delete inside bench/models: {resolved}")

    if not resolved.exists():
        return 0

    if not any(_is_relative_to(resolved, root) and resolved != root.resolve() for root in allowed_roots):
        raise RuntimeError(f"Refusing to delete outside allowed model/cache roots: {resolved}")

    freed = _dir_size_bytes(resolved)
    if resolved.is_dir():
        shutil.rmtree(resolved, ignore_errors=False)
    else:
        resolved.unlink(missing_ok=True)
    return freed


def _local_model_dir_candidates(models_root: Path, spec: ModelSpec) -> list[Path]:
    raw_names = [spec.key, *spec.aliases, spec.repo_id.replace("/", "_"), spec.repo_id.split("/")[-1]]
    seen: list[Path] = []
    for n in raw_names:
        if not n:
            continue
        cand = models_root / n
        if cand not in seen:
            seen.append(cand)
    return seen


def _app_hf_cache_dir(app_root: Path | None) -> Path:
    if app_root is not None:
        return Path(app_root) / "cache" / "huggingface" / "hub"
    return get_cache_dir() / "huggingface" / "hub"


def delete_model_artifacts(
    key: str,
    app_root: Path | None = None,
    *,
    delete_hf_cache: bool = True,
) -> int:
    """Delete a model's local artifacts ONLY from <models_dir> and <cache_dir>/huggingface/hub.

    Safely preserves shared HuggingFace repo caches (e.g. ``rhasspy/piper-voices`` or
    ``dagiaelgag/CallTranslator-Models``) when other sibling models sharing the same repo
    are still installed under ``<models_dir>``.
    """
    spec = get_model_spec(key)
    models_root = _get_models_root(app_root).resolve()
    hf_hub_root = _app_hf_cache_dir(app_root).resolve()
    allowed_roots = (models_root, hf_hub_root)

    # Identify sibling specs that share repo_id and are still genuinely ready locally or in HF cache
    spec_repos = set(_effective_repo_candidates(spec))
    sibling_repos_in_use: set[str] = set()
    for other_key, other_spec in ALL_MODEL_SPECS.items():
        if other_key == spec.key:
            continue
        other_repos = set(_effective_repo_candidates(other_spec))
        shared = spec_repos & other_repos
        if not shared:
            continue
        try:
            if resolve_model_status(other_key, app_root=app_root).is_ready:
                sibling_repos_in_use.update(shared)
        except Exception:
            continue

    shared_repo_dirs = {
        models_root / spec.repo_id.replace("/", "_"),
        models_root / spec.repo_id.split("/")[-1],
    }
    repo_shared_elsewhere = bool(sibling_repos_in_use)

    freed = 0
    for cand in _local_model_dir_candidates(models_root, spec):
        if repo_shared_elsewhere and cand in shared_repo_dirs and cand != (models_root / spec.key):
            continue
        if cand.exists():
            freed += _safe_delete_path(cand, allowed_roots, app_root)

    if delete_hf_cache and hf_hub_root.is_dir():
        for repo_id in _effective_repo_candidates(spec):
            if repo_id in sibling_repos_in_use:
                continue
            repo_cache = hf_hub_root / f"models--{repo_id.replace('/', '--')}"
            if repo_cache.exists():
                freed += _safe_delete_path(repo_cache, allowed_roots, app_root)
    return freed


def estimate_reclaimable_bytes(
    keep_keys: Iterable[str],
    app_root: Path | None = None,
) -> int:
    """Estimate bytes that cleanup_unused_models() would free inside <models_dir> & <cache_dir>."""
    keep_set = {get_model_spec(k).key for k in keep_keys if k in _SPEC_LOOKUP}
    kept_repos = {
        repo
        for k in keep_set
        for repo in _effective_repo_candidates(ALL_MODEL_SPECS[k])
    }

    models_root = _get_models_root(app_root)
    hf_hub_root = _app_hf_cache_dir(app_root)

    total = 0
    seen_paths: set[Path] = set()
    kept_local_dirs = {
        cand.resolve()
        for k in keep_set
        for cand in _local_model_dir_candidates(models_root, ALL_MODEL_SPECS[k])
    }

    for spec in ALL_MODEL_SPECS.values():
        if spec.key in keep_set:
            continue
        for cand in _local_model_dir_candidates(models_root, spec):
            rc = cand.resolve()
            if rc.exists() and rc not in kept_local_dirs and rc not in seen_paths:
                seen_paths.add(rc)
                total += _dir_size_bytes(rc)
        if hf_hub_root.is_dir():
            for repo_id in _effective_repo_candidates(spec):
                if repo_id in kept_repos:
                    continue
                rc = (hf_hub_root / f"models--{repo_id.replace('/', '--')}").resolve()
                if rc.exists() and rc not in seen_paths:
                    seen_paths.add(rc)
                    total += _dir_size_bytes(rc)
    return total


def cleanup_unused_models(
    keep_keys: Iterable[str],
    app_root: Path | None = None,
) -> dict[str, Any]:
    """Delete unused model directories ONLY inside <models_dir> and <cache_dir>/huggingface/hub.

    NEVER deletes anything under bench/models/ or host ~/.cache.
    """
    keep_set = {get_model_spec(k).key for k in keep_keys if k in _SPEC_LOOKUP}
    kept_repos = {
        repo
        for k in keep_set
        for repo in _effective_repo_candidates(ALL_MODEL_SPECS[k])
    }

    models_root = _get_models_root(app_root).resolve()
    hf_hub_root = _app_hf_cache_dir(app_root).resolve()
    allowed_roots = (models_root, hf_hub_root)
    kept_local_dirs = {
        cand.resolve()
        for k in keep_set
        for cand in _local_model_dir_candidates(models_root, ALL_MODEL_SPECS[k])
    }

    removed_keys: list[str] = []
    bytes_freed = 0

    for spec in ALL_MODEL_SPECS.values():
        if spec.key in keep_set:
            continue
        key_freed = 0
        for cand in _local_model_dir_candidates(models_root, spec):
            rc = cand.resolve()
            if rc.exists() and rc not in kept_local_dirs:
                key_freed += _safe_delete_path(rc, allowed_roots, app_root)
        if hf_hub_root.is_dir():
            for repo_id in _effective_repo_candidates(spec):
                if repo_id in kept_repos:
                    continue
                repo_cache = hf_hub_root / f"models--{repo_id.replace('/', '--')}"
                if repo_cache.exists():
                    key_freed += _safe_delete_path(repo_cache, allowed_roots, app_root)
        if key_freed > 0:
            removed_keys.append(spec.key)
            bytes_freed += key_freed

    return {
        "removed_keys": removed_keys,
        "bytes_freed": bytes_freed,
        "mb_freed": round(bytes_freed / (1024 * 1024), 2),
    }


def download_missing_models(
    keys_or_repos: Iterable[str] | None = None,
    app_root: Path | None = None,
    progress_callback=None,
) -> list[ModelArtifactStatus]:
    """Explicitly download missing Hugging Face artifacts ONLY when invoked by the user."""
    targets = list(keys_or_repos) if keys_or_repos is not None else [s.key for s in MODEL_SPECS]
    results: list[ModelArtifactStatus] = []
    try:
        for item in targets:
            st = resolve_model_status(item, app_root=app_root)
            if not st.is_ready:
                if progress_callback:
                    progress_callback(st.repo_id, "downloading")
                st = download_model(
                    st.key,
                    app_root=app_root,
                    progress_cb=lambda _k, msg, repo=st.repo_id: (
                        progress_callback(repo, msg) if progress_callback else None
                    ),
                )
            results.append(st)
    finally:
        configure_offline_env(True)
    return results
