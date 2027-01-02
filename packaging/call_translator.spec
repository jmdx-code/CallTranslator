# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir specification for CallTranslator Light Shell (Zero-PyTorch, ONNX DirectML + Vulkan)."""

from __future__ import annotations

from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

PROJECT_ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

datas = [
    (str(PROJECT_ROOT / "NOTICE.md"), "."),
    (str(PROJECT_ROOT / "assets" / "icon.ico"), "assets"),
    (str(PROJECT_ROOT / "assets" / "icon.png"), "assets"),
]
_silero_asset = PROJECT_ROOT / "assets" / "silero_vad.onnx"
if _silero_asset.is_file():
    datas.append((str(_silero_asset), "assets"))

# Lightweight pure-ONNX / CPU TTS data assets (Piper, Kokoro, eSpeak, pykakasi)
for _pkg_data in ("piper_tts", "kokoro_onnx", "espeakng_loader", "phonemizer", "pykakasi"):
    try:
        datas += collect_data_files(_pkg_data)
    except Exception:
        pass

# Package metadata needed at runtime & compliance audit (zero PyTorch!)
_METADATA_PKGS = [
    "huggingface-hub",
    "onnxruntime-directml",
    "onnxruntime",
    "sounddevice",
    "soundfile",
    "soxr",
    "PyAudioWPatch",
    "RapidFuzz",
    "PySide6-Essentials",
    "shiboken6",
    "numpy",
    "piper-tts",
    "kokoro-onnx",
    "espeakng-loader",
    "phonemizer",
    "pykakasi",
    "jaconv",
    "tqdm",
    "filelock",
    "packaging",
    "PyYAML",
]
for _pkg in _METADATA_PKGS:
    try:
        datas += copy_metadata(_pkg)
    except Exception:
        pass

# Native DLLs / shared libraries (lightweight ONNX DirectML + audio I/O only)
binaries = []
for _dyn_pkg in (
    "onnxruntime",
    "sounddevice",
    "_sounddevice_data",
    "soundfile",
    "_soundfile_data",
    "soxr",
    "piper_tts",
    "espeakng_loader",
):
    try:
        binaries += collect_dynamic_libs(_dyn_pkg)
    except Exception:
        pass

# Hidden imports (exclude legacy PyTorch-only myanmar_asr module; explicitly include all 63 isolated packs)
hiddenimports = [
    m for m in collect_submodules("call_translator")
    if m != "call_translator.engines.myanmar_asr"
]
for _pack_mod in collect_submodules("call_translator.languages.packs"):
    if _pack_mod not in hiddenimports:
        hiddenimports.append(_pack_mod)
for _piper_mod in collect_submodules("piper_tts"):
    if _piper_mod not in hiddenimports:
        hiddenimports.append(_piper_mod)
hiddenimports += [
    "_portaudiowpatch",
    "pyaudiowpatch",
    "sounddevice",
    "_sounddevice_data",
    "soundfile",
    "_soundfile_data",
    "soxr",
    "onnxruntime",
    "huggingface_hub",
    "rapidfuzz",
    "rapidfuzz.fuzz",
    "piper_tts",
    "kokoro_onnx",
    "espeakng_loader",
    "phonemizer",
    "pykakasi",
    "jaconv",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
]

# Strictly exclude PyTorch/CUDA/transformers bloat AND all Chinese-origin packages
excludes = [
    # Heavy ML stacks replaced by pure ONNX Runtime + llama-server Vulkan
    "torch",
    "torchaudio",
    "torchvision",
    "transformers",
    "f5_tts",
    "f5_myanmar_tts",
    "vocos",
    "faster_whisper",
    "ctranslate2",
    "silero_vad",
    "safetensors",
    "sentencepiece",
    "tokenizers",
    "einops",
    "ema_pytorch",
    "x_transformers",
    "torchdiffeq",
    "cached_path",
    "kernels",
    "av",
    "librosa",
    "numba",
    "llvmlite",
    "scipy",
    "sklearn",
    "scikit-learn",
    "sympy",
    "mpmath",
    "botocore",
    "boto3",
    "s3transfer",
    # Forbidden Chinese-origin optional libraries
    "rjieba",
    "pypinyin",
    "jieba",
    "zhon",
    "cn2an",
    "modelscope",
    "funasr",
    "paddleocr",
    "paddlepaddle",
    "paddle",
    "dashscope",
    "baidubce",
    "erniebot",
    "zhipuai",
    "qianfan",
    "spark_ai_python",
    "sherpa_onnx",
    "sherpa-onnx",
    # Unused GUI/test/plotting bloat
    "matplotlib",
    "pydub",
    "tkinter",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtWebEngineQuick",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.Qt3DInput",
    "PySide6.Qt3DLogic",
    "PySide6.Qt3DAnimation",
    "PySide6.Qt3DExtras",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.QtCharts",
    "PySide6.QtDataVisualization",
    "pytest",
    "_pytest",
]

a = Analysis(
    [str(PROJECT_ROOT / "app.py")],
    pathex=[str(SRC_DIR)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=1,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="CallTranslator",
    icon=str(PROJECT_ROOT / "assets" / "icon.ico"),
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=True,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="CallTranslator",
)
