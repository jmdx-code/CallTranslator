# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller --onedir specification for CallTranslator (Windows x64 + CUDA + PySide6)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

PROJECT_ROOT = Path(SPECPATH).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"

def _find_silero_vad_onnx() -> Path:
    candidates: list[Path] = [
        PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "silero_vad" / "data" / "silero_vad.onnx",
        PROJECT_ROOT / "assets" / "silero_vad.onnx",
    ]
    spec = importlib.util.find_spec("silero_vad")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / "data" / "silero_vad.onnx")
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("silero_vad.onnx not found in .venv or silero_vad package data")

_SILERO_ONNX_PATH = _find_silero_vad_onnx()

datas = [
    (str(PROJECT_ROOT / "NOTICE.md"), "."),
    (str(PROJECT_ROOT / "assets" / "icon.ico"), "assets"),
    (str(PROJECT_ROOT / "assets" / "icon.png"), "assets"),
    (str(_SILERO_ONNX_PATH), "assets"),
]

# Runtime package data assets
datas += collect_data_files("silero_vad")
datas += collect_data_files("faster_whisper")
datas += collect_data_files(
    "f5_tts",
    excludes=[
        "**/runtime/**",
        "**/eval/**",
        "**/train/**",
        "**/*.wav",
        "**/*.flac",
        "**/*.sh",
        "**/*.toml",
    ],
)
datas += collect_data_files("f5_myanmar_tts")
datas += collect_data_files("vocos")
datas += collect_data_files("kernels")
datas += collect_data_files("librosa")

# Package metadata required at runtime by transformers / huggingface_hub / torch / compliance audit
_METADATA_PKGS = [
    "transformers",
    "tokenizers",
    "huggingface-hub",
    "kernels",
    "torch",
    "torchaudio",
    "safetensors",
    "silero-vad",
    "faster-whisper",
    "ctranslate2",
    "f5-myanmar-tts",
    "f5-tts",
    "vocos",
    "onnxruntime",
    "onnxruntime-gpu",
    "sounddevice",
    "soundfile",
    "soxr",
    "PyAudioWPatch",
    "RapidFuzz",
    "PySide6-Essentials",
    "shiboken6",
    "numpy",
    "scipy",
    "sentencepiece",
    "einops",
    "ema-pytorch",
    "x-transformers",
    "torchdiffeq",
    "cached_path",
    "tqdm",
    "filelock",
    "regex",
    "packaging",
    "PyYAML",
]
for _pkg in _METADATA_PKGS:
    datas += copy_metadata(_pkg)

_OPTIONAL_METADATA_PKGS = [
    "piper-tts",
    "kokoro-onnx",
    "espeakng-loader",
    "pykakasi",
    "phonemizer",
    "jaconv",
    "segments",
    "csvw",
    "language-tags",
    "rdflib",
    "pathvalidate",
    "attrs",
    "dlinfo",
    "joblib",
    "deprecated",
]
for _opt_pkg in _OPTIONAL_METADATA_PKGS:
    try:
        datas += copy_metadata(_opt_pkg)
    except Exception:
        pass

# Native DLLs / shared libraries
binaries = []
binaries += collect_dynamic_libs("ctranslate2")
binaries += collect_dynamic_libs("onnxruntime")
binaries += collect_dynamic_libs("sounddevice")
binaries += collect_dynamic_libs("_sounddevice_data")
binaries += collect_dynamic_libs("_soundfile_data")
binaries += collect_dynamic_libs("soxr")
binaries += collect_dynamic_libs("av")
binaries += collect_dynamic_libs("kernels")

# Hidden imports (dynamic / lazy-loaded modules)
hiddenimports = []
hiddenimports += collect_submodules("call_translator")

# R4 CPU TTS runtime data, DLLs, and submodules (Piper ONNX, Kokoro-82M ONNX, pykakasi, phonemizer)
_TTS_RUNTIME_MODULES = (
    "piper_tts",
    "piper",
    "kokoro_onnx",
    "espeakng_loader",
    "pykakasi",
    "phonemizer",
    "jaconv",
    "segments",
    "csvw",
    "language_tags",
    "rdflib",
    "pathvalidate",
    "attrs",
    "dlinfo",
    "joblib",
    "deprecated",
)
for _tts_mod in _TTS_RUNTIME_MODULES:
    if importlib.util.find_spec(_tts_mod) is not None:
        if _tts_mod == "piper_tts":
            datas += collect_data_files(_tts_mod, excludes=["**/train/**"])
            binaries += collect_dynamic_libs(_tts_mod)
            hiddenimports += collect_submodules(
                _tts_mod,
                filter=lambda name: not name.startswith("piper_tts.train"),
            )
        else:
            datas += collect_data_files(_tts_mod)
            binaries += collect_dynamic_libs(_tts_mod)
            hiddenimports += collect_submodules(_tts_mod)
hiddenimports += [
    "_portaudiowpatch",
    "pyaudiowpatch",
    "sounddevice",
    "_sounddevice_data",
    "soundfile",
    "_soundfile_data",
    "soxr",
    "faster_whisper",
    "ctranslate2",
    "av",
    "f5_tts",
    "f5_tts.device_utils",
    "f5_tts.infer",
    "f5_tts.infer.utils_infer",
    "f5_tts.model",
    "f5_tts.model.cfm",
    "f5_tts.model.modules",
    "f5_tts.model.utils",
    "f5_tts.model.backbones",
    "f5_tts.model.backbones.dit",
    "f5_tts.model.backbones.mmdit",
    "f5_tts.model.backbones.unett",
    "f5_myanmar_tts",
    "vocos",
    "vocos.pretrained",
    "vocos.models",
    "vocos.feature_extractors",
    "vocos.heads",
    "vocos.modules",
    "vocos.spectral_ops",
    "sentencepiece",
    "tokenizers",
    "safetensors",
    "safetensors.torch",
    "huggingface_hub",
    "rapidfuzz",
    "rapidfuzz.fuzz",
    "einops",
    "ema_pytorch",
    "x_transformers",
    "torchdiffeq",
    "cached_path",
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "transformers.generation",
    "transformers.modeling_utils",
    "transformers.tokenization_utils_base",
    "transformers.tokenization_utils_fast",
    "transformers.tokenization_utils_sentencepiece",
]
hiddenimports += collect_submodules("transformers.models.auto")
hiddenimports += collect_submodules("transformers.models.encoder_decoder")
hiddenimports += collect_submodules("transformers.models.m2m_100")
hiddenimports += collect_submodules("transformers.models.nllb")
hiddenimports += collect_submodules("transformers.models.vits")
hiddenimports += collect_submodules("kernels")

# Strictly exclude Chinese-origin optional libraries, unused heavy toolkits, and PySide6 bloat
excludes = [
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
    "matplotlib",
    "pydub",
    "f5_tts.model.trainer",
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
    "transformers.models.paddleocr_vl",
    "transformers.models.qianfan_ocr",
    "einops.layers.paddle",
    "einops.layers._paddle",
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
    module_collection_mode={
        "x_transformers": "pyz+py",
        "assoc_scan": "pyz+py",
        "einops": "pyz+py",
        "encodec": "pyz+py",
        "f5_tts": "pyz+py",
        "f5_myanmar_tts": "pyz+py",
        "vocos": "pyz+py",
        "ema_pytorch": "pyz+py",
        "torchdiffeq": "pyz+py",
    },
    optimize=0,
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
