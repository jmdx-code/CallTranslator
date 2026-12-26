"""Pytest session/function isolation fixtures preventing host APPDATA or repo-root writes."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from call_translator.core.portable import bootstrap_portable_env, is_strict_portable_mode

_ISOLATED_ENV_KEYS: tuple[str, ...] = (
    "CALL_TRANSLATOR_PORTABLE_ROOT",
    "CALL_TRANSLATOR_STRICT_PORTABLE",
    "CALL_TRANSLATOR_DATA_DIR",
    "CALL_TRANSLATOR_MODELS_DIR",
    "CALL_TRANSLATOR_CACHE_DIR",
    "CALL_TRANSLATOR_KEEP_SYSTEM_TMP",
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR",
    "NUMBA_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "TMPDIR",
    "TEMP",
    "TMP",
)


@pytest.fixture(autouse=True)
def _isolate_call_translator_dirs(tmp_path: Path):
    """Redirect data/cache dirs into tmp_path during tests and restore env on teardown."""
    saved = {k: os.environ.get(k) for k in _ISOLATED_ENV_KEYS}
    try:
        if not is_strict_portable_mode():
            if not os.environ.get("CALL_TRANSLATOR_DATA_DIR"):
                os.environ["CALL_TRANSLATOR_DATA_DIR"] = str(tmp_path / "_pytest_data")
            if not os.environ.get("CALL_TRANSLATOR_CACHE_DIR"):
                os.environ["CALL_TRANSLATOR_CACHE_DIR"] = str(tmp_path / "_pytest_cache")
        bootstrap_portable_env(ensure_dirs=True)
        yield
    finally:
        for key, prev in saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev
