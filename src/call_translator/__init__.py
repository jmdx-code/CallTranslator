"""Purely local, API-free real-time multilingual voice call translator."""

from __future__ import annotations

import json

from .core.portable import bootstrap_portable_env, get_app_dir

bootstrap_portable_env()


def _resolve_version() -> str:
    version_file = get_app_dir() / "version.json"
    if version_file.is_file():
        try:
            raw = json.loads(version_file.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                ver = str(raw.get("version", "")).strip()
                if ver:
                    return ver
        except Exception:
            pass
    return "0.4.9"


__version__ = _resolve_version()
__all__ = ["__version__"]
