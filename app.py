"""Unified workspace & packaged executable launcher for CallTranslator."""

from __future__ import annotations

import sys
from pathlib import Path


def _ensure_src_on_path() -> None:
    if getattr(sys, "frozen", False):
        return
    src_dir = Path(__file__).resolve().parent / "src"
    if src_dir.is_dir():
        src_str = str(src_dir)
        if src_str not in sys.path:
            sys.path.insert(0, src_str)


_ensure_src_on_path()

from call_translator.core.portable import bootstrap_portable_env  # noqa: E402

bootstrap_portable_env()

from call_translator.__main__ import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
