"""Zero-leak portable root resolution, early environment lockouts, and isolation auditing."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

_HF_ENV_VARS: tuple[str, ...] = (
    "HF_HOME",
    "HF_HUB_CACHE",
    "HUGGINGFACE_HUB_CACHE",
    "TRANSFORMERS_CACHE",
)

_RUNTIME_CACHE_VARS: tuple[str, ...] = (
    "TORCH_HOME",
    "TORCH_EXTENSIONS_DIR",
    "NUMBA_CACHE_DIR",
    "TRITON_CACHE_DIR",
    "XDG_CACHE_HOME",
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
)

_TMP_ENV_VARS: tuple[str, ...] = ("TMPDIR", "TEMP", "TMP")


@dataclass(slots=True)
class PortableIsolationResult:
    """Result of auditing runtime cache & data directory isolation."""

    ok: bool
    issues: list[str] = field(default_factory=list)
    portable_root: Path = field(default_factory=Path)
    data_dir: Path = field(default_factory=Path)
    models_dir: Path = field(default_factory=Path)
    cache_dir: Path = field(default_factory=Path)


def is_strict_portable_mode() -> bool:
    """Return True when running frozen or explicitly locked into strict portable mode."""
    return (
        bool(getattr(sys, "frozen", False))
        or bool(os.environ.get("CALL_TRANSLATOR_PORTABLE_ROOT", "").strip())
        or os.environ.get("CALL_TRANSLATOR_STRICT_PORTABLE", "").strip() == "1"
    )


def get_app_dir() -> Path:
    """Return the application directory (frozen executable dir or dev workspace root)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists() or (parent / "bench").exists():
            return parent
    return here.parents[3]


def get_portable_root() -> Path:
    """Return the portable root containing app/, data/, models/, and cache/."""
    env_root = os.environ.get("CALL_TRANSLATOR_PORTABLE_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        parent = exe_dir.parent
        if (
            exe_dir.name.lower() == "app"
            or any((parent / sub).is_dir() for sub in ("data", "models", "cache"))
            or (parent / ".portable").is_file()
        ):
            return parent
        return exe_dir

    return get_app_dir()


def get_data_dir() -> Path:
    """Return the persistent user data directory (never %APPDATA% or ~/.config)."""
    override = os.environ.get("CALL_TRANSLATOR_DATA_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return get_portable_root() / "data"


def get_models_dir() -> Path:
    """Return the portable AI models directory (<portable_root>/models)."""
    override = os.environ.get("CALL_TRANSLATOR_MODELS_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return get_portable_root() / "models"


def get_cache_dir() -> Path:
    """Return the portable runtime cache directory (<portable_root>/cache)."""
    override = os.environ.get("CALL_TRANSLATOR_CACHE_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return get_portable_root() / "cache"


def bootstrap_portable_env(*, ensure_dirs: bool = True, strict: bool | None = None) -> Path:
    """Lock runtime cache and temp environment variables inside <portable_root>/cache.

    Must run BEFORE importing torch, torchaudio, transformers, huggingface_hub, numba,
    faster_whisper, onnxruntime, or PySide6.

    In strict portable mode (frozen EXE, CALL_TRANSLATOR_PORTABLE_ROOT, or
    CALL_TRANSLATOR_STRICT_PORTABLE=1), HuggingFace cache variables are also locked
    strictly inside <cache_dir>/huggingface so host ~/.cache/huggingface is never read
    or written. In non-strict dev checkouts, HF cache variables are left untouched
    when unset so existing dev-cached models remain readable without re-downloading.
    """
    portable_root = get_portable_root()
    data_dir = get_data_dir()
    models_dir = get_models_dir()
    cache_dir = get_cache_dir()
    strict_mode = is_strict_portable_mode() if strict is None else bool(strict)

    torch_dir = cache_dir / "torch"
    torch_ext_dir = torch_dir / "extensions"
    numba_dir = cache_dir / "numba"
    triton_dir = cache_dir / "triton"
    xdg_cache_dir = cache_dir / "xdg" / "cache"
    xdg_data_dir = cache_dir / "xdg" / "data"
    xdg_config_dir = cache_dir / "xdg" / "config"
    tmp_dir = cache_dir / "tmp"

    os.environ["TORCH_HOME"] = str(torch_dir)
    os.environ["TORCH_EXTENSIONS_DIR"] = str(torch_ext_dir)
    os.environ["NUMBA_CACHE_DIR"] = str(numba_dir)
    os.environ["TRITON_CACHE_DIR"] = str(triton_dir)
    os.environ["XDG_CACHE_HOME"] = str(xdg_cache_dir)
    os.environ["XDG_DATA_HOME"] = str(xdg_data_dir)
    os.environ["XDG_CONFIG_HOME"] = str(xdg_config_dir)

    if os.environ.get("CALL_TRANSLATOR_KEEP_SYSTEM_TMP", "").strip() != "1":
        tmp_str = str(tmp_dir)
        for var in _TMP_ENV_VARS:
            os.environ[var] = tmp_str

    hf_home = cache_dir / "huggingface"
    hf_hub_cache = hf_home / "hub"
    if strict_mode:
        os.environ["HF_HOME"] = str(hf_home)
        os.environ["HF_HUB_CACHE"] = str(hf_hub_cache)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf_hub_cache)
        os.environ["TRANSFORMERS_CACHE"] = str(hf_hub_cache)

    if ensure_dirs:
        dirs_to_create: list[Path] = [
            cache_dir,
            torch_dir,
            torch_ext_dir,
            numba_dir,
            triton_dir,
            xdg_cache_dir,
            xdg_data_dir,
            xdg_config_dir,
        ]
        if os.environ.get("CALL_TRANSLATOR_KEEP_SYSTEM_TMP", "").strip() != "1":
            dirs_to_create.append(tmp_dir)
        if strict_mode:
            dirs_to_create.extend([data_dir, models_dir, hf_home, hf_hub_cache])
        elif any(
            os.environ.get(k, "").strip()
            for k in ("CALL_TRANSLATOR_DATA_DIR", "CALL_TRANSLATOR_MODELS_DIR")
        ):
            dirs_to_create.extend([data_dir, models_dir])

        for d in dirs_to_create:
            d.mkdir(parents=True, exist_ok=True)

    return portable_root


def _forbidden_host_prefixes() -> list[tuple[str, Path]]:
    prefixes: list[tuple[str, Path]] = []
    home = Path.home().resolve()
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        prefixes.append(("%APPDATA%", Path(appdata).resolve()))
    prefixes.append(("~/AppData/Roaming", (home / "AppData" / "Roaming").resolve()))
    prefixes.append(("~/.cache", (home / ".cache").resolve()))
    prefixes.append(("~/.config", (home / ".config").resolve()))
    return prefixes


def _is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except ValueError:
        return False


def audit_portable_isolation(
    portable_root: Path | None = None,
    *,
    strict: bool | None = None,
) -> PortableIsolationResult:
    """Verify data and cache directories/env vars stay inside portable_root/cache_dir without leaking."""
    root = (portable_root or get_portable_root()).resolve()
    data_dir = get_data_dir().resolve()
    models_dir = get_models_dir().resolve()
    cache_dir = get_cache_dir().resolve()
    strict_mode = is_strict_portable_mode() if strict is None else bool(strict)

    issues: list[str] = []
    forbidden = _forbidden_host_prefixes()

    for label, path in (("data_dir", data_dir), ("models_dir", models_dir), ("cache_dir", cache_dir)):
        for prefix_name, prefix_path in forbidden:
            if _is_relative_to(path, prefix_path):
                issues.append(f"{label} points inside forbidden host path {prefix_name}: {path}")

    env_vars_to_check: list[str] = list(_RUNTIME_CACHE_VARS)
    if os.environ.get("CALL_TRANSLATOR_KEEP_SYSTEM_TMP", "").strip() != "1":
        env_vars_to_check.extend(_TMP_ENV_VARS)
    if strict_mode:
        env_vars_to_check.extend(_HF_ENV_VARS)

    for var in env_vars_to_check:
        raw = os.environ.get(var, "").strip()
        if not raw:
            issues.append(f"{var} is unset")
            continue
        resolved = Path(raw).expanduser().resolve()
        for prefix_name, prefix_path in forbidden:
            if _is_relative_to(resolved, prefix_path):
                issues.append(f"{var} leaks into {prefix_name}: {resolved}")
        if not (_is_relative_to(resolved, cache_dir) or _is_relative_to(resolved, root)):
            issues.append(f"{var} resolves outside cache_dir ({cache_dir}) and portable_root ({root}): {resolved}")

    return PortableIsolationResult(
        ok=not issues,
        issues=issues,
        portable_root=root,
        data_dir=data_dir,
        models_dir=models_dir,
        cache_dir=cache_dir,
    )
