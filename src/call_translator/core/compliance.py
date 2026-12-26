"""Zero-Chinese-dependency F5 stubbing, torchaudio->soundfile patching, and compliance auditor."""

from __future__ import annotations

import ast
import importlib.metadata
import os
import sys
import types
from pathlib import Path
from typing import Iterable

from .config import get_app_root
from .portable import audit_portable_isolation, is_strict_portable_mode
from .types import ComplianceAuditResult

FORBIDDEN_PACKAGES: frozenset[str] = frozenset(
    {
        "modelscope",
        "funasr",
        "pypinyin",
        "rjieba",
        "jieba",
        "zhon",
        "cn2an",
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
    }
)

# Constructed via concatenation so static text scans of compliance.py never self-trigger.
FORBIDDEN_CODE_PATTERNS: tuple[str, ...] = (
    "hf-" + "mirror.com",
    "tuna." + "tsinghua.edu.cn",
    "mirrors." + "aliyun.com",
    "mirrors." + "ustc.edu.cn",
    "dashscope." + "aliyuncs.com",
    "PROCESS_" + "LOOPBACK",
    "AudioClient" + "ActivationType",
)

REQUIRED_STUB_MODULES: tuple[str, ...] = (
    "f5_tts.model.trainer",
    "matplotlib",
    "matplotlib.pylab",
    "matplotlib.pyplot",
    "pydub",
    "rjieba",
    "pypinyin",
)


def _norm_pkg_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def ensure_std_streams() -> None:
    """Guard sys.stdout/sys.stderr in PyInstaller --windowed/frozen mode.

    1. Replaces None streams (e.g. --windowed with no parent pipe) with UTF-8 devnull.
    2. Reconfigures existing TextIOWrapper streams (e.g. cp936/gbk piped stdout under
       PyInstaller runw.exe) to UTF-8 with errors='replace' so non-GBK characters such as
       '®' in Windows audio device names never raise UnicodeEncodeError.
    """
    import io

    for attr in ("stdout", "stderr"):
        stream = getattr(sys, attr, None)
        if stream is None:
            setattr(sys, attr, open(os.devnull, "w", encoding="utf-8", errors="replace"))
            continue
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
                continue
            except Exception:
                pass
        enc = str(getattr(stream, "encoding", "") or "").lower()
        if (
            enc not in ("", "utf-8", "utf8")
            and hasattr(stream, "buffer")
            and type(stream).__module__.startswith("io")
        ):
            try:
                setattr(
                    sys,
                    attr,
                    io.TextIOWrapper(
                        stream.buffer,
                        encoding="utf-8",
                        errors="replace",
                        line_buffering=bool(getattr(stream, "line_buffering", True)),
                    ),
                )
            except Exception:
                pass


def configure_offline_env(offline: bool = True) -> None:
    """Toggle strict HuggingFace/Transformers offline mode environment variables."""
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    else:
        os.environ.pop("HF_HUB_OFFLINE", None)
        os.environ.pop("TRANSFORMERS_OFFLINE", None)


def _make_noop_callable(*_args, **_kwargs):
    return None


def install_f5_stubs() -> None:
    """Install lightweight in-memory stubs and patch torchaudio I/O before importing f5_tts.

    Must execute before `import f5_tts` or `import f5_myanmar_tts` so zero Chinese-origin
    libraries (`rjieba`, `pypinyin`) or plotting/pydub bloat are imported, and `torchaudio.load`/
    `torchaudio.save` route through `soundfile` (bypassing Python 3.14 missing `torchcodec`).
    """
    # 1. f5_tts.model.trainer stub (avoid importing Trainer dependencies)
    trainer_mod = types.ModuleType("f5_tts.model.trainer")
    trainer_mod.Trainer = object
    sys.modules["f5_tts.model.trainer"] = trainer_mod

    # 2. matplotlib stubs
    mpl_mod = types.ModuleType("matplotlib")
    mpl_mod.__path__ = []
    mpl_mod.use = _make_noop_callable

    pylab_mod = types.ModuleType("matplotlib.pylab")
    pylab_mod.use = _make_noop_callable
    pylab_mod.figure = _make_noop_callable
    pylab_mod.subplots = lambda *a, **k: (None, None)
    pylab_mod.savefig = _make_noop_callable
    pylab_mod.close = _make_noop_callable
    pylab_mod.imshow = _make_noop_callable
    pylab_mod.plot = _make_noop_callable

    pyplot_mod = types.ModuleType("matplotlib.pyplot")
    pyplot_mod.use = _make_noop_callable
    pyplot_mod.figure = _make_noop_callable
    pyplot_mod.subplots = lambda *a, **k: (None, None)
    pyplot_mod.savefig = _make_noop_callable
    pyplot_mod.close = _make_noop_callable
    pyplot_mod.imshow = _make_noop_callable
    pyplot_mod.plot = _make_noop_callable

    mpl_mod.pylab = pylab_mod
    mpl_mod.pyplot = pyplot_mod
    sys.modules["matplotlib"] = mpl_mod
    sys.modules["matplotlib.pylab"] = pylab_mod
    sys.modules["matplotlib.pyplot"] = pyplot_mod

    # 3. pydub stub
    pydub_mod = types.ModuleType("pydub")
    pydub_mod.AudioSegment = object
    silence_mod = types.ModuleType("pydub.silence")
    silence_mod.detect_nonsilent = lambda *a, **k: []
    silence_mod.split_on_silence = lambda *a, **k: []
    pydub_mod.silence = silence_mod
    sys.modules["pydub"] = pydub_mod
    sys.modules["pydub.silence"] = silence_mod

    # 4. rjieba stub
    rjieba_mod = types.ModuleType("rjieba")
    rjieba_mod.cut = lambda s, *a, **k: iter(list(s))
    rjieba_mod.lcut = lambda s, *a, **k: list(s)
    sys.modules["rjieba"] = rjieba_mod

    # 5. pypinyin stub
    pypinyin_mod = types.ModuleType("pypinyin")
    pypinyin_mod.lazy_pinyin = lambda x, **kw: list(x)
    pypinyin_mod.Style = type("Style", (), {"TONE3": 0, "NORMAL": 1})
    sys.modules["pypinyin"] = pypinyin_mod

    # 6. Patch torchaudio.load and torchaudio.save to soundfile (only when torch/torchaudio are installed)
    try:
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
    except ImportError:
        return

    if not getattr(torchaudio.load, "_call_translator_sf_patched", False):
        def _sf_torchaudio_load(
            uri,
            frame_offset: int = 0,
            num_frames: int = -1,
            normalize: bool = True,
            channels_first: bool = True,
            format=None,
            buffer_size: int = 4096,
            backend=None,
        ):
            target = os.fspath(uri) if isinstance(uri, (str, os.PathLike)) else uri
            data, sr = sf.read(target, dtype="float32", always_2d=True)
            if frame_offset and frame_offset > 0:
                data = data[int(frame_offset) :]
            if num_frames is not None and num_frames >= 0:
                data = data[: int(num_frames)]
            arr = data.T.copy() if channels_first else data.copy()
            return torch.from_numpy(arr), int(sr)

        _sf_torchaudio_load._call_translator_sf_patched = True  # type: ignore[attr-defined]
        torchaudio.load = _sf_torchaudio_load

    if not getattr(torchaudio.save, "_call_translator_sf_patched", False):
        def _sf_torchaudio_save(
            uri,
            src,
            sample_rate: int,
            channels_first: bool = True,
            format=None,
            encoding=None,
            bits_per_sample=None,
            buffer_size: int = 4096,
            backend=None,
            compression=None,
        ):
            target = os.fspath(uri) if isinstance(uri, (str, os.PathLike)) else uri
            if isinstance(src, torch.Tensor):
                arr = src.detach().cpu().to(torch.float32).numpy()
            else:
                arr = np.asarray(src, dtype=np.float32)
            if arr.ndim == 2 and channels_first:
                arr = arr.T
            sf.write(target, arr, int(sample_rate))

        _sf_torchaudio_save._call_translator_sf_patched = True  # type: ignore[attr-defined]
        torchaudio.save = _sf_torchaudio_save


def _iter_project_files(root: Path) -> Iterable[Path]:
    src_dir = root / "src"
    if src_dir.exists():
        yield from sorted(src_dir.rglob("*.py"))
    app_py = root / "app.py"
    if app_py.exists():
        yield app_py
    pkg_dir = root / "packaging"
    if pkg_dir.exists():
        for ext in ("*.py", "*.spec", "*.ps1", "*.bat"):
            yield from sorted(pkg_dir.rglob(ext))


def _scan_python_ast(path: Path, rel_label: str) -> list[str]:
    violations: list[str] = []
    source = path.read_text(encoding="utf-8", errors="replace")
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError as exc:
        return [f"{rel_label}: SyntaxError ({exc})"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = _norm_pkg_name(alias.name.split(".")[0])
                if top in FORBIDDEN_PACKAGES:
                    violations.append(f"{rel_label}:{node.lineno}: forbidden import '{alias.name}'")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = _norm_pkg_name(node.module.split(".")[0])
            if top in FORBIDDEN_PACKAGES:
                violations.append(f"{rel_label}:{node.lineno}: forbidden import from '{node.module}'")
    return violations


def audit_environment(
    project_root: Path | None = None,
    check_stubs: bool = True,
) -> ComplianceAuditResult:
    """Audit installed distributions, project source code, and runtime compliance stubs."""
    root = project_root or get_app_root()

    # 1. Installed distributions check
    forbidden_pkgs: list[str] = []
    for dist in importlib.metadata.distributions():
        meta = dist.metadata
        raw_name = (meta.get("Name") if meta is not None else None) or ""
        norm_name = _norm_pkg_name(raw_name)
        if norm_name in FORBIDDEN_PACKAGES and raw_name not in forbidden_pkgs:
            forbidden_pkgs.append(raw_name)
    forbidden_pkgs.sort()

    # 2. Scoped source AST + pattern scan (src/, app.py, packaging/)
    source_violations: list[str] = []
    for fpath in _iter_project_files(root):
        try:
            rel = str(fpath.relative_to(root))
        except ValueError:
            rel = str(fpath)
        if fpath.suffix.lower() == ".py":
            source_violations.extend(_scan_python_ast(fpath, rel))
        content = fpath.read_text(encoding="utf-8", errors="replace")
        for pat in FORBIDDEN_CODE_PATTERNS:
            if pat in content:
                source_violations.append(f"{rel}: forbidden pattern '{pat}'")

    # 3. Runtime sys.modules stub check
    stub_issues: list[str] = []
    if check_stubs:
        for mod_name in REQUIRED_STUB_MODULES:
            mod = sys.modules.get(mod_name)
            if mod is None:
                stub_issues.append(f"{mod_name}: not installed in sys.modules")
            elif getattr(mod, "__file__", None) is not None:
                stub_issues.append(
                    f"{mod_name}: bound to real file '{getattr(mod, '__file__', '')}' instead of in-memory stub"
                )

    offline_ready = (
        os.environ.get("HF_HUB_OFFLINE") == "1"
        and os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    )

    portable_issues: list[str] = []
    if is_strict_portable_mode():
        iso = audit_portable_isolation(strict=True)
        if not iso.ok:
            portable_issues = list(iso.issues)

    ok = not forbidden_pkgs and not source_violations and not stub_issues and not portable_issues
    return ComplianceAuditResult(
        ok=ok,
        forbidden_packages=forbidden_pkgs,
        source_violations=source_violations,
        stub_issues=stub_issues,
        offline_env_ready=offline_ready,
        portable_issues=portable_issues,
    )
