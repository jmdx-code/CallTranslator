"""One-click modelless portable release assembler, delta patch builder, and manifest generator."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CHUNK_SIZE = 65536


def _repo_root_from_script() -> Path:
    return Path(__file__).resolve().parent.parent


def _resolve_default_version(repo_root: Path) -> str:
    init_py = repo_root / "src" / "call_translator" / "__init__.py"
    if init_py.is_file():
        text = init_py.read_text(encoding="utf-8", errors="replace")
        m = re.search(r'return\s+"(\d+\.\d+\.\d+)"', text)
        if m:
            return m.group(1)
    return "0.2.0"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().lower()


def find_silero_vad_onnx(repo_root: Path | None = None) -> Path | None:
    """Locate silero_vad.onnx from .venv or installed silero_vad package without importing torch."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(repo_root / "assets" / "silero_vad.onnx")
        candidates.extend(
            repo_root.glob(".venv/Lib/site-packages/silero_vad/data/silero_vad.onnx")
        )
    spec = importlib.util.find_spec("silero_vad")
    if spec is not None and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            candidates.append(Path(loc) / "data" / "silero_vad.onnx")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def find_windows_csc_exe() -> Path | None:
    """Locate built-in Windows .NET Framework csc.exe compiler (zero external SDK required)."""
    if sys.platform != "win32":
        return None
    windir = Path(os.environ.get("WINDIR") or r"C:\Windows")
    for arch in ("Framework64", "Framework"):
        cand = windir / "Microsoft.NET" / arch / "v4.0.30319" / "csc.exe"
        if cand.is_file():
            return cand
    found = shutil.which("csc")
    return Path(found) if found else None


def build_root_launcher_exe(
    out_exe: Path,
    *,
    repo_root: Path,
    version: str,
) -> Path | None:
    """Compile packaging/launcher.cs into a lightweight ~15 KB zero-console GUI CallTranslator.exe."""
    launcher_cs = repo_root / "packaging" / "launcher.cs"
    if not launcher_cs.is_file():
        return None
    csc = find_windows_csc_exe()
    if csc is None:
        return None

    clean_ver = str(version).strip().lstrip("vV")
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)", clean_ver)
    asm_ver = f"{m.group(1)}.{m.group(2)}.{m.group(3)}.0" if m else "0.4.8.0"

    src_text = launcher_cs.read_text(encoding="utf-8")
    src_text = re.sub(
        r'AssemblyVersion\("[^"]+"\)',
        f'AssemblyVersion("{asm_ver}")',
        src_text,
    )
    src_text = re.sub(
        r'AssemblyFileVersion\("[^"]+"\)',
        f'AssemblyFileVersion("{asm_ver}")',
        src_text,
    )

    out_exe = Path(out_exe).resolve()
    out_exe.parent.mkdir(parents=True, exist_ok=True)
    icon_path = repo_root / "assets" / "icon.ico"

    with tempfile.TemporaryDirectory(prefix="ct_launcher_") as tmp_dir:
        tmp_cs = Path(tmp_dir) / "launcher.cs"
        tmp_cs.write_text(src_text, encoding="utf-8")
        cmd = [
            str(csc),
            "/nologo",
            "/target:winexe",
            "/optimize+",
            "/platform:anycpu",
            "/reference:System.Windows.Forms.dll",
            f"/out:{out_exe}",
        ]
        if icon_path.is_file():
            cmd.append(f"/win32icon:{icon_path}")
        cmd.append(str(tmp_cs))
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not out_exe.is_file():
            detail = (res.stdout or "") + "\n" + (res.stderr or "")
            raise RuntimeError(f"Failed to compile root CallTranslator.exe launcher (rc={res.returncode}): {detail.strip()}")
    return out_exe


def _copy_tree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
        symlinks=False,
    )


def _zip_directory(root_dir: Path, zip_path: Path, *, arc_prefix: str = "") -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        # Preserve empty directory entries (e.g. data/, models/, cache/)
        for dirpath, dirnames, filenames in os.walk(root_dir):
            dirnames.sort()
            filenames.sort()
            cur = Path(dirpath)
            rel_dir = cur.relative_to(root_dir).as_posix()
            if rel_dir != ".":
                arc_dir = f"{arc_prefix}/{rel_dir}".strip("/") + "/"
                zf.writestr(arc_dir, b"")
            elif arc_prefix:
                zf.writestr(f"{arc_prefix.strip('/')}/", b"")
            for fname in filenames:
                fpath = cur / fname
                rel_file = fpath.relative_to(root_dir).as_posix()
                arc_name = f"{arc_prefix}/{rel_file}".strip("/") if arc_prefix else rel_file
                zf.write(fpath, arc_name)


def assemble_portable_release(
    app_source_dir: Path,
    release_root: Path,
    *,
    version: str,
    repo_root: Path | None = None,
    silero_onnx_path: Path | None = None,
    create_zip: bool = True,
) -> dict[str, Any]:
    """Assemble strictly modelless CallTranslator/{app,data,models,cache} release tree and zip."""
    src_app = Path(app_source_dir).resolve()
    if not src_app.is_dir():
        raise FileNotFoundError(f"PyInstaller app directory not found: {src_app}")

    out_root = Path(release_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    portable_dir = out_root / "CallTranslator"
    if portable_dir.exists():
        shutil.rmtree(portable_dir)
    portable_dir.mkdir(parents=True, exist_ok=True)

    app_dir = portable_dir / "app"
    _copy_tree_clean(src_app, app_dir)

    # Ensure strictly modelless layout: remove any models/ accidentally left inside app_source_dir
    stray_app_models = app_dir / "models"
    if stray_app_models.exists():
        shutil.rmtree(stray_app_models)

    # Ensure silero_vad.onnx is bundled in app/assets/silero_vad.onnx
    assets_onnx = app_dir / "assets" / "silero_vad.onnx"
    if not assets_onnx.is_file():
        src_onnx = silero_onnx_path or find_silero_vad_onnx(repo_root)
        if src_onnx is not None and src_onnx.is_file():
            assets_onnx.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_onnx, assets_onnx)

    # Stamp app/version.json so __version__ reflects the release version cleanly
    clean_ver = str(version).strip().lstrip("vV")
    (app_dir / "version.json").write_text(
        json.dumps({"version": clean_ver}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # Create strictly empty portable data/, models/, cache/ directories
    (portable_dir / "data").mkdir(parents=True, exist_ok=True)
    (portable_dir / "models").mkdir(parents=True, exist_ok=True)
    (portable_dir / "cache" / "update").mkdir(parents=True, exist_ok=True)

    # Build native zero-console root CallTranslator.exe launcher (with icon) & copy docs/screenshots
    repo = Path(repo_root).resolve() if repo_root is not None else _repo_root_from_script()
    built_launcher = build_root_launcher_exe(
        portable_dir / "CallTranslator.exe",
        repo_root=repo,
        version=clean_ver,
    )
    if built_launcher is None:
        # Non-Windows fallback (e.g. Linux test runner): fall back to batch launcher
        bat_cand = repo / "packaging" / "Launch_CallTranslator.bat"
        if bat_cand.is_file():
            shutil.copy2(bat_cand, portable_dir / "Launch_CallTranslator.bat")

    for src_rel, dst_name in (
        ("packaging/README_DIST.md", "README_DIST.md"),
        ("NOTICE.md", "NOTICE.md"),
        ("THIRD_PARTY_LICENSES.md", "THIRD_PARTY_LICENSES.md"),
        ("docs/新手入门图文教程.md", "新手入门图文教程.md"),
    ):
        cand = repo / src_rel
        if cand.is_file():
            shutil.copy2(cand, portable_dir / dst_name)

    src_screens = repo / "docs" / "screenshots"
    if src_screens.is_dir():
        dst_screens = portable_dir / "screenshots"
        dst_screens.mkdir(parents=True, exist_ok=True)
        for png in sorted(src_screens.glob("*.png")):
            shutil.copy2(png, dst_screens / png.name)

    portable_zip: Path | None = None
    if create_zip:
        portable_zip = out_root / f"CallTranslator-v{clean_ver}-portable-nomodel.zip"
        if portable_zip.exists():
            portable_zip.unlink()
        _zip_directory(portable_dir, portable_zip, arc_prefix="CallTranslator")

    return {
        "portable_dir": portable_dir,
        "app_dir": app_dir,
        "portable_zip": portable_zip,
        "version": clean_ver,
    }


def _collect_relative_files(root_dir: Path) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if fname.endswith((".pyc", ".pyo")):
                continue
            fpath = cur / fname
            rel = fpath.relative_to(root_dir).as_posix()
            files[rel] = fpath
    return files


def _read_version_from_dir(app_dir: Path, fallback: str = "0.1.0") -> str:
    vf = app_dir / "version.json"
    if vf.is_file():
        try:
            raw = json.loads(vf.read_text(encoding="utf-8-sig"))
            ver = str(raw.get("version") or "").strip().lstrip("vV")
            if ver:
                return ver
        except Exception:
            pass
    return fallback


def build_app_patch_and_manifest(
    app_dir: Path,
    output_dir: Path,
    *,
    version: str,
    base_app_dir: Path | None = None,
    min_base_version: str | None = None,
    update_repo: str = "jmdx-code/CallTranslator",
    download_url: str | None = None,
    release_notes: str = "",
) -> dict[str, Any]:
    """Generate app-v<VER>.zip (delta if base_app_dir is given, else full) and manifest.json."""
    cur_app = Path(app_dir).resolve()
    if not cur_app.is_dir():
        raise FileNotFoundError(f"app directory not found: {cur_app}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_ver = str(version).strip().lstrip("vV")
    asset_name = f"app-v{clean_ver}.zip"
    patch_zip = out_dir / asset_name

    cur_files = _collect_relative_files(cur_app)
    removed_files: list[str] = []

    if base_app_dir is not None and Path(base_app_dir).is_dir():
        base_dir = Path(base_app_dir).resolve()
        base_files = _collect_relative_files(base_dir)
        patch_type = "delta"
        resolved_min_base = (
            str(min_base_version).strip().lstrip("vV")
            if min_base_version
            else _read_version_from_dir(base_dir, fallback="0.1.0")
        )
        changed_files: list[tuple[str, Path]] = []
        for rel, cur_path in cur_files.items():
            prev_path = base_files.get(rel)
            if prev_path is None:
                changed_files.append((rel, cur_path))
                continue
            if cur_path.stat().st_size != prev_path.stat().st_size or compute_sha256(cur_path) != compute_sha256(prev_path):
                changed_files.append((rel, cur_path))
        removed_files = sorted(rel for rel in base_files if rel not in cur_files)
    else:
        patch_type = "full"
        resolved_min_base = str(min_base_version).strip().lstrip("vV") if min_base_version else "0.0.0"
        changed_files = sorted(cur_files.items())

    with zipfile.ZipFile(patch_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        for rel, fpath in changed_files:
            zf.write(fpath, rel)

    sha256_hex = compute_sha256(patch_zip)
    byte_size = patch_zip.stat().st_size
    repo_slug = str(update_repo or "jmdx-code/CallTranslator").strip().strip("/")
    resolved_url = (
        str(download_url).strip()
        if download_url
        else f"https://github.com/{repo_slug}/releases/download/v{clean_ver}/{asset_name}"
    )

    manifest = {
        "version": clean_ver,
        "min_base_version": resolved_min_base,
        "patch_type": patch_type,
        "asset_name": asset_name,
        "download_url": resolved_url,
        "sha256": sha256_hex,
        "size": byte_size,
        "removed_files": removed_files,
        "release_notes": release_notes or f"CallTranslator v{clean_ver}",
        "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "patch_zip": patch_zip,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "changed_count": len(changed_files),
        "removed_count": len(removed_files),
    }


def verify_isolated_release_check(portable_dir: Path, *, timeout_s: float = 30.0) -> dict[str, Any]:
    """Run app/CallTranslator.exe --check under isolated CALL_TRANSLATOR_PORTABLE_ROOT."""
    exe_path = Path(portable_dir).resolve() / "app" / "CallTranslator.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"Frozen executable missing: {exe_path}")

    with tempfile.TemporaryDirectory(prefix="ct_release_check_") as tmp_dir:
        tmp_root = Path(tmp_dir).resolve()
        (tmp_root / "data").mkdir(parents=True, exist_ok=True)
        (tmp_root / "models").mkdir(parents=True, exist_ok=True)
        (tmp_root / "cache").mkdir(parents=True, exist_ok=True)

        env = os.environ.copy()
        for k in (
            "CALL_TRANSLATOR_DATA_DIR",
            "CALL_TRANSLATOR_MODELS_DIR",
            "CALL_TRANSLATOR_CACHE_DIR",
            "HF_HOME",
            "HF_HUB_CACHE",
            "HUGGINGFACE_HUB_CACHE",
            "TRANSFORMERS_CACHE",
        ):
            env.pop(k, None)
        env["CALL_TRANSLATOR_PORTABLE_ROOT"] = str(tmp_root)
        env["CALL_TRANSLATOR_STRICT_PORTABLE"] = "1"

        proc = subprocess.run(
            [str(exe_path), "--check"],
            cwd=str(exe_path.parent),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Frozen --check exited with {proc.returncode}: stdout={proc.stdout}\nstderr={proc.stderr}"
            )
        payload = json.loads(proc.stdout)
        if not payload.get("compliance_ok"):
            raise RuntimeError(f"Frozen --check reported compliance_ok=false: {payload}")
        models_cached = str(payload.get("models_cached") or "")
        if not models_cached.startswith("0/"):
            raise RuntimeError(
                f"Expected modelless 0/N models_cached in isolated release check, got {models_cached!r}"
            )
        return payload


def main(argv: list[str] | None = None) -> int:
    repo_root = _repo_root_from_script()
    default_ver = _resolve_default_version(repo_root)

    parser = argparse.ArgumentParser(
        description="Build modelless CallTranslator portable zip, patch zip, and manifest.json.",
    )
    parser.add_argument("--version", default=default_ver, help="Release semantic version (e.g. 0.2.0).")
    parser.add_argument(
        "--source-app-dir",
        default=str(repo_root / "dist" / "CallTranslator"),
        help="Input PyInstaller --onedir payload directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(repo_root / "dist" / "release"),
        help="Output release directory.",
    )
    parser.add_argument(
        "--base-app-dir",
        default="",
        help="Optional previous app/ directory to generate an incremental delta patch.",
    )
    parser.add_argument("--min-base-version", default="", help="Optional minimum base version for delta patch.")
    parser.add_argument("--update-repo", default="jmdx-code/CallTranslator", help="GitHub owner/repo slug.")
    parser.add_argument("--download-url", default="", help="Optional override download_url in manifest.json.")
    parser.add_argument("--release-notes", default="", help="Optional release notes text.")
    parser.add_argument("--skip-zip", action="store_true", help="Skip generating the full portable zip.")
    parser.add_argument(
        "--verify-check",
        action="store_true",
        help="Run isolated CallTranslator.exe --check verification after assembly.",
    )
    args = parser.parse_args(argv)

    assembled = assemble_portable_release(
        Path(args.source_app_dir),
        Path(args.output_dir),
        version=args.version,
        repo_root=repo_root,
        create_zip=not args.skip_zip,
    )
    patch_info = build_app_patch_and_manifest(
        assembled["app_dir"],
        Path(args.output_dir),
        version=args.version,
        base_app_dir=Path(args.base_app_dir) if args.base_app_dir else None,
        min_base_version=args.min_base_version or None,
        update_repo=args.update_repo,
        download_url=args.download_url or None,
        release_notes=args.release_notes,
    )

    summary: dict[str, Any] = {
        "version": assembled["version"],
        "portable_dir": str(assembled["portable_dir"]),
        "portable_zip": str(assembled["portable_zip"]) if assembled["portable_zip"] else None,
        "patch_zip": str(patch_info["patch_zip"]),
        "manifest_path": str(patch_info["manifest_path"]),
        "patch_type": patch_info["manifest"]["patch_type"],
        "sha256": patch_info["manifest"]["sha256"],
        "size": patch_info["manifest"]["size"],
    }

    if args.verify_check:
        summary["isolated_check"] = verify_isolated_release_check(assembled["portable_dir"])

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
