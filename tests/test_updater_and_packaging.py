"""Tests for Milestone M3: HTTP hot-update, Range resume, SHA-256 verification, swap/rollback, and modelless packaging."""

from __future__ import annotations

import functools
import hashlib
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

import pytest

from call_translator.core.compliance import audit_environment, install_f5_stubs
from call_translator.core.config import AppConfig, get_app_root
from call_translator.core.updater import (
    PendingUpdateState,
    UpdateManifest,
    UpdateVerificationError,
    _sanitize_asset_name,
    apply_staged_swap,
    check_for_updates,
    check_pending_rollback_on_direct_launch,
    confirm_update_healthy,
    download_update_package,
    load_pending_update_state,
    parse_semver,
    rollback_failed_update,
    save_pending_update_state,
    stage_update,
    verify_file_sha256,
    write_apply_update_script,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import build_release  # noqa: E402


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class _RangeFileHandler(http.server.SimpleHTTPRequestHandler):
    """HTTP static handler supporting RFC 7233 single-range `bytes=<start>-` 206 Partial Content."""

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        range_header = self.headers.get("Range")
        path = Path(self.translate_path(self.path))
        if range_header and path.is_file():
            m = re.match(r"bytes=(\d+)-(\d*)", range_header.strip())
            if m:
                file_size = path.stat().st_size
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else file_size - 1
                if start >= file_size or start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{file_size}")
                    self.end_headers()
                    return
                end = min(end, file_size - 1)
                length = end - start + 1
                self.send_response(206)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Accept-Ranges", "bytes")
                self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                self.send_header("Content-Length", str(length))
                self.end_headers()
                with path.open("rb") as fh:
                    fh.seek(start)
                    self.wfile.write(fh.read(length))
                return
        super().do_GET()


def _start_local_http_server(serve_dir: Path) -> tuple[_ThreadingHTTPServer, str]:
    handler = functools.partial(_RangeFileHandler, directory=str(serve_dir))
    server = _ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address
    return server, f"http://{host}:{port}"


def _make_zip(zip_path: Path, files: dict[str, bytes]) -> tuple[str, int]:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, content in files.items():
            zf.writestr(rel, content)
    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest().lower()
    return digest, zip_path.stat().st_size


def test_http_check_range_resume_download_and_sha256_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even with bogus proxy env vars, 127.0.0.1 must bypass proxy via ProxyHandler({})
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")

    server_dir = tmp_path / "server"
    server_dir.mkdir()
    patch_zip = server_dir / "app-v0.3.0.zip"
    # Build a reasonably sized archive (> 20 KB) so Range resume splits cleanly
    payload_bytes = b"CallTranslator-Payload-" * 1500
    sha256_hex, size_bytes = _make_zip(
        patch_zip,
        {
            "version.json": json.dumps({"version": "0.3.0"}).encode("utf-8"),
            "_internal/new_feature.py": payload_bytes,
        },
    )

    server, base_url = _start_local_http_server(server_dir)
    try:
        manifest_data = {
            "version": "0.3.0",
            "min_base_version": "0.2.0",
            "patch_type": "delta",
            "asset_name": "app-v0.3.0.zip",
            "download_url": f"{base_url}/app-v0.3.0.zip",
            "sha256": sha256_hex,
            "size": size_bytes,
            "removed_files": ["_internal/obsolete.py"],
            "release_notes": "Test delta update",
        }
        (server_dir / "manifest.json").write_text(json.dumps(manifest_data), encoding="utf-8")

        cfg = AppConfig(update_manifest_url=f"{base_url}/manifest.json")

        # 1. Compatible update check
        res_ok = check_for_updates(cfg, current_version="0.2.0")
        assert res_ok.update_available is True
        assert res_ok.compatible is True
        assert res_ok.requires_full_download is False
        assert res_ok.latest_version == "0.3.0"
        assert res_ok.manifest is not None

        # 2. Already up-to-date
        res_same = check_for_updates(cfg, current_version="0.3.0")
        assert res_same.update_available is False

        # 3. Below min_base_version for delta -> requires full download
        res_old = check_for_updates(cfg, current_version="0.1.0")
        assert res_old.update_available is True
        assert res_old.compatible is False
        assert res_old.requires_full_download is True

        # 4. Partial .part file -> HTTP 206 Range resume download
        cache_dir = tmp_path / "cache"
        part_path = cache_dir / "update" / "app-v0.3.0.zip.part"
        part_path.parent.mkdir(parents=True, exist_ok=True)
        raw_zip = patch_zip.read_bytes()
        split_at = len(raw_zip) // 2
        part_path.write_bytes(raw_zip[:split_at])

        progress_events: list[tuple[int, int]] = []
        downloaded_pkg = download_update_package(
            res_ok.manifest,
            cache_dir=cache_dir,
            progress_cb=lambda cur, total: progress_events.append((cur, total)),
        )
        assert downloaded_pkg == cache_dir / "update" / "app-v0.3.0.zip"
        assert not part_path.exists()
        assert downloaded_pkg.read_bytes() == raw_zip
        assert progress_events and progress_events[-1][0] == size_bytes
        assert verify_file_sha256(downloaded_pkg, sha256_hex, size_bytes) == sha256_hex
    finally:
        server.shutdown()
        server.server_close()


def test_tampered_zip_rejected_and_deleted(tmp_path: Path) -> None:
    portable_root = tmp_path / "Portable"
    (portable_root / "app").mkdir(parents=True)
    (portable_root / "app" / "keep.txt").write_text("v0.2.0", encoding="utf-8")

    pkg_path = portable_root / "cache" / "update" / "app-v0.3.0.zip"
    good_sha, good_size = _make_zip(pkg_path, {"version.json": b'{"version":"0.3.0"}'})

    # Tamper 1 byte in the archive (same length, wrong SHA-256)
    data = bytearray(pkg_path.read_bytes())
    data[-1] ^= 0xFF
    pkg_path.write_bytes(bytes(data))

    with pytest.raises(UpdateVerificationError, match="SHA-256 校验失败，已拒绝安装更新包"):
        verify_file_sha256(pkg_path, good_sha, good_size)
    assert not pkg_path.exists()

    # Size mismatch also deletes package and rejects staging
    pkg_path.write_bytes(b"corrupt")
    manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="app-v0.3.0.zip",
        sha256=good_sha,
        size=good_size,
    )
    with pytest.raises(UpdateVerificationError, match="SHA-256 校验失败"):
        stage_update(pkg_path, manifest, portable_root=portable_root)
    assert not pkg_path.exists()
    assert not (portable_root / "app_next").exists()
    assert (portable_root / "app" / "keep.txt").read_text(encoding="utf-8") == "v0.2.0"


def test_delta_and_full_staging_plus_path_traversal_rejection(tmp_path: Path) -> None:
    portable_root = tmp_path / "Portable"
    app_dir = portable_root / "app"
    data_dir = portable_root / "data"
    models_dir = portable_root / "models"
    app_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    (app_dir / "version.json").write_text(json.dumps({"version": "0.2.0"}), encoding="utf-8")
    (app_dir / "keep.txt").write_text("keep", encoding="utf-8")
    (app_dir / "old_mod.py").write_text("old", encoding="utf-8")
    (data_dir / "config.json").write_text('{"local_lang":"zh"}', encoding="utf-8")
    (models_dir / "weights.bin").write_bytes(b"MODELDATA")

    # 1. Path traversal in zip entry must fail cleanly without touching data/ or app_next/
    evil_zip = tmp_path / "evil.zip"
    evil_sha, evil_size = _make_zip(evil_zip, {"../data/config.json": b"PWNED"})
    evil_manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="evil.zip",
        sha256=evil_sha,
        size=evil_size,
    )
    with pytest.raises(UpdateVerificationError, match="路径穿越"):
        stage_update(evil_zip, evil_manifest, portable_root=portable_root)
    assert not (portable_root / "app_next").exists()
    assert (data_dir / "config.json").read_text(encoding="utf-8") == '{"local_lang":"zh"}'

    # 2. Path traversal in removed_files must fail cleanly without touching models/
    good_zip = tmp_path / "good_delta.zip"
    good_sha, good_size = _make_zip(
        good_zip,
        {
            "version.json": json.dumps({"version": "0.3.0"}).encode("utf-8"),
            "new_mod.py": b"new",
        },
    )
    bad_remove_manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="good_delta.zip",
        sha256=good_sha,
        size=good_size,
        removed_files=["../models/weights.bin"],
    )
    with pytest.raises(UpdateVerificationError, match="路径穿越"):
        stage_update(good_zip, bad_remove_manifest, portable_root=portable_root)
    assert (models_dir / "weights.bin").read_bytes() == b"MODELDATA"

    # 3. Valid delta staging
    delta_manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="good_delta.zip",
        sha256=good_sha,
        size=good_size,
        removed_files=["old_mod.py"],
    )
    app_next = stage_update(good_zip, delta_manifest, portable_root=portable_root)
    assert app_next == portable_root / "app_next"
    assert (app_next / "keep.txt").read_text(encoding="utf-8") == "keep"
    assert (app_next / "new_mod.py").read_bytes() == b"new"
    assert not (app_next / "old_mod.py").exists()
    assert json.loads((app_next / "version.json").read_text(encoding="utf-8"))["version"] == "0.3.0"
    pending = load_pending_update_state(portable_root=portable_root)
    assert pending is not None
    assert pending.status == "staged"
    assert pending.previous_version == "0.2.0"
    assert pending.target_version == "0.3.0"
    assert pending.attempts == 0
    assert pending.max_attempts == 1
    assert (portable_root / "cache" / "update" / "apply_update.ps1").is_file()

    # 4. Full staging does not carry over stale keep.txt from old app/
    full_zip = tmp_path / "full.zip"
    full_sha, full_size = _make_zip(
        full_zip,
        {"version.json": json.dumps({"version": "0.4.0"}).encode("utf-8"), "only_new.txt": b"full"},
    )
    full_manifest = UpdateManifest(
        version="0.4.0",
        patch_type="full",
        asset_name="full.zip",
        sha256=full_sha,
        size=full_size,
    )
    app_next_full = stage_update(full_zip, full_manifest, portable_root=portable_root)
    assert (app_next_full / "only_new.txt").read_bytes() == b"full"
    assert not (app_next_full / "keep.txt").exists()


def test_atomic_swap_preserves_data_models_and_auto_rollback(tmp_path: Path) -> None:
    portable_root = tmp_path / "PortableSwap"
    app_dir = portable_root / "app"
    data_dir = portable_root / "data"
    models_dir = portable_root / "models"
    app_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    (models_dir / "qwen3").mkdir(parents=True)

    (app_dir / "version.json").write_text(json.dumps({"version": "0.2.0"}), encoding="utf-8")
    (app_dir / "marker.txt").write_text("v0.2.0", encoding="utf-8")
    (data_dir / "config.json").write_text('{"local_lang":"zh","remote_lang":"en"}', encoding="utf-8")
    (models_dir / "qwen3" / "model.gguf").write_bytes(b"KEEP_MODEL")

    pkg = tmp_path / "patch.zip"
    sha, size = _make_zip(
        pkg,
        {
            "version.json": json.dumps({"version": "0.3.0"}).encode("utf-8"),
            "marker.txt": b"v0.3.0",
        },
    )
    manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="patch.zip",
        sha256=sha,
        size=size,
    )
    stage_update(pkg, manifest, portable_root=portable_root)

    # Atomic swap
    swapped = apply_staged_swap(portable_root=portable_root)
    assert swapped.status == "swapped"
    assert swapped.attempts == 0
    assert (app_dir / "marker.txt").read_text(encoding="utf-8") == "v0.3.0"
    assert (portable_root / "app_bak" / "marker.txt").read_text(encoding="utf-8") == "v0.2.0"
    assert not (portable_root / "app_next").exists()
    assert (data_dir / "config.json").read_text(encoding="utf-8") == '{"local_lang":"zh","remote_lang":"en"}'
    assert (models_dir / "qwen3" / "model.gguf").read_bytes() == b"KEEP_MODEL"

    # Simulate 1st startup failing before confirm_update_healthy()
    should_rb_first = check_pending_rollback_on_direct_launch(portable_root=portable_root, spawn_helper=False)
    assert should_rb_first is False
    mid_state = load_pending_update_state(portable_root=portable_root)
    assert mid_state is not None and mid_state.attempts == 1

    # 2nd launch sees attempts >= max_attempts -> triggers rollback
    should_rb_second = check_pending_rollback_on_direct_launch(portable_root=portable_root, spawn_helper=False)
    assert should_rb_second is True

    rolled = rollback_failed_update(portable_root=portable_root, error="startup failed")
    assert rolled.status == "rolled_back"
    assert (app_dir / "marker.txt").read_text(encoding="utf-8") == "v0.2.0"
    assert (portable_root / "app_failed_v0.3.0" / "marker.txt").read_text(encoding="utf-8") == "v0.3.0"
    assert not (portable_root / "app_bak").exists()
    assert (data_dir / "config.json").read_text(encoding="utf-8") == '{"local_lang":"zh","remote_lang":"en"}'
    assert (models_dir / "qwen3" / "model.gguf").read_bytes() == b"KEEP_MODEL"

    # Re-stage, swap, and confirm healthy
    stage_update(pkg, manifest, portable_root=portable_root)
    apply_staged_swap(portable_root=portable_root)
    confirmed = confirm_update_healthy(portable_root=portable_root)
    assert confirmed is not None and confirmed.status == "confirmed"
    assert check_pending_rollback_on_direct_launch(portable_root=portable_root, spawn_helper=False) is False


@pytest.mark.skipif(sys.platform != "win32", reason="PowerShell swap/rollback test runs on Windows")
def test_powershell_apply_update_script_swap_and_rollback(tmp_path: Path) -> None:
    portable_root = tmp_path / "PsPortable"
    app_dir = portable_root / "app"
    data_dir = portable_root / "data"
    models_dir = portable_root / "models"
    app_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    models_dir.mkdir(parents=True)

    (app_dir / "version.json").write_text(json.dumps({"version": "0.2.0"}), encoding="utf-8")
    (app_dir / "payload.txt").write_text("old_v0.2.0", encoding="utf-8")
    (data_dir / "config.json").write_text('{"keep":true}', encoding="utf-8")
    (models_dir / "m.bin").write_bytes(b"1234")

    pkg = tmp_path / "ps_patch.zip"
    sha, size = _make_zip(
        pkg,
        {
            "version.json": json.dumps({"version": "0.3.0"}).encode("utf-8"),
            "payload.txt": b"new_v0.3.0",
        },
    )
    manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="ps_patch.zip",
        sha256=sha,
        size=size,
    )
    stage_update(pkg, manifest, portable_root=portable_root)
    ps_script = write_apply_update_script(portable_root=portable_root)

    # 1. Execute PowerShell swap
    proc1 = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_script),
            "-PortableRoot",
            str(portable_root),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc1.returncode == 0, f"stderr={proc1.stderr}"
    assert (app_dir / "payload.txt").read_text(encoding="utf-8") == "new_v0.3.0"
    assert (portable_root / "app_bak" / "payload.txt").read_text(encoding="utf-8") == "old_v0.2.0"
    st1 = load_pending_update_state(portable_root=portable_root)
    assert st1 is not None and st1.status == "swapped"

    # 2. Execute PowerShell -Rollback
    proc2 = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_script),
            "-PortableRoot",
            str(portable_root),
            "-Rollback",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc2.returncode == 0, f"stderr={proc2.stderr}"
    assert (app_dir / "payload.txt").read_text(encoding="utf-8") == "old_v0.2.0"
    assert (portable_root / "app_failed_v0.3.0" / "payload.txt").read_text(encoding="utf-8") == "new_v0.3.0"
    st2 = load_pending_update_state(portable_root=portable_root)
    assert st2 is not None and st2.status == "rolled_back"
    assert (data_dir / "config.json").read_text(encoding="utf-8") == '{"keep":true}'
    assert (models_dir / "m.bin").read_bytes() == b"1234"


def test_build_release_modelless_assembly_and_delta_manifest(tmp_path: Path) -> None:
    # Build two minimal frozen-like app payloads (v0.2.0 and v0.3.0)
    app_v2 = tmp_path / "src_v2"
    (app_v2 / "_internal").mkdir(parents=True)
    (app_v2 / "CallTranslator.exe").write_bytes(b"EXE_V2")
    (app_v2 / "_internal" / "shared.dll").write_bytes(b"SAME_DLL")
    (app_v2 / "_internal" / "removed_old.py").write_text("legacy", encoding="utf-8")
    (app_v2 / "version.json").write_text(json.dumps({"version": "0.2.0"}), encoding="utf-8")

    app_v3 = tmp_path / "src_v3"
    (app_v3 / "_internal").mkdir(parents=True)
    (app_v3 / "CallTranslator.exe").write_bytes(b"EXE_V3")
    (app_v3 / "_internal" / "shared.dll").write_bytes(b"SAME_DLL")
    (app_v3 / "_internal" / "added_new.py").write_text("new_mod", encoding="utf-8")
    # Simulate accidental models dir in input to verify build_release strips it
    (app_v3 / "models" / "dummy").mkdir(parents=True)
    (app_v3 / "models" / "dummy" / "m.bin").write_bytes(b"SHOULD_NOT_BUNDLE")

    silero_stub = tmp_path / "silero_vad.onnx"
    silero_stub.write_bytes(b"ONNX_SILERO_STUB")

    release_dir = tmp_path / "release"
    assembled = build_release.assemble_portable_release(
        app_v3,
        release_dir,
        version="0.3.0",
        repo_root=REPO_ROOT,
        silero_onnx_path=silero_stub,
        create_zip=True,
    )
    portable_dir = assembled["portable_dir"]
    assert (portable_dir / "app" / "assets" / "silero_vad.onnx").read_bytes() == b"ONNX_SILERO_STUB"
    if sys.platform == "win32":
        root_exe = portable_dir / "CallTranslator.exe"
        assert root_exe.is_file()
        assert root_exe.read_bytes()[:2] == b"MZ"
        assert root_exe.stat().st_size > 4096
        assert not (portable_dir / "Launch_CallTranslator.bat").exists()
    else:
        assert (portable_dir / "Launch_CallTranslator.bat").is_file()
    assert (portable_dir / "README_DIST.md").is_file()
    assert (portable_dir / "THIRD_PARTY_LICENSES.md").is_file()
    assert (portable_dir / "data").is_dir() and list((portable_dir / "data").iterdir()) == []
    assert (portable_dir / "models").is_dir() and list((portable_dir / "models").iterdir()) == []
    assert (portable_dir / "cache" / "update").is_dir()
    assert not (portable_dir / "app" / "models").exists()

    portable_zip = assembled["portable_zip"]
    assert portable_zip is not None and portable_zip.is_file()
    with zipfile.ZipFile(portable_zip, "r") as zf:
        names = set(zf.namelist())
        assert "CallTranslator/models/" in names
        assert "CallTranslator/data/" in names
        assert "CallTranslator/app/assets/silero_vad.onnx" in names
        assert not any("SHOULD_NOT_BUNDLE" in n for n in names)

    # Incremental delta patch against app_v2
    patch_info = build_release.build_app_patch_and_manifest(
        assembled["app_dir"],
        release_dir,
        version="0.3.0",
        base_app_dir=app_v2,
        update_repo="acme/CallTranslator",
    )
    manifest = patch_info["manifest"]
    patch_zip = patch_info["patch_zip"]
    assert manifest["version"] == "0.3.0"
    assert manifest["min_base_version"] == "0.2.0"
    assert manifest["patch_type"] == "delta"
    assert manifest["asset_name"] == "app-v0.3.0.zip"
    assert manifest["download_url"] == "https://github.com/acme/CallTranslator/releases/download/v0.3.0/app-v0.3.0.zip"
    assert manifest["removed_files"] == ["_internal/removed_old.py"]
    assert manifest["size"] == patch_zip.stat().st_size
    assert manifest["sha256"] == build_release.compute_sha256(patch_zip)

    with zipfile.ZipFile(patch_zip, "r") as zf:
        patch_names = set(zf.namelist())
        assert "CallTranslator.exe" in patch_names
        assert "_internal/added_new.py" in patch_names
        assert "version.json" in patch_names
        # Unchanged shared.dll must NOT be in incremental delta patch
        assert "_internal/shared.dll" not in patch_names


def test_packaging_compliance_and_spec_exclusions() -> None:
    install_f5_stubs()
    audit = audit_environment(project_root=get_app_root(), check_stubs=True)
    assert audit.ok is True, f"Compliance violations: {audit}"

    spec_text = (REPO_ROOT / "packaging" / "call_translator.spec").read_text(encoding="utf-8")
    assert '"sherpa_onnx"' in spec_text
    assert '"sherpa-onnx"' in spec_text
    assert "silero_vad.onnx" in spec_text
    for tts_pkg in ("piper_tts", "kokoro_onnx", "espeakng_loader", "pykakasi", "phonemizer", "jaconv"):
        assert tts_pkg in spec_text

    ps1_text = (REPO_ROOT / "packaging" / "build_dist.ps1").read_text(encoding="utf-8")
    assert '"sherpa_onnx"' in ps1_text
    assert '"sherpa-onnx"' in ps1_text
    assert '"paddle"' in ps1_text
    assert "bench\\models\\$ModelKey" not in ps1_text
    assert "build_release.py" in ps1_text

    bat_text = (REPO_ROOT / "packaging" / "Launch_CallTranslator.bat").read_text(encoding="utf-8")
    assert "--verify-startup" in bat_text
    assert "apply_update.ps1" in bat_text
    assert "-Rollback" in bat_text
    assert "if errorlevel 1" not in bat_text
    assert "%errorlevel% equ 0" in bat_text


def test_updater_hardening_asset_name_colon_and_semver_slash_guards(tmp_path: Path) -> None:
    # 1. Drive-relative / colon in asset_name must be rejected
    for bad_name in ("C:evil.zip", "D:foo\\bar.zip", "foo:bar.zip", "../evil.zip", "sub/evil.zip"):
        with pytest.raises(UpdateVerificationError, match="非法"):
            _sanitize_asset_name(bad_name)

    bad_manifest = UpdateManifest(
        version="0.3.0",
        patch_type="delta",
        asset_name="C:evil.zip",
        download_url="http://127.0.0.1:9999/evil.zip",
    )
    with pytest.raises(UpdateVerificationError, match="非法"):
        download_update_package(bad_manifest, cache_dir=tmp_path / "cache")

    # 2. Path separators or colons in semver prerelease/build tags must be rejected
    for bad_ver in ("0.3.0-alpha/../../evil", "0.3.0+build\\win", "0.3.0-rc:1"):
        with pytest.raises(UpdateVerificationError, match="无效的语义化版本号"):
            parse_semver(bad_ver)
        with pytest.raises(UpdateVerificationError, match="无效的语义化版本号"):
            UpdateManifest.from_dict({"version": bad_ver, "patch_type": "delta"})

    # Valid semver prerelease/build tags still parse cleanly
    assert parse_semver("v1.2.3-rc.1+build.42") == (1, 2, 3)

    # 3. Tampered update_pending.json target_version cannot escape portable_root during rollback
    portable_root = tmp_path / "TamperedRollback"
    (portable_root / "app").mkdir(parents=True)
    (portable_root / "app_bak").mkdir(parents=True)
    (portable_root / "app" / "m.txt").write_text("new", encoding="utf-8")
    (portable_root / "app_bak" / "m.txt").write_text("old", encoding="utf-8")
    save_pending_update_state(
        PendingUpdateState(
            status="swapped",
            previous_version="0.2.0",
            target_version="0.3.0/../../escape",
            attempts=1,
            max_attempts=1,
        ),
        portable_root=portable_root,
    )
    rolled = rollback_failed_update(portable_root=portable_root)
    assert rolled.status == "rolled_back"
    assert (portable_root / "app" / "m.txt").read_text(encoding="utf-8") == "old"
    failed_dirs = [p for p in portable_root.iterdir() if p.is_dir() and p.name.startswith("app_failed_v")]
    assert len(failed_dirs) == 1
    assert failed_dirs[0].parent == portable_root


@pytest.mark.skipif(sys.platform != "win32", reason="cmd.exe negative exit code test runs on Windows")
def test_launch_bat_negative_exit_code_triggers_rollback(tmp_path: Path) -> None:
    portable_root = tmp_path / "BatPortable"
    app_dir = portable_root / "app"
    app_bak = portable_root / "app_bak"
    data_dir = portable_root / "data"
    app_dir.mkdir(parents=True)
    app_bak.mkdir(parents=True)
    data_dir.mkdir(parents=True)

    (app_dir / "CallTranslator.exe").write_bytes(b"")
    (app_dir / "ver.txt").write_text("v0.3.0-crash", encoding="utf-8")
    (app_bak / "CallTranslator.exe").write_bytes(b"")
    (app_bak / "ver.txt").write_text("v0.2.0-good", encoding="utf-8")

    save_pending_update_state(
        PendingUpdateState(
            status="swapped",
            previous_version="0.2.0",
            target_version="0.3.0",
            attempts=0,
            max_attempts=1,
        ),
        portable_root=portable_root,
    )
    write_apply_update_script(portable_root=portable_root)

    # Copy real Launch_CallTranslator.bat and replace the two EXE calls with simulated negative exit (-1)
    # on --verify-startup and clean exit (0) on final launch, proving cmd.exe catches -1 and rolls back.
    bat_src = (REPO_ROOT / "packaging" / "Launch_CallTranslator.bat").read_text(encoding="utf-8")
    bat_test = bat_src.replace('"%APP_EXE%" --verify-startup', "cmd /c exit -1")
    bat_test = bat_test.replace('"%APP_EXE%" %*', "echo LAUNCHED_RESTORED & exit /b 0")
    bat_path = portable_root / "Launch_CallTranslator.bat"
    bat_path.write_text(bat_test, encoding="utf-8")

    proc = subprocess.run(
        ["cmd.exe", "/c", str(bat_path), "--check"],
        cwd=str(portable_root),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert "LAUNCHED_RESTORED" in proc.stdout
    assert (app_dir / "ver.txt").read_text(encoding="utf-8") == "v0.2.0-good"
    assert (portable_root / "app_failed_v0.3.0" / "ver.txt").read_text(encoding="utf-8") == "v0.3.0-crash"
    state = load_pending_update_state(portable_root=portable_root)
    assert state is not None and state.status == "rolled_back"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows native CallTranslator.exe launcher test")
def test_root_exe_launcher_forwards_env_args_and_auto_rollbacks(tmp_path: Path) -> None:
    """Compile real root CallTranslator.exe and verify strict portable env, Chinese path, and rollback."""
    csc = build_release.find_windows_csc_exe()
    assert csc is not None, "Windows csc.exe should be available"

    portable_root = tmp_path / "便携 测试 Root"
    app_dir = portable_root / "app"
    app_bak = portable_root / "app_bak"
    (portable_root / "data").mkdir(parents=True)
    (portable_root / "cache" / "update").mkdir(parents=True)
    app_dir.mkdir(parents=True)
    app_bak.mkdir(parents=True)

    root_exe = build_release.build_root_launcher_exe(
        portable_root / "CallTranslator.exe",
        repo_root=REPO_ROOT,
        version="0.4.8",
    )
    assert root_exe is not None and root_exe.is_file()

    # Compile a tiny dummy app\CallTranslator.exe (bad version fails --verify-startup with -1)
    bad_cs = tmp_path / "bad_app.cs"
    bad_cs.write_text(
        'using System; class P { static int Main(string[] a) { return (a.Length > 0 && a[0] == "--verify-startup") ? -1 : 0; } }',
        encoding="utf-8",
    )
    good_cs = tmp_path / "good_app.cs"
    good_cs.write_text(
        'using System; using System.IO; class P { static int Main(string[] a) { '
        'string root = Environment.GetEnvironmentVariable("CALL_TRANSLATOR_PORTABLE_ROOT") ?? ""; '
        'string strict = Environment.GetEnvironmentVariable("CALL_TRANSLATOR_STRICT_PORTABLE") ?? ""; '
        'File.WriteAllText(Path.Combine(root, "data", "probe.txt"), root + "|" + strict + "|" + string.Join(",", a)); '
        'return 0; } }',
        encoding="utf-8",
    )
    for src_cs, dst_exe in ((bad_cs, app_dir / "CallTranslator.exe"), (good_cs, app_bak / "CallTranslator.exe")):
        rc = subprocess.run(
            [str(csc), "/nologo", "/target:exe", f"/out:{dst_exe}", str(src_cs)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert rc.returncode == 0, rc.stdout + rc.stderr

    (app_dir / "ver.txt").write_text("v0.4.8-bad", encoding="utf-8")
    (app_bak / "ver.txt").write_text("v0.4.7-good", encoding="utf-8")
    save_pending_update_state(
        PendingUpdateState(
            status="swapped",
            previous_version="0.4.7",
            target_version="0.4.8",
            attempts=0,
            max_attempts=1,
        ),
        portable_root=portable_root,
    )
    write_apply_update_script(portable_root=portable_root)

    proc = subprocess.run(
        [str(root_exe), "--probe", "hello world"],
        cwd=str(portable_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    assert (app_dir / "ver.txt").read_text(encoding="utf-8") == "v0.4.7-good"
    assert (portable_root / "app_failed_v0.4.8" / "ver.txt").read_text(encoding="utf-8") == "v0.4.8-bad"
    probe = (portable_root / "data" / "probe.txt").read_text(encoding="utf-8")
    assert probe == f"{portable_root}|1|--probe,hello world"
    state = load_pending_update_state(portable_root=portable_root)
    assert state is not None and state.status == "rolled_back"
