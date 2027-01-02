"""Security hardening tests covering SEC-04, SEC-09, SEC-10, and SEC-14."""

from __future__ import annotations

import hashlib
import http.server
import re
import socketserver
import threading
import zipfile
from pathlib import Path

import pytest

from call_translator.core import model_paths as mp
from call_translator.engines.llama_runtime import ManagedLlamaServer

REPO_ROOT = Path(__file__).resolve().parents[1]
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


# ---------------------------------------------------------------------------
# SEC-04: Pinned executable versions & strict SHA-256 verification
# ---------------------------------------------------------------------------


def test_crispasr_runtime_is_pinned_with_sha256() -> None:
    spec = mp.get_model_spec("crispasr_runtime")
    assert spec.direct_archive_url.startswith("https://github.com/CrispStrobe/CrispASR/releases/download/v")
    assert "/releases/latest/" not in spec.direct_archive_url
    assert _SHA256_RE.match(spec.expected_sha256), f"Invalid SHA-256: {spec.expected_sha256!r}"


def _serve_single_file(file_path: Path):
    data = file_path.read_bytes()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            pass

    srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}/{file_path.name}"


def test_direct_archive_download_verifies_sha256_and_rejects_tampered(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    archive_src = tmp_path / "payload.zip"
    with zipfile.ZipFile(archive_src, "w") as zf:
        zf.writestr("tool/hello.bin", b"verified-binary-content")
    good_hash = hashlib.sha256(archive_src.read_bytes()).hexdigest()
    bad_hash = "0" * 64

    srv, url = _serve_single_file(archive_src)
    try:
        # 1. Tampered / mismatched SHA-256 MUST fail and NOT extract any files
        bad_spec = mp.ModelSpec(
            key="test_sec04_bad",
            repo_id="local/test",
            description="tampered archive test",
            required_files=("hello.bin",),
            required_tiers=("flagship",),
            size_hint_mb=1,
            direct_archive_url=url,
            expected_sha256=bad_hash,
        )
        monkeypatch.setitem(mp._SPEC_LOOKUP, "test_sec04_bad", bad_spec)
        app_bad = tmp_path / "app_bad"
        with pytest.raises(ValueError, match="SHA-256"):
            mp.download_model("test_sec04_bad", app_root=app_bad, max_retries=0)
        assert not (app_bad / "models" / "test_sec04_bad" / "hello.bin").exists()
        assert not (app_bad / "cache" / "downloads" / "test_sec04_bad.zip").exists()

        # 2. Matching SHA-256 succeeds and extracts required file
        good_spec = mp.ModelSpec(
            key="test_sec04_good",
            repo_id="local/test",
            description="valid archive test",
            required_files=("hello.bin",),
            required_tiers=("flagship",),
            size_hint_mb=1,
            direct_archive_url=url,
            expected_sha256=good_hash,
        )
        monkeypatch.setitem(mp._SPEC_LOOKUP, "test_sec04_good", good_spec)
        app_good = tmp_path / "app_good"
        status = mp.download_model("test_sec04_good", app_root=app_good, max_retries=0)
        assert status.is_ready is True
        assert (app_good / "models" / "test_sec04_good" / "hello.bin").read_bytes() == b"verified-binary-content"
    finally:
        srv.shutdown()
        srv.server_close()


def test_release_workflow_pins_llama_cpp_tag_and_sha256() -> None:
    release_yml = (REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "LLAMA_PINNED_TAG:" in release_yml
    assert "LLAMA_EXPECTED_SHA256:" in release_yml
    assert "api.github.com/repos/ggml-org/llama.cpp/releases?per_page=" not in release_yml
    m = re.search(r'LLAMA_EXPECTED_SHA256:\s*"([0-9a-f]{64})"', release_yml)
    assert m is not None, "release.yml must pin a valid 64-hex LLAMA_EXPECTED_SHA256"
    assert "Get-FileHash" in release_yml


# ---------------------------------------------------------------------------
# SEC-09 & SEC-10: Dependency floor & GitHub Actions 40-char Commit SHA pinning
# ---------------------------------------------------------------------------


def test_pyproject_transformers_and_soundfile_floors() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"transformers>=5.25.0"' in text
    assert '"transformers>=4.45"' not in text
    assert '"torch>=2.6"' in text
    assert '"soundfile>=0.13.1"' in text


def test_github_actions_pinned_to_40_char_commit_shas() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    uses_re = re.compile(r"^\s*-?\s*uses:\s*([^\s#]+)", re.MULTILINE)
    found = 0
    for wf in sorted(wf_dir.glob("*.yml")):
        content = wf.read_text(encoding="utf-8")
        for ref in uses_re.findall(content):
            found += 1
            assert "@" in ref, f"Missing @ref in {wf.name}: {ref}"
            _, pin = ref.rsplit("@", 1)
            assert _COMMIT_SHA_RE.match(pin), f"Unpinned action in {wf.name}: {ref}"
    assert found >= 4
    assert (REPO_ROOT / ".github" / "dependabot.yml").is_file()


# ---------------------------------------------------------------------------
# SEC-14: Local llama-server per-process random LLAMA_API_KEY isolation
# ---------------------------------------------------------------------------


def test_managed_llama_server_uses_random_env_api_key_and_bearer_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_exe = tmp_path / "llama-server.exe"
    fake_exe.write_bytes(b"MZ")
    fake_model = tmp_path / "model.gguf"
    fake_model.write_bytes(b"GGUF")

    captured: dict[str, object] = {}

    class _DummyProc:
        def __init__(self) -> None:
            self.stderr = None
            self.returncode = None

        def poll(self) -> None:
            return None

        def terminate(self) -> None:
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = list(cmd)
        captured["env"] = dict(kwargs.get("env") or {})
        return _DummyProc()

    class _DummyResp:
        def __init__(self, body: bytes) -> None:
            self.status = 200
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

    seen_headers: list[tuple[str, str | None]] = []

    def _fake_open(req, timeout: float | None = None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        auth = req.get_header("Authorization") if hasattr(req, "get_header") else None
        seen_headers.append((url, auth))
        if url.endswith("/health"):
            return _DummyResp(b'{"status":"ok"}')
        return _DummyResp(b'{"choices":[{"message":{"content":"ok"}}]}')

    monkeypatch.setattr("call_translator.engines.llama_runtime.subprocess.Popen", _fake_popen)
    monkeypatch.setattr("call_translator.engines.llama_runtime.assign_process_to_kill_job", lambda proc: True)

    orig_build_opener = mp.urllib.request.build_opener

    class _DummyOpener:
        def open(self, req, timeout: float | None = None):
            return _fake_open(req, timeout=timeout)

    monkeypatch.setattr("call_translator.engines.llama_runtime.urllib.request.build_opener", lambda *a, **k: _DummyOpener())
    _ = orig_build_opener

    srv1 = ManagedLlamaServer(fake_model, server_exe=fake_exe, device="cpu")
    try:
        out = srv1.chat_completion([{"role": "user", "content": "hi"}])
        assert out == "ok"
        key1 = srv1._api_key
        assert len(key1) >= 32
        # Secret MUST NOT appear on command-line argv
        assert key1 not in " ".join(captured["cmd"])
        assert "--api-key" not in captured["cmd"]
        # Secret MUST be injected via child environment variable LLAMA_API_KEY
        assert captured["env"]["LLAMA_API_KEY"] == key1
        # Requests MUST carry Bearer auth header
        assert any(u.endswith("/v1/chat/completions") and h == f"Bearer {key1}" for u, h in seen_headers)
    finally:
        srv1.close()

    srv2 = ManagedLlamaServer(fake_model, server_exe=fake_exe, device="cpu")
    try:
        assert srv2._api_key != key1
    finally:
        srv2.close()


# ---------------------------------------------------------------------------
# Audit hardening: redirect downgrade, zip-bomb actual byte cap, repo slug, Qt PlainText
# ---------------------------------------------------------------------------


def test_updater_and_downloader_reject_https_to_http_redirect() -> None:
    import urllib.request

    from call_translator.core import updater

    upd_handler = updater._SafeUpdateRedirectHandler("https://example.com/manifest.json")
    req = urllib.request.Request("https://example.com/manifest.json")
    with pytest.raises(updater.UpdateVerificationError, match="HTTPS"):
        upd_handler.redirect_request(req, None, 302, "Found", {}, "http://example.com/evil.zip")
    with pytest.raises(updater.UpdateVerificationError, match="降级"):
        upd_handler.redirect_request(req, None, 302, "Found", {}, "http://127.0.0.1:8080/ssrf")

    dl_handler = mp._SafeDownloadRedirectHandler("https://github.com/org/repo/releases/download/v1/a.zip")
    req2 = urllib.request.Request("https://github.com/org/repo/releases/download/v1/a.zip")
    with pytest.raises(ValueError, match="HTTPS"):
        dl_handler.redirect_request(req2, None, 302, "Found", {}, "http://evil.example/a.zip")
    with pytest.raises(ValueError, match="降级"):
        dl_handler.redirect_request(req2, None, 302, "Found", {}, "http://127.0.0.1:9999/a.zip")


def test_safe_extract_zip_enforces_actual_decompressed_limit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zpath = tmp_path / "bomb.zip"
    with zipfile.ZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("payload.bin", b"A" * 4096)

    monkeypatch.setattr(mp, "_MAX_ARCHIVE_EXTRACT_BYTES", 1024)
    with pytest.raises(ValueError, match="安全上限"):
        mp._safe_extract_zip(zpath, tmp_path / "out")


def test_hf_model_repo_slug_validation_blocks_traversal() -> None:
    from call_translator.core.config import AppConfig

    assert mp._validate_hf_repo_slug("dagiaelgag/CallTranslator-Models") == "dagiaelgag/CallTranslator-Models"
    for bad in (r"..\..\evil", "owner/../evil", "only-one-part", "a/b/c", ""):
        with pytest.raises(ValueError):
            mp._validate_hf_repo_slug(bad)
        cfg = AppConfig.from_dict({"hf_model_repo": bad})
        assert cfg.hf_model_repo == "dagiaelgag/CallTranslator-Models"
