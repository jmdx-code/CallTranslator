"""Tests for Milestone M4: model registry expansion, portable resolution, download, import, cleanup & ModelManagerDialog."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from PySide6.QtCore import qInstallMessageHandler
from PySide6.QtWidgets import QApplication, QFileDialog

import call_translator.core.updater as updater_mod
from call_translator.core.compliance import configure_offline_env, install_f5_stubs
from call_translator.core.config import AppConfig, load_config
from call_translator.core.model_paths import (
    ALL_MODEL_SPECS,
    EXTRA_MODEL_SPECS,
    LEGACY_MODEL_KEYS,
    MODEL_SPECS,
    all_required_models_cached,
    cleanup_unused_models,
    delete_model_artifacts,
    download_model,
    estimate_reclaimable_bytes,
    get_required_models_for_pair,
    import_local_model,
    resolve_model_status,
)
from call_translator.core.portable import bootstrap_portable_env, get_cache_dir, get_models_dir
from call_translator.core.types import ModelTier, SessionMode
from call_translator.core.updater import UpdateCheckResult, UpdateManifest
from call_translator.languages import compute_required_models
from call_translator.ui.model_manager_dialog import ModelManagerDialog
from call_translator.ui.theme import apply_studio_theme


@pytest.fixture(scope="session")
def qt_app():
    install_f5_stubs()
    configure_offline_env(True)
    app = QApplication.instance()
    if app is None:
        app = QApplication(["call-translator-m4-test"])
    apply_studio_theme(app)
    return app


def _pump(app: QApplication, ticks: int = 8) -> None:
    import time

    for _ in range(ticks):
        app.processEvents()
        time.sleep(0.015)


def _wait_until(app: QApplication, pred, timeout_s: float = 3.0) -> bool:
    import time

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if pred():
            return True
        time.sleep(0.015)
    app.processEvents()
    return bool(pred())


def _create_dummy_model_files(base_dir: Path, key: str, payload: bytes = b"dummy-model-bytes") -> Path:
    spec = ALL_MODEL_SPECS[key]
    base_dir.mkdir(parents=True, exist_ok=True)
    for fname in spec.required_files:
        p = base_dir / fname
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)
    return base_dir


def test_strict_portable_ignores_host_cache_and_bench_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_root = tmp_path / "PortableApp"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)

    # Plant fake host ~/.cache and bench/models inside portable_root
    fake_home = tmp_path / "FakeHome"
    fake_hf_snap = (
        fake_home
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--facebook--mms-tts-tha"
        / "snapshots"
        / "rev1"
    )
    _create_dummy_model_files(fake_hf_snap, "mms_tts_tha")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    bench_dir = portable_root / "bench" / "models" / "myanmar_asr_onnx"
    _create_dummy_model_files(bench_dir, "myanmar_asr_onnx")

    # Strict portable mode MUST ignore both host ~/.cache and bench/models/
    st_tha = resolve_model_status("mms_tts_tha")
    assert st_tha.is_ready is False
    assert st_tha.source == "missing"

    st_onnx = resolve_model_status("myanmar_asr_onnx")
    assert st_onnx.is_ready is False
    assert st_onnx.source == "missing"

    # Non-strict dev mode CAN read bench/models/ when app_root is passed
    monkeypatch.delenv("CALL_TRANSLATOR_PORTABLE_ROOT", raising=False)
    monkeypatch.delenv("CALL_TRANSLATOR_STRICT_PORTABLE", raising=False)
    st_dev = resolve_model_status("myanmar_asr_onnx", app_root=portable_root)
    assert st_dev.is_ready is True
    assert st_dev.source == "bench_models"
    assert st_dev.resolved_path == bench_dir


def test_all_required_models_cached_minimal_pair_and_tier_substitutions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_root = tmp_path / "PortablePair"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)

    # Initially missing
    assert all_required_models_cached(local_lang="zh", remote_lang="en", listen_only=False) is False

    # Populate ONLY zh<->en minimal models (qwen3_asr_0_6b_gguf, hy_mt3_1_8b_gguf, piper_en_us_onnx)
    models_dir = get_models_dir()
    _create_dummy_model_files(models_dir / "qwen3_asr_0_6b_gguf", "qwen3_asr_0_6b_gguf")
    _create_dummy_model_files(models_dir / "hy_mt3_1_8b_gguf", "hy_mt3_1_8b_gguf")

    # listen_only=True for zh->en needs ONLY ASR + MT (no TTS)
    assert all_required_models_cached(local_lang="zh", remote_lang="en", listen_only=True) is True
    assert all_required_models_cached(local_lang="zh", remote_lang="en", listen_only=False) is False

    _create_dummy_model_files(models_dir / "piper_en_us_onnx", "piper_en_us_onnx")
    assert all_required_models_cached(local_lang="zh", remote_lang="en", listen_only=False) is True

    # Legacy zh<->my still False because f5_myanmar_tts etc. are absent
    assert all_required_models_cached() is False
    assert all_required_models_cached(include_extra=True) is False

    # CPU_FALLBACK substitution for zh<->my uses pure-ONNX mms_tts_mya_onnx (0 VRAM)
    cpu_keys = get_required_models_for_pair("zh", "my", listen_only=False, tier=ModelTier.CPU_FALLBACK)
    assert "mms_tts_mya_onnx" in cpu_keys
    assert "qwen3_asr_0_6b_gguf" in cpu_keys
    assert "f5_myanmar_onnx" not in cpu_keys
    assert "f5_myanmar_tts" not in cpu_keys
    assert "vocos_mel_24khz" not in cpu_keys

    _create_dummy_model_files(models_dir / "myanmar_asr_onnx", "myanmar_asr_onnx")
    _create_dummy_model_files(models_dir / "mms_tts_mya_onnx", "mms_tts_mya_onnx")
    assert all_required_models_cached(
        tier=ModelTier.CPU_FALLBACK,
        local_lang="zh",
        remote_lang="my",
        listen_only=False,
    ) is True


def test_import_local_model_folder_single_file_and_validation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_root = tmp_path / "PortableImport"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)

    # 1. Folder import with nested hf_subpath
    src_folder = tmp_path / "src_piper_en"
    _create_dummy_model_files(src_folder / "en" / "en_US" / "lessac" / "medium", "piper_en_us_onnx")
    st = import_local_model("piper_en_us_onnx", src_folder)
    assert st.is_ready is True
    assert st.source == "app_models"
    assert st.resolved_path == get_models_dir() / "piper_en_us_onnx"

    # 2. Single-file import for 1-file model (hy_mt2_1_8b_gguf)
    gguf_file = tmp_path / "Hy-MT2-1.8B-Q4_K_M.gguf"
    gguf_file.write_bytes(b"gguf-binary-data")
    st_mt = import_local_model("hy_mt2_1_8b_gguf", gguf_file)
    assert st_mt.is_ready is True
    assert st_mt.source == "app_models"

    # 3. Single-file import selecting .onnx with companion .onnx.json in same folder
    piper_vi_src = _create_dummy_model_files(tmp_path / "vi_bundle", "piper_vi_vn_onnx")
    st_vi = import_local_model("piper_vi_vn_onnx", piper_vi_src / "vi_VN-vais1000-medium.onnx")
    assert st_vi.is_ready is True
    assert (get_models_dir() / "piper_vi_vn_onnx" / "vi_VN-vais1000-medium.onnx.json").is_file()

    # 4. Reject missing files (including missing tokenizer_config.json for MMS-TTS) and 0-byte empty files
    incomplete = tmp_path / "incomplete_kor"
    incomplete.mkdir()
    (incomplete / "config.json").write_bytes(b"{}")
    (incomplete / "model.safetensors").write_bytes(b"weights")
    (incomplete / "vocab.json").write_bytes(b"{}")
    with pytest.raises(FileNotFoundError, match="tokenizer_config.json"):
        import_local_model("mms_tts_kor", incomplete)

    empty_dir = _create_dummy_model_files(tmp_path / "empty_kor", "mms_tts_kor", payload=b"")
    with pytest.raises(ValueError):
        import_local_model("mms_tts_kor", empty_dir)


def test_download_model_materializes_into_models_dir_and_restores_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_root = tmp_path / "PortableDownload"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)
    configure_offline_env(True)

    import time
    import huggingface_hub
    import time
    import huggingface_hub.constants as hf_constants

    hf_constants.HF_HUB_OFFLINE = True
    seen_calls: list[dict] = []

    def _fake_snapshot_download(repo_id: str, cache_dir: str | None = None, allow_patterns=None, **_kwargs):
        # Must unlock offline env during download
        assert os.environ.get("HF_HUB_OFFLINE") is None
        assert hf_constants.HF_HUB_OFFLINE is False
        assert cache_dir is not None
        assert Path(cache_dir).resolve() == (get_cache_dir() / "huggingface" / "hub").resolve()
        seen_calls.append({"repo_id": repo_id, "cache_dir": cache_dir, "allow_patterns": allow_patterns})

        snap = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "abc123"
        target_sub = snap / "asr" / "myanmar_conformer_onnx"
        _create_dummy_model_files(target_sub, "myanmar_asr_onnx", payload=b"onnx-weights")
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    progress_msgs: list[tuple[str, str]] = []
    st = download_model(
        "myanmar_asr_onnx",
        hf_model_repo="custom-org/MyModels",
        progress_cb=lambda k, m: progress_msgs.append((k, m)),
    )

    assert st.is_ready is True
    assert st.source == "app_models"
    assert st.resolved_path == get_models_dir() / "myanmar_asr_onnx"
    assert (st.resolved_path / "myanmar_asr_ctc.onnx").read_bytes() == b"onnx-weights"
    assert seen_calls[0]["repo_id"] == "custom-org/MyModels"
    assert len(progress_msgs) >= 2
    # Restored strict offline mode
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert hf_constants.HF_HUB_OFFLINE is True


def test_cleanup_unused_models_preserves_kept_shared_repo_and_bench_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_root = tmp_path / "PortableCleanup"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)

    models_dir = get_models_dir()
    hf_hub_dir = get_cache_dir() / "huggingface" / "hub"

    # Keep piper_en_us_onnx + hy_mt2_1_8b_gguf; mark mms_tts_tha & piper_ru_ru_onnx as unused
    _create_dummy_model_files(models_dir / "piper_en_us_onnx", "piper_en_us_onnx", payload=b"A" * 1024)
    _create_dummy_model_files(models_dir / "hy_mt2_1_8b_gguf", "hy_mt2_1_8b_gguf", payload=b"B" * 1024)
    _create_dummy_model_files(models_dir / "piper_ru_ru_onnx", "piper_ru_ru_onnx", payload=b"C" * 2048)
    _create_dummy_model_files(models_dir / "mms_tts_tha", "mms_tts_tha", payload=b"D" * 4096)

    # Cache dirs: shared rhasspy/piper-voices must survive because piper_en_us_onnx is kept;
    # facebook/mms-tts-tha must be removed.
    shared_piper_cache = hf_hub_dir / "models--rhasspy--piper-voices" / "snapshots" / "s1"
    _create_dummy_model_files(shared_piper_cache, "piper_en_us_onnx", payload=b"P" * 1024)
    tha_cache = hf_hub_dir / "models--facebook--mms-tts-tha" / "snapshots" / "s1"
    _create_dummy_model_files(tha_cache, "mms_tts_tha", payload=b"T" * 4096)

    # bench/models/ must NEVER be touched!
    bench_sentinel = portable_root / "bench" / "models" / "mms_tts_tha"
    _create_dummy_model_files(bench_sentinel, "mms_tts_tha", payload=b"BENCH" * 100)

    keep_keys = ("piper_en_us_onnx", "hy_mt2_1_8b_gguf")
    reclaimable = estimate_reclaimable_bytes(keep_keys)
    assert reclaimable > 0

    summary = cleanup_unused_models(keep_keys)
    assert set(summary["removed_keys"]) == {"piper_ru_ru_onnx", "mms_tts_tha"}
    assert summary["bytes_freed"] == reclaimable
    assert (models_dir / "piper_en_us_onnx").is_dir()
    assert (models_dir / "hy_mt2_1_8b_gguf").is_dir()
    assert not (models_dir / "piper_ru_ru_onnx").exists()
    assert not (models_dir / "mms_tts_tha").exists()
    assert (hf_hub_dir / "models--rhasspy--piper-voices").is_dir()
    assert not (hf_hub_dir / "models--facebook--mms-tts-tha").exists()
    assert bench_sentinel.is_dir()

    # Direct delete_model_artifacts works cleanly
    freed_en = delete_model_artifacts("piper_en_us_onnx")
    assert freed_en > 0
    assert not (models_dir / "piper_en_us_onnx").exists()


def test_model_manager_dialog_ui_walkthrough(
    qt_app: QApplication, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    portable_root = tmp_path / "PortableUI"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)
    configure_offline_env(True)

    qt_warnings: list[str] = []

    def _msg_handler(msg_type, _ctx, msg) -> None:
        if "Warning" in str(msg_type) or "Critical" in str(msg_type) or "Fatal" in str(msg_type):
            qt_warnings.append(f"{msg_type}: {msg}")

    old_handler = qInstallMessageHandler(_msg_handler)

    # Plant an unused model in models/ to verify cleanup button
    unused_dir = _create_dummy_model_files(
        get_models_dir() / "mms_tts_kor", "mms_tts_kor", payload=b"K" * 8192
    )
    cfg = AppConfig(local_lang="zh", remote_lang="en", session_mode=SessionMode.BIDIRECTIONAL)
    dlg = ModelManagerDialog(config=cfg)

    try:
        dlg.show()
        _pump(qt_app)

        from call_translator.languages.planner import plan_scenario

        expected_bi = plan_scenario("en", "bidirectional").required_model_keys
        assert dlg.required_keys == expected_bi
        assert dlg.tbl_models.rowCount() == len(expected_bi) == 3
        assert "双向通话" in dlg.lbl_pair_summary.text()
        assert "0/3 已就绪" in dlg.lbl_model_summary.text()

        # Switch to listen_only -> shows only 2 models (no piper_en_us_onnx)
        dlg.set_language_pair("zh", "en", listen_only=True)
        _pump(qt_app)
        assert dlg.tbl_models.rowCount() == 2
        assert "仅译对方" in dlg.lbl_pair_summary.text()

        # Switch back to bidirectional zh <-> en
        dlg.set_language_pair("zh", "en", listen_only=False)
        _pump(qt_app)
        assert dlg.tbl_models.rowCount() == 3

        # 1. Offline folder import via QFileDialog for piper_en_us_onnx (row 2)
        en_row = expected_bi.index("piper_en_us_onnx")
        dlg.tbl_models.selectRow(en_row)
        local_piper_src = _create_dummy_model_files(
            tmp_path / "offline_piper_en", "piper_en_us_onnx", payload=b"PIPER" * 200
        )
        monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a, **_kw: str(local_piper_src))
        dlg.btn_import_local.click()
        _pump(qt_app)
        assert "1/3 已就绪" in dlg.lbl_model_summary.text()
        assert "本地离线导入成功" in dlg.lbl_status.text()

        # 2. Download remaining 2 missing models via mocked huggingface_hub.snapshot_download
        import huggingface_hub

        def _fake_dl(repo_id: str, cache_dir: str | None = None, **_kw):
            snap = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "main1"
            for key, spec in ALL_MODEL_SPECS.items():
                if spec.repo_id == repo_id:
                    _create_dummy_model_files(snap, key, payload=b"HF" * 256)
            return str(snap)

        monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_dl)
        dlg.btn_download_missing.click()
        assert _wait_until(
            qt_app,
            lambda: "3/3 已全部就绪" in dlg.lbl_model_summary.text(),
            timeout_s=4.0,
        )
        assert "完成" in dlg.lbl_status.text()

        # 3. Cleanup unused model (mms_tts_kor)
        dlg.btn_cleanup_unused.click()
        _pump(qt_app)
        assert not unused_dir.exists()
        assert "已清理 1 个未用模型" in dlg.lbl_status.text()

        # 4. Repo config save & graceful updater check
        dlg.edit_update_repo.setText("acme/CallTranslator")
        dlg.edit_hf_model_repo.setText("acme/CallTranslator-Models")
        dlg.btn_save_repos.click()
        _pump(qt_app)
        reloaded_cfg = load_config()
        assert reloaded_cfg.update_repo == "acme/CallTranslator"
        assert reloaded_cfg.hf_model_repo == "acme/CallTranslator-Models"

        monkeypatch.setattr(
            updater_mod,
            "check_for_updates",
            lambda c: UpdateCheckResult(
                update_available=True,
                current_version="0.2.0",
                latest_version="0.2.1",
                compatible=True,
                requires_full_download=False,
                manifest=UpdateManifest(
                    version="0.2.1",
                    min_base_version="0.2.0",
                    patch_type="delta",
                    asset_name="app-v0.2.1.zip",
                    release_notes=f"来自 {c.update_repo} 的增量更新",
                ),
                reason="发现新版本 v0.2.1",
            ),
        )
        dlg.btn_check_update.click()
        assert _wait_until(
            qt_app,
            lambda: "v0.2.1" in dlg.lbl_update_status.text()
            and "来自 acme/CallTranslator" in dlg.lbl_update_status.text()
            and dlg.btn_check_update.isEnabled(),
            timeout_s=3.0,
        )

        # Also verify requires_full_download & up-to-date branches of UpdateCheckResult
        monkeypatch.setattr(
            updater_mod,
            "check_for_updates",
            lambda _c: UpdateCheckResult(
                update_available=True,
                current_version="0.1.0",
                latest_version="0.3.0",
                compatible=False,
                requires_full_download=True,
                manifest=UpdateManifest(version="0.3.0", min_base_version="0.2.0"),
                reason="低于最低基线要求，需下载完整包",
            ),
        )
        dlg.btn_check_update.click()
        assert _wait_until(
            qt_app,
            lambda: "v0.3.0" in dlg.lbl_update_status.text()
            and "完整包" in dlg.lbl_update_status.text()
            and dlg.btn_check_update.isEnabled(),
            timeout_s=3.0,
        )

        monkeypatch.setattr(
            updater_mod,
            "check_for_updates",
            lambda _c: UpdateCheckResult(
                update_available=False,
                current_version="0.2.0",
                latest_version="0.2.0",
                reason="当前已是最新版本 v0.2.0",
            ),
        )
        dlg.btn_check_update.click()
        assert _wait_until(
            qt_app,
            lambda: "当前已是最新版本 v0.2.0" in dlg.lbl_update_status.text()
            and dlg.btn_check_update.isEnabled(),
            timeout_s=3.0,
        )

        assert qt_warnings == [], f"Unexpected Qt warnings: {qt_warnings}"
    finally:
        dlg.close()
        _pump(qt_app, 4)
        qInstallMessageHandler(old_handler)


def test_download_progress_byte_speed_eta_and_batch_skip_ready(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """download_models_batch skips ready models, emits EWMA speed_bps/eta_s via tqdm_class, restores offline."""
    import time
    import huggingface_hub
    import time
    import huggingface_hub.constants as hf_constants
    from call_translator.core.model_paths import DownloadProgress, download_models_batch

    portable_root = tmp_path / "PortableBatchDL"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)
    configure_offline_env(True)
    hf_constants.HF_HUB_OFFLINE = True

    # Pre-populate piper_en_us_onnx so skip_ready=True skips it and counts only 1 missing model
    _create_dummy_model_files(get_models_dir() / "piper_en_us_onnx", "piper_en_us_onnx", payload=b"READY" * 64)

    def _fake_snapshot_download(repo_id: str, cache_dir: str | None = None, tqdm_class=None, **_kwargs):
        assert tqdm_class is not None
        bar = tqdm_class(total=2 * 1024 * 1024, unit="B", desc="myanmar_asr_ctc.onnx")
        bar.update(512 * 1024)
        time.sleep(0.06)
        bar.update(1024 * 1024)
        time.sleep(0.06)
        bar.update(512 * 1024)
        bar.close()

        snap = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "rev1"
        _create_dummy_model_files(snap / "asr" / "myanmar_conformer_onnx", "myanmar_asr_onnx", payload=b"ONNX" * 512)
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    events: list[DownloadProgress] = []
    results = download_models_batch(
        ["piper_en_us_onnx", "myanmar_asr_onnx", "myanmar_asr_onnx"],
        progress_cb=lambda p: events.append(p),
        skip_ready=True,
    )

    assert len(results) == 2
    assert all(st.is_ready for st in results)
    assert events and all(isinstance(e, DownloadProgress) for e in events)
    assert all(e.model_key == "myanmar_asr_onnx" and e.item_index == 1 and e.item_total == 1 for e in events)
    assert any(e.downloaded_bytes > 0 and e.speed_bps > 0.0 and e.eta_s is not None for e in events)
    assert events[-1].percent == 100.0
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert hf_constants.HF_HUB_OFFLINE is True


def test_direct_archive_streaming_progress_cancel_and_part_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Direct zip download emits byte progress/speed/ETA and cleans .part on cancel_event abort."""
    import io
    import threading
    import time
    import urllib.request
    import zipfile
    from call_translator.core.model_paths import DownloadCancelledError, DownloadProgress

    portable_root = tmp_path / "PortableZipDL"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)

    # Build a valid in-memory zip containing all required crispasr_runtime files (> 256 KiB total)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        for idx_f, req_name in enumerate(ALL_MODEL_SPECS["crispasr_runtime"].required_files):
            payload = (b"MZ" + b"\x90" * (256 * 1024)) if idx_f == 0 else b"DLL_STUB"
            zf.writestr(f"crispasr-win/{req_name}", payload)
    zip_bytes = buf.getvalue()

    class _FakeStreamResp:
        def __init__(self, data: bytes, cancel_after_chunks: int | None = None, ev: threading.Event | None = None):
            self._data = data
            self._pos = 0
            self._chunks = 0
            self._cancel_after = cancel_after_chunks
            self._ev = ev
            self.headers = {"Content-Length": str(len(data))}

        def read(self, size: int = 65536) -> bytes:
            if self._pos >= len(self._data):
                return b""
            chunk = self._data[self._pos : self._pos + size]
            self._pos += len(chunk)
            self._chunks += 1
            time.sleep(0.02)
            if self._cancel_after is not None and self._chunks >= self._cancel_after and self._ev is not None:
                self._ev.set()
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    # 1. Cancel mid-stream -> raises DownloadCancelledError, cleans .part file, does NOT materialize model
    cancel_ev = threading.Event()
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeStreamResp(zip_bytes, cancel_after_chunks=2, ev=cancel_ev),
    )
    with pytest.raises(DownloadCancelledError):
        download_model("crispasr_runtime", cancel_event=cancel_ev, max_retries=0, _prefer_structured=True)

    part_file = get_cache_dir() / "downloads" / ".crispasr_runtime.zip.part"
    assert not part_file.exists(), "Partial .part file must be cleaned up on cancel"
    assert not (get_models_dir() / "crispasr_runtime" / "crispasr.exe").exists()

    # 2. Clean streaming completion -> emits live speed_bps + ETA + extracts crispasr.exe
    import dataclasses
    import hashlib
    from call_translator.core import model_paths as _mp

    patched_crisp = dataclasses.replace(
        ALL_MODEL_SPECS["crispasr_runtime"],
        expected_sha256=hashlib.sha256(zip_bytes).hexdigest(),
    )
    monkeypatch.setitem(_mp._SPEC_LOOKUP, "crispasr_runtime", patched_crisp)
    events: list[DownloadProgress] = []
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda *_a, **_kw: _FakeStreamResp(zip_bytes),
    )
    st = download_model(
        "crispasr_runtime",
        progress_cb=lambda p: events.append(p),
        _prefer_structured=True,
    )
    assert st.is_ready is True
    assert (get_models_dir() / "crispasr_runtime" / "crispasr.exe").is_file()
    assert any(e.downloaded_bytes > 0 and e.speed_bps > 0.0 for e in events)
    assert events[-1].percent == 100.0
    assert not part_file.exists()


def test_download_model_retries_transient_error_and_stops_on_disk_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Transient network error auto-retries and succeeds; ENOSPC disk-full aborts immediately with 0 retries."""
    import errno
    import time
    import huggingface_hub

    portable_root = tmp_path / "PortableRetryDL"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env(ensure_dirs=True)

    attempts = {"n": 0}

    def _flaky_snapshot(repo_id: str, cache_dir: str | None = None, **_kwargs):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise ConnectionError("temporary reset by peer")
        snap = Path(cache_dir) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "ok"
        _create_dummy_model_files(snap / "asr" / "myanmar_conformer_onnx", "myanmar_asr_onnx", payload=b"RETRY_OK")
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _flaky_snapshot)
    st = download_model("myanmar_asr_onnx", max_retries=2, retry_backoff_s=0.01)
    assert st.is_ready is True
    assert attempts["n"] == 2

    # Disk-full ENOSPC must NOT retry
    disk_attempts = {"n": 0}

    def _disk_full_snapshot(*_args, **_kwargs):
        disk_attempts["n"] += 1
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _disk_full_snapshot)
    with pytest.raises(OSError):
        download_model("piper_en_us_onnx", max_retries=2, retry_backoff_s=0.01)
    assert disk_attempts["n"] == 1
