"""Tests for Milestone M1: zero-leak portable root, env lockouts, config/types/compliance."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import call_translator
from call_translator.core.compliance import (
    FORBIDDEN_PACKAGES,
    audit_environment,
    install_f5_stubs,
)
from call_translator.core.config import (
    AppConfig,
    get_app_root,
    get_default_config_path,
    get_default_glossary_path,
    get_user_data_dir,
    load_config,
    save_config,
)
from call_translator.core.portable import (
    audit_portable_isolation,
    bootstrap_portable_env,
    get_app_dir,
    get_cache_dir,
    get_data_dir,
    get_models_dir,
    get_portable_root,
    is_strict_portable_mode,
)
from call_translator.core.types import (
    Direction,
    GlossaryDirection,
    PendingConfirmation,
    SubtitleRecord,
    UtteranceEvent,
    make_glossary_direction,
    normalize_glossary_direction,
)


def _clear_portable_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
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
    ):
        monkeypatch.delenv(var, raising=False)


def test_strict_portable_mode_locks_all_dirs_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_portable_overrides(monkeypatch)
    fake_appdata = tmp_path / "fake_appdata"
    fake_home_cache = Path.home() / ".cache" / "huggingface"
    monkeypatch.setenv("APPDATA", str(fake_appdata))
    monkeypatch.setenv("HF_HOME", str(fake_home_cache))
    monkeypatch.setenv("HF_HUB_CACHE", str(fake_home_cache / "hub"))
    monkeypatch.setenv("TORCH_HOME", str(fake_appdata / "torch"))
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(fake_appdata / "numba"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(fake_appdata / "xdg"))

    portable_root = tmp_path / "PortableApp"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))

    assert is_strict_portable_mode() is True
    resolved_root = bootstrap_portable_env()
    assert resolved_root == portable_root.resolve()
    assert get_portable_root() == portable_root.resolve()
    assert get_data_dir() == (portable_root / "data").resolve()
    assert get_models_dir() == (portable_root / "models").resolve()
    assert get_cache_dir() == (portable_root / "cache").resolve()
    assert get_user_data_dir() == get_data_dir()
    assert get_default_config_path() == (portable_root / "data" / "config.json").resolve()
    assert get_default_glossary_path() == (portable_root / "data" / "glossary.json").resolve()

    expected_cache = (portable_root / "cache").resolve()
    assert Path(os.environ["HF_HOME"]).resolve() == expected_cache / "huggingface"
    assert Path(os.environ["HF_HUB_CACHE"]).resolve() == expected_cache / "huggingface" / "hub"
    assert Path(os.environ["HUGGINGFACE_HUB_CACHE"]).resolve() == expected_cache / "huggingface" / "hub"
    assert Path(os.environ["TRANSFORMERS_CACHE"]).resolve() == expected_cache / "huggingface" / "hub"
    assert Path(os.environ["TORCH_HOME"]).resolve() == expected_cache / "torch"
    assert Path(os.environ["TORCH_EXTENSIONS_DIR"]).resolve() == expected_cache / "torch" / "extensions"
    assert Path(os.environ["NUMBA_CACHE_DIR"]).resolve() == expected_cache / "numba"
    assert Path(os.environ["TRITON_CACHE_DIR"]).resolve() == expected_cache / "triton"
    assert Path(os.environ["XDG_CACHE_HOME"]).resolve() == expected_cache / "xdg" / "cache"
    assert Path(os.environ["XDG_DATA_HOME"]).resolve() == expected_cache / "xdg" / "data"
    assert Path(os.environ["XDG_CONFIG_HOME"]).resolve() == expected_cache / "xdg" / "config"
    assert Path(os.environ["TMP"]).resolve() == expected_cache / "tmp"
    assert Path(os.environ["TEMP"]).resolve() == expected_cache / "tmp"
    assert Path(os.environ["TMPDIR"]).resolve() == expected_cache / "tmp"

    iso = audit_portable_isolation()
    assert iso.ok is True
    assert iso.issues == []

    # Writing config never creates %APPDATA%\CallTranslator
    save_config(AppConfig(local_lang="zh", remote_lang="en"))
    assert (portable_root / "data" / "config.json").is_file()
    assert not (fake_appdata / "CallTranslator").exists()


def test_audit_portable_isolation_detects_env_leaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_portable_overrides(monkeypatch)
    portable_root = tmp_path / "PortableApp"
    monkeypatch.setenv("CALL_TRANSLATOR_PORTABLE_ROOT", str(portable_root))
    bootstrap_portable_env()

    # Inject a leak into ~/.cache and verify both audit_portable_isolation and audit_environment catch it
    monkeypatch.setenv("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    iso = audit_portable_isolation()
    assert iso.ok is False
    assert any("HF_HOME" in issue for issue in iso.issues)

    install_f5_stubs()
    audit = audit_environment(project_root=get_app_root(), check_stubs=True)
    assert audit.ok is False
    assert any("HF_HOME" in issue for issue in audit.portable_issues)


def test_keep_system_tmp_flag_and_dev_mode_preserves_hf_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_portable_overrides(monkeypatch)
    sys_tmp = str(tmp_path / "custom_sys_tmp")
    monkeypatch.setenv("TMP", sys_tmp)
    monkeypatch.setenv("TEMP", sys_tmp)
    monkeypatch.setenv("TMPDIR", sys_tmp)
    monkeypatch.setenv("CALL_TRANSLATOR_KEEP_SYSTEM_TMP", "1")
    monkeypatch.setenv("CALL_TRANSLATOR_DATA_DIR", str(tmp_path / "dev_data"))
    monkeypatch.setenv("CALL_TRANSLATOR_CACHE_DIR", str(tmp_path / "dev_cache"))

    assert is_strict_portable_mode() is False
    bootstrap_portable_env()

    assert os.environ["TMP"] == sys_tmp
    assert os.environ["TEMP"] == sys_tmp
    assert os.environ["TMPDIR"] == sys_tmp
    assert "HF_HOME" not in os.environ
    assert "HF_HUB_CACHE" not in os.environ
    assert Path(os.environ["TORCH_HOME"]).resolve() == (tmp_path / "dev_cache" / "torch").resolve()


def test_frozen_exe_portable_root_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_portable_overrides(monkeypatch)
    portable_dir = tmp_path / "DistRoot"
    app_dir = portable_dir / "app"
    app_dir.mkdir(parents=True)
    fake_exe = app_dir / "CallTranslator.exe"
    fake_exe.write_bytes(b"")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(fake_exe))

    assert is_strict_portable_mode() is True
    assert get_app_dir() == app_dir.resolve()
    assert get_app_root() == app_dir.resolve()
    assert get_portable_root() == portable_dir.resolve()
    assert get_data_dir() == (portable_dir / "data").resolve()
    assert get_models_dir() == (portable_dir / "models").resolve()
    assert get_cache_dir() == (portable_dir / "cache").resolve()


def test_get_user_data_dir_never_uses_appdata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel_appdata = tmp_path / "RoamingSentinel"
    monkeypatch.setenv("APPDATA", str(sentinel_appdata))
    data_dir = get_user_data_dir()
    assert data_dir == get_data_dir()
    assert not str(data_dir).startswith(str(sentinel_appdata))


def test_app_config_new_fields_and_roundtrip(tmp_path: Path) -> None:
    cfg = AppConfig()
    assert cfg.local_lang == "zh"
    assert cfg.remote_lang == "my"
    assert cfg.update_repo == "jmdx-code/CallTranslator"
    assert cfg.update_manifest_url == ""
    assert cfg.hf_model_repo == "dagiaelgag/CallTranslator-Models"
    assert cfg.auto_check_updates is False

    custom = AppConfig(
        local_lang="en",
        remote_lang="ja",
        update_repo="acme/CallTranslator",
        update_manifest_url="http://127.0.0.1:8080/manifest.json",
        hf_model_repo="acme/CallTranslator-Models",
        auto_check_updates=True,
    )
    cfg_path = tmp_path / "config.json"
    save_config(custom, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.local_lang == "en"
    assert loaded.remote_lang == "ja"
    assert loaded.update_repo == "acme/CallTranslator"
    assert loaded.update_manifest_url == "http://127.0.0.1:8080/manifest.json"
    assert loaded.hf_model_repo == "acme/CallTranslator-Models"
    assert loaded.auto_check_updates is True

    normalized = AppConfig.from_dict({"local_lang": " TH ", "remote_lang": "", "auto_check_updates": 1})
    assert normalized.local_lang == "th"
    assert normalized.remote_lang == "my"
    assert normalized.auto_check_updates is True


def test_compliance_includes_sherpa_onnx_and_detects_import(tmp_path: Path) -> None:
    assert "sherpa_onnx" in FORBIDDEN_PACKAGES
    assert "sherpa-onnx" in FORBIDDEN_PACKAGES

    install_f5_stubs()
    bad_src = tmp_path / "src" / "pkg"
    bad_src.mkdir(parents=True)
    (bad_src / "bad.py").write_text("import sherpa_onnx\n", encoding="utf-8")

    result = audit_environment(project_root=tmp_path, check_stubs=True)
    assert result.ok is False
    assert any("sherpa_onnx" in v for v in result.source_violations)


def test_types_multilang_and_version_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert call_translator.__version__ == "0.4.7"

    # Backward compatible Direction & GlossaryDirection + arbitrary language pairs
    assert Direction.DIR_A_ZH_TO_MY == "zh_to_my"
    assert Direction.DIR_B_MY_TO_ZH == "my_to_zh"
    assert GlossaryDirection.pair("ZH", "en") == "zh->en"
    assert make_glossary_direction("JA", "zh") == "ja->zh"
    assert normalize_glossary_direction(" EN -> TH ") == "en->th"
    assert normalize_glossary_direction(GlossaryDirection.ZH_TO_MY) == "zh->my"

    utt = UtteranceEvent(
        utterance_id="u1",
        direction=Direction.DIR_A_ZH_TO_MY,
        src_text="你好",
        tgt_text="Hello",
        src_lang="zh",
        tgt_lang="en",
    )
    assert utt.src_lang == "zh" and utt.tgt_lang == "en"
    assert utt.insert_after_id == ""
    utt_after = UtteranceEvent(
        utterance_id="u2",
        direction=Direction.DIR_B_MY_TO_ZH,
        src_text="s2",
        tgt_text="t2",
        insert_after_id="u1",
        is_refined=True,
    )
    assert utt_after.insert_after_id == "u1" and utt_after.is_refined is True

    pending = PendingConfirmation(
        utterance_id="p1",
        epoch=1,
        zh_source="你好",
        en_pivot="",
        my_translated="Hello",
        tts_input_text="Hello",
        back_translation="你好",
        src_lang="zh",
        tgt_lang="en",
    )
    assert pending.src_lang == "zh" and pending.tgt_lang == "en"

    sub = SubtitleRecord(
        utterance_id="s1",
        direction=Direction.DIR_B_MY_TO_ZH,
        speaker="Caller",
        source_text="Hello",
        translated_text="你好",
        src_lang="en",
        tgt_lang="zh",
    )
    assert sub.src_lang == "en" and sub.tgt_lang == "zh"
    assert sub.insert_after_id == ""
    sub_after = SubtitleRecord(
        utterance_id="s2",
        direction=Direction.DIR_B_MY_TO_ZH,
        speaker="Caller",
        source_text="World",
        translated_text="世界",
        insert_after_id="s1",
        is_refined=True,
    )
    assert sub_after.insert_after_id == "s1" and sub_after.is_refined is True

    # version.json override check
    fake_app = tmp_path / "app_dir"
    fake_app.mkdir()
    (fake_app / "version.json").write_text(json.dumps({"version": "0.2.5"}), encoding="utf-8")
    monkeypatch.setattr(call_translator, "get_app_dir", lambda: fake_app)
    assert call_translator._resolve_version() == "0.2.5"


def test_subprocess_strict_portable_cli_check_zero_appdata_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = get_app_root()
    portable_root = tmp_path / "PortableSubproc"
    fake_appdata = tmp_path / "FakeAppData"
    fake_appdata.mkdir()

    env = os.environ.copy()
    for k in ("CALL_TRANSLATOR_DATA_DIR", "CALL_TRANSLATOR_CACHE_DIR", "CALL_TRANSLATOR_MODELS_DIR"):
        env.pop(k, None)
    env["CALL_TRANSLATOR_PORTABLE_ROOT"] = str(portable_root)
    env["APPDATA"] = str(fake_appdata)

    proc = subprocess.run(
        [sys.executable, str(root / "app.py"), "--check"],
        cwd=str(root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
    payload = json.loads(proc.stdout)
    assert payload["compliance_ok"] is True
    assert payload["forbidden_packages"] == []
    assert payload["source_violations"] == []
    assert payload["stub_issues"] == []
    assert not (fake_appdata / "CallTranslator").exists()
    assert (portable_root / "cache" / "huggingface").is_dir()
    assert (portable_root / "data").is_dir()
