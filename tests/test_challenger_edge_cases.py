"""Deterministic CPU-only Gate 2 boundary, security, isolation, and edge-case regression tests."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from call_translator.audio.vad import TwoStageSileroVAD, _PureOnnxSileroVAD, _find_silero_onnx_path
from call_translator.core.compliance import audit_environment, install_f5_stubs
from call_translator.core.config import get_app_root
from call_translator.core.model_paths import _safe_delete_path, cleanup_unused_models, import_local_model
from call_translator.core.updater import (
    UpdateManifest,
    UpdateVerificationError,
    _sanitize_asset_name,
    parse_semver,
    stage_update,
    verify_file_sha256,
)
from call_translator.engines.chinese_asr import clean_qwen3_asr_output
from call_translator.engines.multilingual_tts import hangul_to_uroman, japanese_to_kokoro_ipa
from call_translator.engines.myanmar_asr_onnx import MyanmarASROnnxEngine, resolve_myanmar_asr_onnx_dir
from call_translator.languages.registry import LANGUAGE_PROFILES, compute_required_models, get_rule_pack
from call_translator.text.glossary import GlossaryStore, get_glossary_path_for_pair


def _sha256_and_size(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


@pytest.mark.parametrize(
    "bad_entry",
    [
        "../escape.txt",
        r"..\..\data\config.json",
        "sub/../../escape2.txt",
        "/abs.txt",
        r"C:\abs.txt",
        "C:rel.txt",
    ],
)
def test_updater_stage_rejects_zip_slip_paths(tmp_path: Path, bad_entry: str) -> None:
    root = tmp_path / "portable"
    (root / "app").mkdir(parents=True)
    (root / "data").mkdir(parents=True)
    cfg = root / "data" / "config.json"
    cfg.write_text('{"keep": true}', encoding="utf-8")

    pkg = tmp_path / "bad.zip"
    with zipfile.ZipFile(pkg, "w") as zf:
        zf.writestr(bad_entry, "pwned")
    sha, size = _sha256_and_size(pkg)
    manifest = UpdateManifest(version="0.2.1", patch_type="delta", sha256=sha, size=size)

    with pytest.raises(UpdateVerificationError):
        stage_update(pkg, manifest, portable_root=root)

    assert not (root / "app_next").exists()
    assert cfg.read_text(encoding="utf-8") == '{"keep": true}'


def test_updater_stage_rejects_zip_symlinks(tmp_path: Path) -> None:
    root = tmp_path / "portable"
    (root / "app").mkdir(parents=True)
    pkg = tmp_path / "symlink.zip"
    with zipfile.ZipFile(pkg, "w") as zf:
        zi = zipfile.ZipInfo("link_to_data")
        zi.create_system = 3
        zi.external_attr = 0o120777 << 16
        zf.writestr(zi, "../data/config.json")
    sha, size = _sha256_and_size(pkg)
    manifest = UpdateManifest(version="0.2.1", patch_type="delta", sha256=sha, size=size)

    with pytest.raises(UpdateVerificationError):
        stage_update(pkg, manifest, portable_root=root)


@pytest.mark.parametrize(
    "bad_removed",
    [r"..\..\data\config.json", "../models/keep.bin", ".", "", "/data/config.json"],
)
def test_updater_stage_rejects_removed_files_traversal(tmp_path: Path, bad_removed: str) -> None:
    root = tmp_path / "portable"
    (root / "app").mkdir(parents=True)
    (root / "data").mkdir(parents=True)
    cfg = root / "data" / "config.json"
    cfg.write_text('{"keep": true}', encoding="utf-8")

    pkg = tmp_path / "ok.zip"
    with zipfile.ZipFile(pkg, "w") as zf:
        zf.writestr("new.txt", "v2")
    sha, size = _sha256_and_size(pkg)
    manifest = UpdateManifest(
        version="0.2.1",
        patch_type="delta",
        sha256=sha,
        size=size,
        removed_files=[bad_removed],
    )

    with pytest.raises(UpdateVerificationError):
        stage_update(pkg, manifest, portable_root=root)
    assert cfg.read_text(encoding="utf-8") == '{"keep": true}'


def test_verify_file_sha256_deletes_on_hash_or_size_mismatch(tmp_path: Path) -> None:
    bad_hash = tmp_path / "bad_hash.zip"
    bad_hash.write_bytes(b"payload")
    with pytest.raises(UpdateVerificationError):
        verify_file_sha256(bad_hash, "0" * 64, expected_size=7)
    assert not bad_hash.exists()

    bad_size = tmp_path / "bad_size.zip"
    bad_size.write_bytes(b"payload")
    real_sha = hashlib.sha256(b"payload").hexdigest()
    with pytest.raises(UpdateVerificationError):
        verify_file_sha256(bad_size, real_sha, expected_size=999)
    assert not bad_size.exists()

    for bad_asset in ("C:evil.zip", "../evil.zip", r"a\b.zip", ".", "..", ""):
        with pytest.raises(UpdateVerificationError):
            _sanitize_asset_name(bad_asset)
    with pytest.raises(UpdateVerificationError):
        parse_semver("0.2.1-alpha/../../evil")


def test_strict_portable_env_lockout_subprocess_and_leak_detection(tmp_path: Path) -> None:
    proot = (tmp_path / "portable_root").resolve()
    repo_src = (get_app_root() / "src").resolve()

    env = os.environ.copy()
    for var in (
        "TORCH_HOME",
        "TORCH_EXTENSIONS_DIR",
        "NUMBA_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
        "XDG_DATA_HOME",
        "XDG_CONFIG_HOME",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HUGGINGFACE_HUB_CACHE",
        "TRANSFORMERS_CACHE",
    ):
        env[var] = rf"C:\Users\Public\LEAKED_{var}"
    for override in ("CALL_TRANSLATOR_DATA_DIR", "CALL_TRANSLATOR_MODELS_DIR", "CALL_TRANSLATOR_CACHE_DIR"):
        env.pop(override, None)
    env["CALL_TRANSLATOR_PORTABLE_ROOT"] = str(proot)
    env["PYTHONPATH"] = str(repo_src)

    script = f"""
import json, os
from pathlib import Path
import call_translator
from call_translator.core.portable import audit_portable_isolation
from call_translator.core.model_paths import resolve_model_status

proot = Path({str(proot)!r}).resolve()
cache_dir = (proot / "cache").resolve()
iso = audit_portable_isolation()
vars_checked = ["TORCH_HOME", "HF_HOME", "HF_HUB_CACHE", "NUMBA_CACHE_DIR", "XDG_CACHE_HOME"]
inside = all(Path(os.environ[v]).resolve().is_relative_to(cache_dir) for v in vars_checked)
st_my = resolve_model_status("freococo_myanmar_asr")

os.environ["HF_HOME"] = str((Path.home() / ".cache" / "huggingface").resolve())
leak_iso = audit_portable_isolation()

print(json.dumps({{
    "iso_ok": iso.ok,
    "inside": inside,
    "my_ready": st_my.is_ready,
    "leak_ok": leak_iso.ok,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=30)
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["iso_ok"] is True
    assert payload["inside"] is True
    assert payload["my_ready"] is False
    assert payload["leak_ok"] is False


def test_cleanup_unused_models_protects_bench_models_and_host_cache(tmp_path: Path) -> None:
    root = tmp_path / "app_root"
    (root / "models" / "piper_en_us_onnx").mkdir(parents=True)
    (root / "models" / "piper_en_us_onnx" / "en_US-lessac-medium.onnx").write_bytes(b"KEEP")
    (root / "models" / "piper_vi_vn_onnx").mkdir(parents=True)
    (root / "models" / "piper_vi_vn_onnx" / "vi_VN-vais1000-medium.onnx").write_bytes(b"DROP")
    (root / "bench" / "models" / "freococo_myanmar_asr").mkdir(parents=True)
    (root / "bench" / "models" / "freococo_myanmar_asr" / "model.safetensors").write_bytes(b"SAFE")
    (root / "cache" / "huggingface" / "hub" / "models--rhasspy--piper-voices").mkdir(parents=True)
    (root / "cache" / "huggingface" / "hub" / "models--rhasspy--piper-voices" / "blob").write_bytes(b"SHARED")
    (root / "cache" / "huggingface" / "hub" / "models--facebook--mms-tts-tha").mkdir(parents=True)
    (root / "cache" / "huggingface" / "hub" / "models--facebook--mms-tts-tha" / "blob").write_bytes(b"UNUSED")

    summary = cleanup_unused_models(["piper_en_us_onnx"], app_root=root)
    assert "piper_vi_vn_onnx" in summary["removed_keys"]
    assert (root / "models" / "piper_en_us_onnx" / "en_US-lessac-medium.onnx").is_file()
    assert not (root / "models" / "piper_vi_vn_onnx").exists()
    assert (root / "bench" / "models" / "freococo_myanmar_asr" / "model.safetensors").is_file()
    assert (root / "cache" / "huggingface" / "hub" / "models--rhasspy--piper-voices" / "blob").is_file()
    assert not (root / "cache" / "huggingface" / "hub" / "models--facebook--mms-tts-tha").exists()

    with pytest.raises(RuntimeError, match="bench/models"):
        _safe_delete_path(root / "bench" / "models" / "freococo_myanmar_asr", (root / "models",), app_root=root)
    with pytest.raises(RuntimeError, match="host cache"):
        _safe_delete_path(Path.home() / ".cache", (root / "models",), app_root=root)

    # Empty file rejected by import_local_model
    empty_src = tmp_path / "Hy-MT2-1.8B-Q4_K_M.gguf"
    empty_src.write_bytes(b"")
    with pytest.raises(ValueError, match="0 字节"):
        import_local_model("hy_mt2_1_8b_gguf", empty_src, app_root=root)


def test_vad_pure_import_and_audio_edge_cases() -> None:
    repo_src = (get_app_root() / "src").resolve()
    for mod in ("call_translator.audio.vad", "call_translator.engines.myanmar_asr_onnx"):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import json, sys; sys.path.insert(0, {str(repo_src)!r}); "
                    f"import {mod}; "
                    "print(json.dumps({'torch': 'torch' in sys.modules, 'torchaudio': 'torchaudio' in sys.modules}))"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr
        mods = json.loads(proc.stdout.strip())
        assert mods == {"torch": False, "torchaudio": False}, f"{mod} imported torch/torchaudio: {mods}"

    vad = TwoStageSileroVAD()
    assert vad.feed_audio(np.zeros(0, dtype=np.float32)) == []
    assert vad.flush() is None
    assert vad.feed_audio(np.zeros(16000, dtype=np.float32)) == []
    assert vad.flush() is None

    # 0.05s (800 samples, non-multiple of 512)
    t = np.arange(800, dtype=np.float32) / 16000.0
    loud_short = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    assert vad.feed_audio(loud_short) == []
    assert vad.flush() is None

    # Non-multiple of 512 + NaN/Inf + stereo
    rng = np.random.default_rng(0)
    stereo_odd = rng.normal(0, 0.001, (16123, 2)).astype(np.float32)
    stereo_odd[10, 0] = np.nan
    stereo_odd[11, 1] = np.inf
    assert vad.feed_audio(stereo_odd) == []
    assert vad.flush() is None

    pure = _PureOnnxSileroVAD(_find_silero_onnx_path())
    for bad_len in (0, 1, 511, 513):
        with pytest.raises(ValueError):
            pure(np.zeros(bad_len, dtype=np.float32), 16000)


def test_myanmar_onnx_asr_cpu_edge_cases() -> None:
    try:
        onnx_dir = resolve_myanmar_asr_onnx_dir()
    except FileNotFoundError:
        pytest.skip("Local myanmar_asr_onnx model not cached")
    engine = MyanmarASROnnxEngine(model_dir=onnx_dir, device="cpu")
    try:
        t_short = np.arange(800, dtype=np.float32) / 16000.0
        loud_short = 0.5 * np.sin(2 * np.pi * 440.0 * t_short)
        loud_015 = 0.3 * np.sin(2 * np.pi * 300.0 * (np.arange(2400, dtype=np.float32) / 16000.0))
        odd_nan = np.where(
            np.arange(16123) == 10,
            np.nan,
            0.1 * np.sin(np.arange(16123, dtype=np.float32) * 0.1),
        ).astype(np.float32)

        for arr in (
            np.zeros(0, dtype=np.float32),
            np.zeros(16000, dtype=np.float32),
            loud_short,
            loud_015,
            odd_nan,
        ):
            res = engine.transcribe(arr)
            assert isinstance(res.merged_text, str)
    finally:
        engine.close()


def test_multilingual_isolation_text_helpers_and_compliance(tmp_path: Path) -> None:
    g_zh_my = GlossaryStore.for_pair("zh", "my", data_dir=tmp_path)
    g_zh_en = GlossaryStore.for_pair("zh", "en", data_dir=tmp_path)
    g_ja_ko = GlossaryStore.for_pair("ja", "ko", data_dir=tmp_path)
    assert len(g_zh_my.list_entries()) > 0
    assert len(g_zh_en.list_entries()) == 0
    assert len(g_ja_ko.list_entries()) == 0

    corrupt_ja_ko = get_glossary_path_for_pair("ja", "ko", data_dir=tmp_path)
    corrupt_ja_ko.parent.mkdir(parents=True, exist_ok=True)
    corrupt_ja_ko.write_text("{CORRUPTED JSON", encoding="utf-8")
    assert len(GlossaryStore.for_pair("ja", "ko", data_dir=tmp_path).list_entries()) == 0

    for code in LANGUAGE_PROFILES:
        rp = get_rule_pack(code)
        assert rp.split_clauses("") == []
        assert rp.prepare_for_tts("") == ""
        if code != "zh":
            assert rp.preprocess_for_mt("纯本地测试") == "纯本地测试"
        if code != "my":
            assert rp.prepare_for_tts("123") == "123"

    for loc in LANGUAGE_PROFILES:
        for rem in LANGUAGE_PROFILES:
            plan = compute_required_models(loc, rem, listen_only=False)
            assert len(plan.required_model_keys) == len(set(plan.required_model_keys))

    assert hangul_to_uroman("") == ""
    assert hangul_to_uroman("한국어 ㄱㄴㅏ 2026년.") == "hangugeo gna 2026nyeon."
    assert hangul_to_uroman("테스트\u1100\u1161") == "teseuteuga"

    assert japanese_to_kokoro_ipa("") == ""
    ipa = japanese_to_kokoro_ipa("東京スカイツリーへようこそ！123 Hello.")
    assert "toːkʲoː" in ipa and "123 Hello." in ipa

    assert clean_qwen3_asr_output("") == ""
    assert clean_qwen3_asr_output("<think>reason</think>你好") == "你好"
    assert clean_qwen3_asr_output("<think>unclosed") == ""
    assert clean_qwen3_asr_output("language Vietnamese\nXin chào") == "Xin chào"
    assert clean_qwen3_asr_output("language English\n<asr_text>Hello</asr_text><|im_end|>") == "Hello"
    assert clean_qwen3_asr_output("language None") == ""
    assert clean_qwen3_asr_output("language English") == ""
    assert clean_qwen3_asr_output("language learning is fun") == "language learning is fun"
    assert clean_qwen3_asr_output("language model works well") == "language model works well"

    assert audit_environment(check_stubs=False).ok
    install_f5_stubs()
    assert audit_environment(check_stubs=True).ok
