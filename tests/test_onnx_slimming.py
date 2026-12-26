"""Tests for Milestone M2 ONNX slimming: pure ORT Silero VAD and ONNX Myanmar ASR parity."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr

from call_translator.audio.vad import TwoStageSileroVAD, _PureOnnxSileroVAD, _find_silero_onnx_path
from call_translator.core.compliance import audit_environment
from call_translator.core.config import get_app_root
from call_translator.engines.myanmar_asr import MyanmarASREngine
from call_translator.engines.myanmar_asr_onnx import (
    MyanmarASROnnxEngine,
    MyanmarASRResult,
    resolve_myanmar_asr_onnx_dir,
)


def _top_level_imports(py_path: Path) -> set[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
    mods: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mods.add(node.module.split(".")[0])
    return mods


def test_vad_and_myanmar_onnx_modules_have_no_torch_imports() -> None:
    root = get_app_root()
    vad_imports = _top_level_imports(root / "src" / "call_translator" / "audio" / "vad.py")
    onnx_asr_imports = _top_level_imports(
        root / "src" / "call_translator" / "engines" / "myanmar_asr_onnx.py"
    )
    for forbidden in ("torch", "torchaudio", "silero_vad"):
        assert forbidden not in vad_imports, f"vad.py must not import {forbidden}"
        assert forbidden not in onnx_asr_imports, f"myanmar_asr_onnx.py must not import {forbidden}"


def test_pure_ort_silero_vad_subprocess_zero_torch() -> None:
    root = get_app_root()
    zh_wavs = sorted((root / "bench" / "data" / "fleurs_zh_dev" / "dev").glob("*.wav"))

    if zh_wavs:
        pcm_snippet = (
            f"pcm, sr = sf.read({str(zh_wavs[0])!r}, dtype='float32'); "
            "segs = vad.feed_audio(pcm) + vad.feed_audio(np.zeros(16000, dtype=np.float32)); "
            "last = vad.flush(); "
            "segs = segs + ([last] if last is not None else []); "
            "assert len(segs) >= 1, 'Expected at least 1 VAD speech segment'; "
            "n_segs = len(segs); "
        )
    else:
        pcm_snippet = "n_segs = 0; "

    script = (
        "import sys, numpy as np, soundfile as sf; "
        "from call_translator.audio.vad import TwoStageSileroVAD; "
        "assert 'torch' not in sys.modules, 'torch imported at module load'; "
        "assert 'silero_vad' not in sys.modules, 'silero_vad imported at module load'; "
        "vad = TwoStageSileroVAD(); "
        "assert vad.feed_audio(np.zeros(16000, dtype=np.float32)) == []; "
        + pcm_snippet
        + "assert 'torch' not in sys.modules, 'torch was imported during VAD runtime'; "
        "assert 'torchaudio' not in sys.modules, 'torchaudio was imported during VAD runtime'; "
        "assert 'silero_vad' not in sys.modules, 'silero_vad was imported during VAD runtime'; "
        "print('OK', n_segs)"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "src")
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "OK " in res.stdout


def test_pure_onnx_silero_vad_matches_official_wrapper() -> None:
    torch = pytest.importorskip("torch")
    silero_vad = pytest.importorskip("silero_vad")
    load_silero_vad = silero_vad.load_silero_vad

    onnx_path = _find_silero_onnx_path()
    assert onnx_path.is_file()

    pure = _PureOnnxSileroVAD(onnx_path)
    official = load_silero_vad(onnx=True)
    pure.reset_states()
    official.reset_states()

    zh_wav = sorted((get_app_root() / "bench" / "data" / "fleurs_zh_dev" / "dev").glob("*.wav"))[0]
    pcm, sr = sf.read(str(zh_wav), dtype="float32")
    assert sr == 16000

    max_diff = 0.0
    for start in range(0, len(pcm) - 512 + 1, 512):
        frame = pcm[start : start + 512]
        p_pure = float(pure(frame, 16000).item())
        p_off = float(official(torch.from_numpy(frame), 16000).item())
        diff = abs(p_pure - p_off)
        if diff > max_diff:
            max_diff = diff
    assert max_diff < 1e-5, f"Pure ORT Silero VAD drifted from official wrapper: max_diff={max_diff}"


def test_pure_onnx_silero_vad_empty_input_raises_value_error() -> None:
    pure = _PureOnnxSileroVAD(_find_silero_onnx_path())
    with pytest.raises(ValueError, match="empty"):
        pure(np.zeros(0, dtype=np.float32), 16000)
    with pytest.raises(ValueError, match="empty"):
        pure(np.zeros((0, 512), dtype=np.float32), 16000)


def test_myanmar_asr_onnx_artifacts_and_edge_cases() -> None:
    try:
        onnx_dir = resolve_myanmar_asr_onnx_dir()
    except FileNotFoundError:
        pytest.skip("Local myanmar_asr_onnx model not cached")
    for fname in ("myanmar_asr_ctc.onnx", "mel_fb.npy", "hann_win.npy", "vocab.json", "cmvn.json", "config.json"):
        assert (onnx_dir / fname).is_file(), f"Missing ONNX artifact: {onnx_dir / fname}"

    # Verify original freococo_myanmar_asr files remain intact
    orig_dir = get_app_root() / "bench" / "models" / "freococo_myanmar_asr"
    for fname in ("model.safetensors", "vocab.json", "cmvn.json", "config.json", "model.py"):
        assert (orig_dir / fname).is_file()

    engine = MyanmarASROnnxEngine(model_dir=onnx_dir, device="cpu")
    try:
        short_res = engine.transcribe(np.zeros(800, dtype=np.float32))
        assert isinstance(short_res, MyanmarASRResult)
        assert short_res.merged_text == ""

        silent_res = engine.transcribe(np.zeros(16000, dtype=np.float32))
        assert silent_res.merged_text == ""
    finally:
        engine.close()

    with pytest.raises(RuntimeError, match="closed"):
        engine.transcribe(np.ones(16000, dtype=np.float32) * 0.1)


def test_myanmar_asr_onnx_vs_pytorch_parity_on_real_clips() -> None:
    pytest.importorskip("torch")
    manifest_path = get_app_root() / "bench" / "data" / "burmese_eval_30.json"
    items = json.loads(manifest_path.read_text(encoding="utf-8"))[:6]

    pt_engine = MyanmarASREngine(device="cpu", use_onnx=False)
    ox_engine = MyanmarASREngine(device="cpu", use_onnx=True)
    assert pt_engine._onnx_engine is None
    assert ox_engine._onnx_engine is not None

    try:
        max_logit_diff = 0.0
        for it in items:
            wav, sr = sf.read(it["clean_path"], dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if int(sr) != 16000:
                wav = soxr.resample(wav, int(sr), 16000).astype(np.float32)

            l_pt, n_pt = pt_engine.infer_logits(wav)
            l_ox, n_ox = ox_engine.infer_logits(wav)
            assert n_pt == n_ox
            diff = float(np.max(np.abs(l_pt[0, :n_pt] - l_ox[0, :n_ox])))
            if diff > max_logit_diff:
                max_logit_diff = diff

            r_pt = pt_engine.transcribe(wav)
            r_ox = ox_engine.transcribe(wav)
            assert r_ox.merged_text == r_pt.merged_text
            assert r_ox.raw_syllables == r_pt.raw_syllables

        assert max_logit_diff < 1e-3, f"End-to-end ONNX vs PyTorch logit max_abs_diff={max_logit_diff} >= 1e-3"

        # Also verify exact model-forward parity (< 1e-4) on identical log-mel tensor input
        import torch
        sample_wav, _ = sf.read(items[0]["clean_path"], dtype="float32")
        if sample_wav.ndim > 1:
            sample_wav = sample_wav.mean(axis=1)
        xs_np = ox_engine._onnx_engine.extract_log_mel(sample_wav)
        ilens_np = np.array([xs_np.shape[1]], dtype=np.int64)
        with torch.no_grad():
            pt_logits, pt_lens = pt_engine.model(torch.from_numpy(xs_np), torch.from_numpy(ilens_np))
        ox_logits, ox_lens = ox_engine._onnx_engine.session.run(None, {"xs": xs_np, "ilens": ilens_np})
        assert np.array_equal(pt_lens.numpy(), ox_lens)
        fwd_diff = float(np.max(np.abs(pt_logits[0, : ox_lens[0]].numpy() - ox_logits[0, : ox_lens[0]])))
        assert fwd_diff < 1e-4, f"ONNX model forward max_abs_diff={fwd_diff} >= 1e-4"
    finally:
        pt_engine.close()
        ox_engine.close()


def test_myanmar_asr_onnx_parity_on_test_mp3() -> None:
    pytest.importorskip("torch")
    mp3_path = get_app_root() / "测试.mp3"
    if not mp3_path.is_file():
        pytest.skip("测试.mp3 not present")

    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            str(mp3_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0
    raw = proc.stdout
    if len(raw) % 2:
        raw = raw[:-1]
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    vad = TwoStageSileroVAD()
    segs = vad.feed_audio(pcm)
    last = vad.flush()
    if last is not None:
        segs.append(last)
    assert len(segs) >= 1

    pt_engine = MyanmarASREngine(device="cpu", use_onnx=False)
    ox_engine = MyanmarASROnnxEngine(device="cpu")
    try:
        # Direct full-clip parity
        l_pt, n_pt = pt_engine.infer_logits(pcm)
        l_ox, n_ox = ox_engine.infer_logits(pcm)
        assert n_pt == n_ox
        assert float(np.max(np.abs(l_pt[0, :n_pt] - l_ox[0, :n_ox]))) < 1e-3
        assert ox_engine.transcribe(pcm).merged_text == pt_engine.transcribe(pcm).merged_text

        # VAD-chunked parity
        for seg in segs:
            l_s_pt, n_s_pt = pt_engine.infer_logits(seg.pcm_16k)
            l_s_ox, n_s_ox = ox_engine.infer_logits(seg.pcm_16k)
            assert n_s_pt == n_s_ox
            assert float(np.max(np.abs(l_s_pt[0, :n_s_pt] - l_s_ox[0, :n_s_ox]))) < 1e-3
            assert ox_engine.transcribe(seg.pcm_16k).merged_text == pt_engine.transcribe(seg.pcm_16k).merged_text
    finally:
        pt_engine.close()
        ox_engine.close()


def test_myanmar_asr_onnx_parity_on_test2_mp3_and_persisted_report() -> None:
    root = get_app_root()
    report_path = root / "bench" / "results" / "myanmar_asr_onnx_parity.json"
    if not report_path.is_file():
        pytest.skip(f"Persisted parity report not present: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    datasets = report.get("datasets", {})
    for key in ("测试.mp3", "测试2.mp3", "burmese_eval_30"):
        assert key in datasets, f"Missing {key} in {report_path}"
        assert datasets[key]["text_mismatches"] == 0, f"{key} had text mismatches: {datasets[key]}"
        assert datasets[key]["cer_delta_pct"] == 0.0, f"{key} had non-zero CER delta: {datasets[key]}"
    assert datasets["测试2.mp3"]["vad_segments"] >= 500

    mp3_path = root / "测试2.mp3"
    if not mp3_path.is_file():
        pytest.skip("测试2.mp3 not present")
    pytest.importorskip("torch")

    # Live VAD-chunked parity check on the first 60s slice of 测试2.mp3
    proc = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-t",
            "60",
            "-i",
            str(mp3_path),
            "-f",
            "s16le",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-",
        ],
        capture_output=True,
        timeout=60,
    )
    assert proc.returncode == 0
    raw = proc.stdout
    if len(raw) % 2:
        raw = raw[:-1]
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

    vad = TwoStageSileroVAD()
    segs = vad.feed_audio(pcm)
    last = vad.flush()
    if last is not None:
        segs.append(last)
    assert len(segs) >= 3

    pt_engine = MyanmarASREngine(device="cpu", use_onnx=False)
    ox_engine = MyanmarASROnnxEngine(device="cpu")
    try:
        for seg in segs:
            l_pt, n_pt = pt_engine.infer_logits(seg.pcm_16k, use_amp=False)
            l_ox, n_ox = ox_engine.infer_logits(seg.pcm_16k)
            assert n_pt == n_ox
            assert float(np.max(np.abs(l_pt[0, :n_pt] - l_ox[0, :n_ox]))) < 1e-3
            assert ox_engine.transcribe(seg.pcm_16k).merged_text == pt_engine.transcribe(seg.pcm_16k).merged_text
    finally:
        pt_engine.close()
        ox_engine.close()


def test_audit_environment_passes_with_onnx_packages() -> None:
    res = audit_environment(check_stubs=False)
    assert res.ok, f"Compliance audit failed: {res}"


def test_zero_pytorch_core_modules_have_no_top_level_torch_imports() -> None:
    """Ensure all v0.3.0 zero-PyTorch runtime modules never import torch/torchaudio/transformers at top level."""
    root = get_app_root() / "src" / "call_translator"
    checked = [
        root / "audio" / "devices.py",
        root / "audio" / "vad.py",
        root / "engines" / "tts_types.py",
        root / "engines" / "myanmar_asr_onnx.py",
        root / "engines" / "f5_onnx_tts.py",
        root / "engines" / "mms_onnx_tts.py",
        root / "engines" / "chinese_asr.py",
        root / "engines" / "translator.py",
        root / "engines" / "tts.py",
        root / "engines" / "multilingual_tts.py",
        root / "ui" / "main_window.py",
    ]
    for py_path in checked:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        top_imports: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_imports.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                top_imports.add(node.module.split(".")[0])
        for forbidden in ("torch", "torchaudio", "transformers", "f5_tts", "silero_vad"):
            assert forbidden not in top_imports, f"{py_path.name} has top-level import {forbidden}"


def test_pure_onnx_tts_engines_zero_torch_smoke() -> None:
    """Verify F5MyanmarOnnxTtsEngine and MmsOnnxTtsEngine synthesize audio without importing torch."""
    from call_translator.audio.devices import clear_torch_cache_if_loaded, has_gpu_accelerator
    from call_translator.core.model_paths import resolve_model_status
    from call_translator.engines.f5_onnx_tts import F5MyanmarOnnxTtsEngine
    from call_translator.engines.mms_onnx_tts import MmsOnnxTtsEngine

    assert isinstance(has_gpu_accelerator(), bool)
    clear_torch_cache_if_loaded()

    # Check MMS ONNX Thai & Korean when cached locally
    for lang, key, sample in (
        ("th", "mms_tts_tha_onnx", "สวัสดีครับ"),
        ("ko", "mms_tts_kor_onnx", "안녕하세요"),
    ):
        st = resolve_model_status(key)
        if not st.is_ready:
            continue
        eng = MmsOnnxTtsEngine(lang_code=lang, model_dir=st.resolved_path)
        try:
            res = eng.synthesize(sample)
            assert res.sample_rate == 24000
            assert res.duration_s > 0.2
            assert res.pcm_24k.ndim == 1 and len(res.pcm_24k) > 4000
            assert float(np.sqrt(np.mean(res.pcm_24k ** 2))) > 1e-4
        finally:
            eng.close()

    # Check F5 Myanmar ONNX when cached locally
    st_f5 = resolve_model_status("f5_myanmar_onnx")
    if st_f5.is_ready:
        eng_f5 = F5MyanmarOnnxTtsEngine(model_dir=st_f5.resolved_path, device="cuda", steps=16)
        try:
            res_f5 = eng_f5.synthesize("မင်္ဂလာပါ။")
            assert res_f5.sample_rate == 24000
            assert res_f5.duration_s > 0.3
            assert float(np.sqrt(np.mean(res_f5.pcm_24k ** 2))) > 1e-4
        finally:
            eng_f5.close()
