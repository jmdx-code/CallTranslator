"""Stage-2 real Windows audio routing, WASAPI Loopback, virtual-cable playback, and TranslationSession E2E tests."""

from __future__ import annotations

import gc
import json
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import soxr
import torch

from call_translator.audio.capture import EndpointLoopbackStream
from call_translator.audio.devices import (
    endpoints_conflict,
    enumerate_devices,
    refresh_devices,
    reinit_portaudio,
)
from call_translator.audio.playback import PlaybackController
from call_translator.audio.vad import TwoStageSileroVAD
from call_translator.core.compliance import audit_environment, configure_offline_env, install_f5_stubs
from call_translator.core.config import AppConfig, get_app_root
from call_translator.core.types import (
    Direction,
    ModelTier,
    PendingConfirmation,
    PipelineState,
    SpeechSegment,
    SubtitleRecord,
    UtteranceEvent,
)
from call_translator.pipeline.session import TranslationSession
from call_translator.text.echo_guard import EchoGuard


@pytest.fixture(scope="module", autouse=True)
def _setup_compliance() -> None:
    install_f5_stubs()
    configure_offline_env(True)


def _load_wav_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != 16000:
        wav = soxr.resample(wav, int(sr), 16000).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def _query_gpu_used_mib() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return -1


# ---------------------------------------------------------------------------
# 1. Compliance, Device Enumeration, Conflict Guard & PortAudio Re-init
# ---------------------------------------------------------------------------


def test_device_enumeration_conflict_guard_and_reinit() -> None:
    audit = audit_environment(project_root=get_app_root(), check_stubs=True)
    assert audit.ok is True, f"Compliance audit failed: {audit}"

    inv = enumerate_devices(force_refresh=True)
    assert len(inv.inputs) >= 1, "No WASAPI input devices found"
    assert len(inv.outputs) >= 1, "No WASAPI output devices found"
    assert len(inv.loopbacks) >= 1, "No PyAudioWPatch Endpoint WASAPI Loopback devices found"
    assert all(d.is_loopback for d in inv.loopbacks)

    vc_out = inv.find_output("Voicemod", prefer_virtual_cable=True)
    assert vc_out is not None and vc_out.is_virtual_cable, "Voicemod virtual output missing"
    vc_lb = next((d for d in inv.loopbacks if "voicemod" in d.name.lower()), None)
    assert vc_lb is not None and vc_lb.is_loopback, "Voicemod [Loopback] endpoint missing"

    # Same-endpoint conflict detection (Physical output vs its [Loopback])
    phys_out = next((d for d in inv.outputs if not d.is_virtual_cable), None)
    assert phys_out is not None
    phys_lb = inv.find_loopback(phys_out.name)
    assert phys_lb is not None
    assert endpoints_conflict(phys_out, phys_lb) is True
    assert endpoints_conflict(phys_out, vc_lb) is False

    # PlaybackController must automatically block conflicting monitor output
    warnings: list[str] = []
    pb = PlaybackController(
        primary_device=vc_out,
        monitor_device=phys_out,
        loopback_device=phys_lb,
        monitor_enabled=True,
        on_warning=warnings.append,
    )
    try:
        pb.start()
        assert pb.is_monitor_active is False
        assert warnings and "blocked" in warnings[0].lower()
    finally:
        pb.close()

    # Verify PortAudio cache invalidation / refresh succeeds cleanly repeatedly
    for _ in range(2):
        reinit_portaudio()
        refreshed = refresh_devices()
        assert refreshed.find_output(vc_out.name) is not None
        assert refreshed.find_loopback(vc_lb.name) is not None


# ---------------------------------------------------------------------------
# 2. Real PlaybackController -> Voicemod -> EndpointLoopbackStream + Watchdog + Barge-In
# ---------------------------------------------------------------------------


def test_live_playback_loopback_watchdog_and_barge_in() -> None:
    inv = enumerate_devices(force_refresh=True)
    vc_out = inv.find_output("Voicemod", prefer_virtual_cable=True)
    vc_lb = next((d for d in inv.loopbacks if "voicemod" in d.name.lower()), None)
    if vc_out is None or vc_lb is None:
        pytest.skip("Voicemod Virtual Audio Device output/loopback not present")

    manifest = json.loads((get_app_root() / "bench" / "data" / "burmese_eval_30.json").read_text(encoding="utf-8"))
    sample = manifest[0]
    pcm_16k = _load_wav_16k(Path(sample["clean_path"]))
    pcm_24k = soxr.resample(pcm_16k, 16000, 24000).astype(np.float32)
    # Normalize peak to ~0.65 so WASAPI virtual loopback receives strong clean speech signal
    peak = float(np.max(np.abs(pcm_24k)))
    if peak > 1e-4:
        pcm_24k = (pcm_24k / peak * 0.65).astype(np.float32)

    vad = TwoStageSileroVAD()
    echo_guard = EchoGuard(tail_s=2.0)

    captured_segments: list[SpeechSegment] = []
    watchdog_flushed = threading.Event()
    stream_errors: list[Exception] = []
    cb_lock = threading.Lock()

    def _on_lb_audio(chunk_16k: np.ndarray) -> None:
        segs = vad.feed_audio(chunk_16k)
        if segs:
            with cb_lock:
                captured_segments.extend(segs)

    def _on_inactivity() -> None:
        seg = vad.flush()
        if seg is not None:
            with cb_lock:
                captured_segments.append(seg)
        watchdog_flushed.set()

    loopback = EndpointLoopbackStream(
        vc_lb,
        on_audio=_on_lb_audio,
        on_inactivity=_on_inactivity,
        on_error=stream_errors.append,
        inactivity_timeout_s=0.45,
        watchdog_poll_s=0.10,
    )
    playback = PlaybackController(
        primary_device=vc_out,
        loopback_device=vc_lb,
        echo_guard=echo_guard,
        on_error=stream_errors.append,
    )

    try:
        loopback.start()
        playback.start()
        time.sleep(0.15)

        started_flag = threading.Event()
        completed_flag = threading.Event()
        ok = playback.enqueue(
            pcm_24k,
            sample["norm_text"],
            on_start=started_flag.set,
            on_complete=lambda _done: completed_flag.set(),
        )
        assert ok is True
        assert started_flag.wait(timeout=2.0), "Playback did not start within 2s"

        # EchoGuard must be anchored immediately at playback start
        is_echo, score, _ = echo_guard.is_echo(sample["norm_text"], now=time.monotonic())
        assert is_echo is True and score >= 95.0

        assert completed_flag.wait(timeout=10.0), "Playback did not finish"
        # Persistent OutputStream emits zero-padding after speech ends, triggering VAD hangover;
        # wait briefly for VAD to emit the segment (or flush via watchdog if callbacks pause).
        deadline_seg = time.monotonic() + 2.5
        while time.monotonic() < deadline_seg:
            with cb_lock:
                if captured_segments:
                    break
            time.sleep(0.05)

        with cb_lock:
            segs = list(captured_segments)
        assert not stream_errors, f"Audio stream errors occurred: {stream_errors}"
        assert len(segs) >= 1, "No SpeechSegment captured over Voicemod WASAPI Loopback"
        max_rms = max(s.peak_rms for s in segs)
        total_ms = sum(s.duration_ms for s in segs)
        print(
            f"\n[LiveLoopback] Playback='{vc_out.name}' -> Loopback='{vc_lb.name}' | "
            f"segments={len(segs)}, total_ms={total_ms:.0f}ms, max_peak_rms={max_rms:.4f}"
        )
        assert max_rms > 0.005

        # Test rapid barge_in() & EchoGuard truncation & set_muted(True)
        long_pcm = np.concatenate([pcm_24k, pcm_24k])[: 24000 * 6]
        barge_started = threading.Event()
        barge_done_status: list[bool] = []
        barge_done_ev = threading.Event()

        playback.enqueue(
            long_pcm,
            "မင်္ဂလာပါ ခင်ဗျာ စမ်းသပ်နေပါသည်",
            on_start=barge_started.set,
            on_complete=lambda status: (barge_done_status.append(status), barge_done_ev.set()),
        )
        assert barge_started.wait(timeout=2.0)
        time.sleep(0.15)

        t_barge = time.perf_counter()
        playback.barge_in()
        assert barge_done_ev.wait(timeout=1.0), "barge_in() did not interrupt active playback promptly"
        interrupt_s = time.perf_counter() - t_barge
        print(f"[LiveBargeIn] Interrupted in {interrupt_s * 1000.0:.1f} ms, completed_flag={barge_done_status}")
        assert interrupt_s < 0.4, f"barge_in took {interrupt_s:.3f}s (>= 0.4s)"
        assert barge_done_status == [False]

        # EchoGuard window must expire within ~0.55s after barge_in truncation
        time.sleep(0.6)
        assert echo_guard.is_echo("မင်္ဂလာပါ ခင်ဗျာ စမ်းသပ်နေပါသည်")[0] is False

        # Mute blocks subsequent enqueue calls
        playback.set_muted(True)
        assert playback.muted is True
        assert playback.enqueue(pcm_24k, "muted_test") is False

        # Close persistent PlaybackController and send a finite Burmese speech burst without
        # trailing silence so WASAPI Loopback stops emitting callbacks and triggers the 100ms watchdog.
        playback.close()
        vad.reset()
        with cb_lock:
            captured_segments.clear()
        watchdog_flushed.clear()

        import sounddevice as sd

        burst_48k = soxr.resample(pcm_16k[: 16000 * 2], 16000, int(vc_out.default_sample_rate)).astype(np.float32)
        b_peak = float(np.max(np.abs(burst_48k)))
        if b_peak > 1e-4:
            burst_48k = (burst_48k / b_peak * 0.65).astype(np.float32)
        stereo_burst = np.column_stack([burst_48k, burst_48k])
        with sd.OutputStream(
            device=vc_out.index,
            samplerate=int(vc_out.default_sample_rate),
            channels=2,
            dtype="float32",
        ) as finite_stream:
            finite_stream.write(np.ascontiguousarray(stereo_burst, dtype=np.float32))

        assert watchdog_flushed.wait(timeout=2.0), "100ms loopback silence watchdog did not fire after stream close"
        with cb_lock:
            wd_segs = list(captured_segments)
        assert len(wd_segs) >= 1, "Watchdog fired but VAD did not flush SpeechSegment"
        assert max(s.peak_rms for s in wd_segs) > 0.005
    finally:
        playback.close()
        loopback.stop()


# ---------------------------------------------------------------------------
# 3. Real TranslationSession E2E (Injection + EchoGuard + Confirmation + Export)
# ---------------------------------------------------------------------------


def test_translation_session_e2e_injection_echo_confirm_and_export(tmp_path: Path) -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    vram_baseline = _query_gpu_used_mib()

    cfg = AppConfig(model_tier=ModelTier.FLAGSHIP, confirm_before_speak=False, record_subtitles=False)
    assert cfg.record_subtitles is False
    assert cfg.confirm_before_speak is False

    utterances: list[UtteranceEvent] = []
    subtitles: list[SubtitleRecord] = []
    pending_list: list[PendingConfirmation] = []
    diagnostics: list[tuple[str, str]] = []
    errors: list[tuple[str, Exception | None]] = []
    ev_lock = threading.Lock()

    session = TranslationSession(
        cfg,
        on_utterance=lambda u: _append_locked(ev_lock, utterances, u),
        on_subtitle=lambda s: _append_locked(ev_lock, subtitles, s),
        on_pending_confirmation=lambda p: _append_locked(ev_lock, pending_list, p),
        on_diagnostic=lambda tag, msg: _append_locked(ev_lock, diagnostics, (tag, msg)),
        on_error=lambda msg, exc: _append_locked(ev_lock, errors, (msg, exc)),
    )

    zh_wavs = sorted((get_app_root() / "bench" / "data" / "fleurs_zh_dev" / "dev").glob("*.wav"))
    manifest = json.loads((get_app_root() / "bench" / "data" / "burmese_eval_30.json").read_text(encoding="utf-8"))
    zh_pcm_1 = _load_wav_16k(zh_wavs[1])  # ~4.7s clean Chinese clip
    zh_pcm_2 = _load_wav_16k(zh_wavs[2])  # ~4.8s clean Chinese clip
    my_pcm_distinct = _load_wav_16k(Path(manifest[0]["clean_path"]))

    try:
        # Start headless pipeline (real ML engines + real VAD + real EchoGuard + worker threads)
        session.start(with_audio_io=False)
        assert session.state == PipelineState.RUNNING
        assert session._subtitle_log_path is None

        # A. Direction A injection: Chinese WAV -> ASR -> MT -> BackTrans + F5 TTS + EchoGuard
        segs_a = session.inject_mic_audio(zh_pcm_1, flush=True)
        assert len(segs_a) >= 1
        assert session.wait_for_idle(timeout_s=30.0)

        with ev_lock:
            dir_a_events = [u for u in utterances if u.direction == Direction.DIR_A_ZH_TO_MY and u.status == "completed"]
        assert len(dir_a_events) >= 1, f"Direction A produced no completed event; errors={errors}"
        ev_a = dir_a_events[0]
        assert ev_a.src_text, "Empty Chinese ASR transcript"
        assert ev_a.tgt_text, "Empty Myanmar MT output"
        assert ev_a.back_translation, "Missing always-on back-translation preview"
        assert ev_a.tts_input_text, "Missing post-expansion TTS input text"
        assert "XTERM" not in ev_a.tgt_text.upper()

        # Verify EchoGuard suppresses echoed Myanmar audio injected via inject_loopback_audio
        assert session._tts is not None
        echo_tts = session._tts.synthesize(ev_a.tgt_text)
        assert echo_tts.sample_rate == 24000 and len(echo_tts.pcm_24k) > 0
        # Anchor fresh echo window for this exact TTS playback & feed 16kHz audio into Loopback VAD_B
        session.echo_guard.record_outbound(echo_tts.tts_input_text, echo_tts.duration_s, started_at=time.monotonic())
        echo_16k = soxr.resample(echo_tts.pcm_24k, 24000, 16000).astype(np.float32)
        echo_16k_padded = np.concatenate([echo_16k, np.zeros(8000, dtype=np.float32)])
        session.inject_loopback_audio(echo_16k_padded, flush=True)
        assert session.wait_for_idle(timeout_s=20.0)

        tel_after_echo = session.get_telemetry_snapshot(refresh_vram=True)
        with ev_lock:
            echo_dropped_events = [u for u in utterances if u.is_echo_dropped]
        print(
            f"\n[SessionE2E] DirA: {ev_a.src_text!r} -> {ev_a.tgt_text!r} (back={ev_a.back_translation!r}) | "
            f"echo_dropped={tel_after_echo.echo_dropped_count}"
        )
        assert tel_after_echo.echo_dropped_count >= 1 or len(echo_dropped_events) >= 1

        # Wait past echo window and inject distinct Myanmar speech -> Direction B Chinese subtitle
        time.sleep(max(0.2, echo_tts.duration_s + 2.2))
        my_padded = np.concatenate([my_pcm_distinct, np.zeros(8000, dtype=np.float32)])
        segs_b = session.inject_loopback_audio(my_padded, flush=True)
        assert len(segs_b) >= 1
        assert session.wait_for_idle(timeout_s=20.0)

        with ev_lock:
            dir_b_events = [u for u in utterances if u.direction == Direction.DIR_B_MY_TO_ZH and u.status == "completed"]
        assert len(dir_b_events) >= 1, f"Direction B produced no completed event; errors={errors}"
        ev_b = dir_b_events[0]
        assert ev_b.src_text and ev_b.tgt_text
        print(f"[SessionE2E] DirB: {ev_b.src_text!r} -> {ev_b.tgt_text!r}")

        # B. Critical-scene confirm_before_speak gate + edit & number expansion
        session.set_confirm_before_speak(True)
        session.inject_mic_audio(zh_pcm_2, flush=True)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            if session.list_pending_confirmations():
                break
            time.sleep(0.1)

        pendings = session.list_pending_confirmations()
        assert len(pendings) >= 1, "confirm_before_speak=True did not queue PendingConfirmation"
        p_item = pendings[0]

        approved = session.approve_confirmation(
            p_item.utterance_id,
            edited_my_text="US$3,500 ကျသင့်ပါတယ်",
        )
        assert approved is not None
        assert "သုံးထောင်ငါးရာ ဒေါ်လာ" in approved.tts_input_text
        assert approved.back_translation, "Edited confirmation missing updated back-translation"
        assert session.wait_for_idle(timeout_s=20.0)

        # Verify EchoGuard recorded the post-expansion text
        assert session.echo_guard.is_echo(approved.tts_input_text)[0] is True

        # C. Memory-only subtitle privacy & explicit export (.txt / .srt / .json)
        assert session.config.record_subtitles is False
        assert session._subtitle_log_path is None
        mem_subs = session.get_subtitles()
        assert len(mem_subs) >= 3

        txt_out = session.export_subtitles(tmp_path / "call.txt", fmt="txt")
        srt_out = session.export_subtitles(tmp_path / "call.srt", fmt="srt")
        json_out = session.export_subtitles(tmp_path / "call.json", fmt="json")

        txt_body = txt_out.read_text(encoding="utf-8")
        srt_body = srt_out.read_text(encoding="utf-8")
        json_body = json.loads(json_out.read_text(encoding="utf-8"))

        assert "You:" in txt_body and "Caller:" in txt_body
        assert "-->" in srt_body
        assert isinstance(json_body, list) and len(json_body) == len(mem_subs)

        assert not errors, f"Session emitted errors: {errors}"

        # D. stop() -> IDLE, close() -> releases GPU VRAM cleanly
        session.stop()
        assert session.state == PipelineState.IDLE
    finally:
        session.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    time.sleep(0.3)
    vram_after_close = _query_gpu_used_mib()
    if vram_baseline > 0 and vram_after_close > 0:
        residual_mib = vram_after_close - vram_baseline
        print(
            f"[SessionVRAM] baseline={vram_baseline} MiB, after_close={vram_after_close} MiB, "
            f"residual={residual_mib} MiB"
        )
        # Allow minor CUDA context overhead (~300 MiB); full ~3.6 GiB model allocation must be freed
        assert residual_mib < 500, f"VRAM not released on close(): residual={residual_mib} MiB"


def _append_locked(lock: threading.Lock, target: list, item) -> None:
    with lock:
        target.append(item)


# ---------------------------------------------------------------------------
# 4. Regression: Epoch Sync Across Transitions & wait_for_idle() Completeness
# ---------------------------------------------------------------------------


def test_session_playback_epoch_sync_and_wait_for_idle_regression() -> None:
    """Verify session.barge_in_epoch == playback.epoch and real playback succeeds after state transitions."""
    from types import SimpleNamespace

    inv = enumerate_devices(force_refresh=True)
    vc_out = inv.find_output("Voicemod", prefer_virtual_cable=True)
    if vc_out is None:
        pytest.skip("Voicemod virtual cable output not present")

    zh_wavs = sorted((get_app_root() / "bench" / "data" / "fleurs_zh_dev" / "dev").glob("*.wav"))
    speech_16k = _load_wav_16k(zh_wavs[1])

    class _RegZhAsr:
        def __init__(self):
            self.delay_s = 0.35

        def transcribe(self, _pcm):
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            return SimpleNamespace(text="请确认三千五百美元。", language="zh", latency_ms=5.0)

        def close(self):
            pass

    class _RegMyAsr:
        def transcribe(self, _pcm):
            return SimpleNamespace(raw_syllables="မ င်္ဂ လာ ပါ", merged_text="မင်္ဂလာပါ", latency_ms=5.0)

        def close(self):
            pass

    class _RegTranslator:
        def translate_zh_to_my(self, zh_text, glossary=None, beam_size=2):
            del glossary, beam_size
            return SimpleNamespace(
                src_zh=zh_text,
                en_pivot="Please confirm 3500 USD.",
                tgt_my="ဒေါ်လာ 3500 အတည်ပြုပါ။",
                glossary_hits=[],
                latency_ms=5.0,
            )

        def back_translate_my_to_zh(self, _my, beam_size=1):
            del beam_size
            return "请确认3500美元。"

        def translate_my_to_zh(self, my_text, glossary=None, beam_size=2):
            del glossary, beam_size
            return SimpleNamespace(
                src_my_raw=my_text,
                src_my_merged=my_text,
                tgt_zh="您好。",
                glossary_hits=[],
                latency_ms=5.0,
            )

        def close(self):
            pass

    class _RegTts:
        def synthesize(self, my_text, steps=16):
            del my_text, steps
            sr = 24000
            t = np.arange(int(sr * 0.25), dtype=np.float32) / float(sr)
            tone = (0.20 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
            return SimpleNamespace(
                pcm_24k=tone,
                sample_rate=sr,
                tts_input_text="သုံးထောင်ငါးရာ ဒေါ်လာ အတည်ပြုပါ။",
                duration_s=0.25,
                latency_ms=4.0,
                backend="reg_stub",
            )

        def close(self):
            pass

    zh_asr = _RegZhAsr()
    cfg = AppConfig(
        model_tier=ModelTier.CPU_FALLBACK,
        virtual_cable_name=vc_out.name,
        confirm_before_speak=False,
        record_subtitles=False,
    )
    events: list[UtteranceEvent] = []
    ev_lock = threading.Lock()
    session = TranslationSession(
        cfg,
        on_utterance=lambda u: _append_locked(ev_lock, events, u),
        chinese_asr=zh_asr,
        myanmar_asr=_RegMyAsr(),
        translator=_RegTranslator(),
        tts=_RegTts(),
    )

    def _inject_and_assert_playback(tag: str, min_wait_s: float = 0.0) -> None:
        assert session._playback is not None
        assert session.barge_in_epoch == session._playback.epoch, (
            f"[{tag}] Epoch mismatch: session={session.barge_in_epoch} != playback={session._playback.epoch}"
        )
        with ev_lock:
            before_cnt = len([e for e in events if e.direction == Direction.DIR_A_ZH_TO_MY and e.status == "completed"])

        session.echo_guard.clear()
        t0 = time.perf_counter()
        segs = session.inject_mic_audio(speech_16k, flush=True)
        assert len(segs) >= 1
        idle_ok = session.wait_for_idle(timeout_s=10.0)
        elapsed_s = time.perf_counter() - t0
        assert idle_ok is True, f"[{tag}] wait_for_idle timed out"
        if min_wait_s > 0:
            assert elapsed_s >= min_wait_s, (
                f"[{tag}] wait_for_idle returned early in {elapsed_s:.3f}s (< {min_wait_s:.3f}s)"
            )

        with ev_lock:
            after_cnt = len([e for e in events if e.direction == Direction.DIR_A_ZH_TO_MY and e.status == "completed"])
        assert after_cnt > before_cnt, f"[{tag}] Direction A did not complete playback/backtrans"
        assert session.echo_guard.is_echo("သုံးထောင်ငါးရာ ဒေါ်လာ အတည်ပြုပါ။")[0] is True, (
            f"[{tag}] EchoGuard was not anchored by live PlaybackController start"
        )

    try:
        session.start(with_audio_io=True)

        # 1. Verify wait_for_idle() waits for queued in-flight task (0.35s ASR + 0.25s playback)
        _inject_and_assert_playback("initial_and_wait_for_idle", min_wait_s=0.35)
        zh_asr.delay_s = 0.02

        # 2. barge_in() -> epoch stays synced and subsequent playback succeeds
        session.barge_in()
        _inject_and_assert_playback("after_barge_in")

        # 3. stop() -> start() -> epoch stays synced and playback succeeds
        session.stop()
        session.start(with_audio_io=True)
        _inject_and_assert_playback("after_stop_start")

        # 4. set_tts_muted(True) -> set_tts_muted(False) -> epoch stays synced and playback succeeds
        session.set_tts_muted(True)
        assert session._playback is not None and session.barge_in_epoch == session._playback.epoch
        session.set_tts_muted(False)
        _inject_and_assert_playback("after_mute_unmute")

        # 5. select_devices() reopens streams -> epoch stays synced and playback succeeds
        session.select_devices(virtual_cable_name=vc_out.name)
        _inject_and_assert_playback("after_select_devices")
    finally:
        session.close()
