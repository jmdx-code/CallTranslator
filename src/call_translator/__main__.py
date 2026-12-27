"""Unified CLI & PySide6 GUI entrypoint for CallTranslator."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from . import __version__
from .core.portable import (
    audit_portable_isolation,
    bootstrap_portable_env,
    get_portable_root,
    is_strict_portable_mode,
)

bootstrap_portable_env()

from .core.compliance import audit_environment, configure_offline_env, ensure_std_streams, install_f5_stubs
from .core.config import load_config
from .core.model_paths import all_required_models_cached, inspect_all_models, inspect_required_models
from .core.types import ModelTier, SessionMode, UsageScenario
from .core.updater import check_pending_rollback_on_direct_launch, confirm_update_healthy
from .core.vram import probe_gpu_vram
from .languages.planner import plan_scenario


def run_preflight_check() -> int:
    """Print compliance, local model cache, and audio device summary; return 0 when healthy."""
    ensure_std_streams()
    bootstrap_portable_env(ensure_dirs=True)
    install_f5_stubs()
    cfg = load_config()
    listen_only = cfg.session_mode == SessionMode.LISTEN_ONLY
    if cfg.offline_only and all_required_models_cached(
        tier=cfg.model_tier,
        local_lang=cfg.local_lang,
        remote_lang=cfg.remote_lang,
        listen_only=listen_only,
    ):
        configure_offline_env(True)

    audit = audit_environment(check_stubs=True)
    iso = audit_portable_isolation()
    models = inspect_all_models()
    cached_count = sum(1 for m in models if m.is_ready)
    req_models = inspect_required_models(
        cfg.local_lang,
        cfg.remote_lang,
        listen_only=listen_only,
        tier=cfg.model_tier,
    )
    req_cached_count = sum(1 for m in req_models if m.is_ready)

    from .audio.devices import enumerate_devices, query_gpu_vram_mib

    inv = enumerate_devices(force_refresh=False)
    rec = inv.recommended_defaults()
    total_vram, used_vram, _ = query_gpu_vram_mib()
    gpu_info = probe_gpu_vram()
    scen = cfg.effective_scenario
    try:
        plan = plan_scenario(
            cfg.remote_lang,
            scen,
            available_vram_mib=gpu_info.free_mib,
            requested_tier=cfg.quality_tier,
            local_lang=cfg.local_lang,
        )
        plan_summary = {
            "selected_tier": plan.selected_tier,
            "recipe": plan.recipe_display_zh,
            "uses_dual_asr": plan.uses_dual_asr,
            "estimated_vram_mib": plan.estimated_vram_mib,
            "required_model_keys": list(plan.required_model_keys),
        }
    except Exception:
        plan_summary = None

    summary = {
        "version": __version__,
        "compliance_ok": audit.ok,
        "portable_ok": iso.ok,
        "portable_issues": iso.issues,
        "offline_env_ready": audit.offline_env_ready,
        "forbidden_packages": audit.forbidden_packages,
        "source_violations": audit.source_violations,
        "stub_issues": audit.stub_issues,
        "local_lang": cfg.local_lang,
        "remote_lang": cfg.remote_lang,
        "usage_scenario": scen.value,
        "session_mode": scen.value,
        "quality_tier": cfg.quality_tier,
        "model_tier": cfg.model_tier.value,
        "execution_plan": plan_summary,
        "required_models_cached": f"{req_cached_count}/{len(req_models)}",
        "required_models": [
            {
                "key": m.key,
                "repo_id": m.repo_id,
                "source": m.source,
                "is_ready": m.is_ready,
            }
            for m in req_models
        ],
        "models_cached": f"{cached_count}/{len(models)}",
        "models": [
            {
                "key": m.key,
                "repo_id": m.repo_id,
                "source": m.source,
                "is_ready": m.is_ready,
            }
            for m in models
        ],
        "audio_devices": {
            "inputs": len(inv.inputs),
            "outputs": len(inv.outputs),
            "loopbacks": len(inv.loopbacks),
            "recommended_mic": rec["mic"].name if rec["mic"] else None,
            "recommended_virtual_cable": rec["virtual_cable"].name if rec["virtual_cable"] else None,
            "recommended_loopback": rec["loopback"].name if rec["loopback"] else None,
            "recommended_monitor": rec["monitor"].name if rec["monitor"] else None,
        },
        "gpu_vram_mib": {
            "gpu_name": gpu_info.gpu_name,
            "total": total_vram if total_vram > 0 else gpu_info.total_mib,
            "used": used_vram if used_vram >= 0 else gpu_info.used_mib,
            "free": gpu_info.free_mib,
            "safe_budget": gpu_info.safe_budget_mib,
        },
    }
    _safe_print_json(summary)
    return 0 if audit.ok else 1


def run_verify_startup() -> int:
    """Run startup compliance + portable isolation verification and confirm pending hot-update healthy."""
    ensure_std_streams()
    bootstrap_portable_env(ensure_dirs=True)
    install_f5_stubs()
    portable_root = get_portable_root()

    try:
        cfg = load_config()
        audit = audit_environment(check_stubs=True)
        iso = audit_portable_isolation(portable_root=portable_root)
        ok = bool(audit.ok and iso.ok)
        pending = confirm_update_healthy(portable_root) if ok else None
        payload = {
            "ok": ok,
            "version": __version__,
            "portable_root": str(portable_root),
            "strict_portable": is_strict_portable_mode(),
            "compliance_ok": audit.ok,
            "portable_ok": iso.ok,
            "portable_issues": iso.issues,
            "forbidden_packages": audit.forbidden_packages,
            "source_violations": audit.source_violations,
            "stub_issues": audit.stub_issues,
            "local_lang": cfg.local_lang,
            "remote_lang": cfg.remote_lang,
            "update_confirmed": bool(pending is not None and pending.status == "confirmed"),
            "pending_status": pending.status if pending is not None else None,
        }
        _safe_print_json(payload)
        return 0 if ok else 1
    except Exception as exc:
        _safe_print_json(
            {
                "ok": False,
                "version": __version__,
                "portable_root": str(portable_root),
                "error": str(exc),
                "update_confirmed": False,
            }
        )
        return 1


def _safe_print_json(payload: dict) -> None:
    try:
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
    except UnicodeEncodeError:
        print(json.dumps(payload, ensure_ascii=True, indent=2), flush=True)


def _measure_trailing_silence_s(pcm_24k, sample_rate: int = 24000) -> float:
    import numpy as np

    wav = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
    if wav.size == 0:
        return 0.0
    frame_len = max(1, int(round(sample_rate * 0.01)))
    n_frames = len(wav) // frame_len
    if n_frames == 0:
        return 0.0
    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    peak_rms = float(np.max(rms)) if rms.size else 0.0
    if peak_rms <= 1e-6:
        return float(len(wav)) / float(sample_rate)
    thresh = max((10.0 ** (-42.0 / 20.0)) * peak_rms, 10.0 ** (-52.0 / 20.0))
    active = np.where(rms >= thresh)[0]
    if active.size == 0:
        return float(len(wav)) / float(sample_rate)
    last_active_end = (int(active[-1]) + 1) * frame_len
    return round(max(0.0, float(len(wav) - last_active_end) / float(sample_rate)), 3)


def run_e2e_verify(out_path: str | None = None) -> int:
    """Run self-contained 5-model + WASAPI Loopback + virtual-cable E2E verification."""
    import threading
    import time
    from pathlib import Path

    import numpy as np
    import soxr

    ensure_std_streams()
    bootstrap_portable_env(ensure_dirs=True)
    install_f5_stubs()
    cfg = load_config()
    if cfg.offline_only and all_required_models_cached(
        tier=ModelTier.FLAGSHIP,
        local_lang=cfg.local_lang,
        remote_lang=cfg.remote_lang,
        listen_only=False,
    ):
        configure_offline_env(True)

    from .audio.capture import EndpointLoopbackStream
    from .audio.devices import enumerate_devices, normalize_endpoint_name, query_gpu_vram_mib
    from .audio.playback import PlaybackController
    from .audio.postprocess import probe_audio_ffmpeg
    from .audio.vad import TwoStageSileroVAD
    from .core.types import Direction, ModelTier, SubtitleRecord, UtteranceEvent
    from .pipeline.session import TranslationSession
    from .text.echo_guard import EchoGuard
    from .text.glossary import GlossaryStore

    errors: list[str] = []
    inv = enumerate_devices(force_refresh=False)
    rec = inv.recommended_defaults()
    vc_dev = rec.get("virtual_cable")
    lb_dev = rec.get("loopback")

    # Prefer loopback endpoint matching the virtual cable output when available
    vc_loopback = None
    if vc_dev is not None:
        vc_key = normalize_endpoint_name(vc_dev)
        vc_loopback = next((d for d in inv.loopbacks if normalize_endpoint_name(d) == vc_key), None)
    active_lb = vc_loopback or lb_dev

    total_base, used_base, proc_base = query_gpu_vram_mib()
    cfg.model_tier = ModelTier.FLAGSHIP
    cfg.confirm_before_speak = False
    cfg.record_subtitles = False

    session = TranslationSession(config=cfg, glossary=GlossaryStore())
    subtitles_seen: list[SubtitleRecord] = []
    utterances_seen: list[UtteranceEvent] = []
    ev_lock = threading.Lock()

    def _on_sub(r: SubtitleRecord) -> None:
        with ev_lock:
            subtitles_seen.append(r)

    def _on_utt(u: UtteranceEvent) -> None:
        with ev_lock:
            utterances_seen.append(u)

    session.on_subtitle = _on_sub
    session.on_utterance = _on_utt

    vram_loaded_used = -1
    vram_loaded_proc = -1
    vram_delta_mib = -1
    vram_budget_mib = 4915

    dir_a_ok = False
    dir_b_ok = False
    echo_guard_ok = False
    barge_in_ok = False
    loopback_captured_segments = 0
    trailing_silence_s = -1.0
    dir_a_detail: dict = {}
    dir_b_detail: dict = {}

    try:
        session.load_models(ModelTier.FLAGSHIP)
        total_loaded, vram_loaded_used, vram_loaded_proc = query_gpu_vram_mib()
        if used_base >= 0 and vram_loaded_used >= 0:
            vram_delta_mib = max(0, vram_loaded_used - used_base)
        elif vram_loaded_proc >= 0:
            vram_delta_mib = vram_loaded_proc

        # 1. Direction A: MT (zh -> en -> my + glossary) + F5-TTS + Back-Translation
        zh_input = "请确认3500美元清关费和型号A200发送到仰光。"
        mt_res = session._translator.translate_zh_to_my(
            zh_input,
            glossary=session.glossary,
            beam_size=cfg.mt_beam_size,
        )
        tts_res = session._tts.synthesize(mt_res.tgt_my, steps=cfg.effective_tts_steps())
        back_zh = session._translator.back_translate_my_to_zh(
            mt_res.tgt_my,
            beam_size=cfg.back_translation_beam_size,
        )

        trailing_silence_s = _measure_trailing_silence_s(tts_res.pcm_24k, sample_rate=24000)
        ff_probe = probe_audio_ffmpeg(pcm=tts_res.pcm_24k, sample_rate=24000)
        if ff_probe.get("ffmpeg_available") and ff_probe.get("trailing_silence_s") is not None:
            trailing_silence_s = max(trailing_silence_s, float(ff_probe["trailing_silence_s"]))

        glossary_ok = ("အကောက်ခွန်ရှင်းလင်းခ" in mt_res.tgt_my) and ("ရန်ကုန်" in mt_res.tgt_my) and ("XTERM" not in mt_res.tgt_my)
        number_ok = "သုံးထောင်ငါးရာ" in tts_res.tts_input_text
        silence_ok = (tts_res.pcm_24k.size > 0) and (trailing_silence_s <= 0.25)
        back_ok = bool(back_zh.strip())
        dir_a_ok = glossary_ok and number_ok and silence_ok and back_ok
        dir_a_detail = {
            "zh_input": zh_input,
            "en_pivot": mt_res.en_pivot,
            "tgt_my": mt_res.tgt_my,
            "tts_input_text": tts_res.tts_input_text,
            "back_translation": back_zh,
            "glossary_hits": mt_res.glossary_hits,
            "duration_s": round(tts_res.duration_s, 3),
            "trailing_silence_s": trailing_silence_s,
            "glossary_ok": glossary_ok,
            "number_ok": number_ok,
            "silence_ok": silence_ok,
            "back_ok": back_ok,
        }
        if not dir_a_ok:
            errors.append(f"Direction A check incomplete: {dir_a_detail}")

        # 2. Real Live Audio Routing: PlaybackController -> Voicemod -> EndpointLoopbackStream -> VAD + barge_in
        captured_pcm_chunks: list[np.ndarray] = []
        captured_segs = []
        if vc_dev is not None and active_lb is not None and tts_res.pcm_24k.size > 0:
            vad_cap = TwoStageSileroVAD(
                rms_floor=cfg.vad_rms_floor,
                speech_threshold=cfg.vad_speech_threshold,
                neg_threshold=cfg.vad_neg_threshold,
                preroll_frames=cfg.vad_preroll_frames,
                min_speech_ms=cfg.vad_min_speech_ms,
                hangover_silence_ms=cfg.vad_hangover_silence_ms,
                max_utterance_ms=cfg.vad_max_utterance_ms,
            )
            cap_lock = threading.Lock()
            echo_live = EchoGuard(tail_s=cfg.echo_window_tail_s)

            def _on_lb_audio(pcm_16k: np.ndarray) -> None:
                with cap_lock:
                    captured_pcm_chunks.append(pcm_16k)
                    segs = vad_cap.feed_audio(pcm_16k)
                    if segs:
                        captured_segs.extend(segs)

            def _on_lb_inactivity() -> None:
                with cap_lock:
                    if vad_cap.in_speech:
                        tail = vad_cap.flush()
                        if tail is not None:
                            captured_segs.append(tail)

            lb_stream = EndpointLoopbackStream(
                active_lb,
                on_audio=_on_lb_audio,
                on_inactivity=_on_lb_inactivity,
                inactivity_timeout_s=0.45,
                watchdog_poll_s=0.10,
            )
            playback = PlaybackController(
                primary_device=vc_dev,
                echo_guard=echo_live,
            )
            try:
                lb_stream.start()
                playback.start()
                time.sleep(0.15)
                done_ev = threading.Event()
                playback.enqueue(
                    tts_res.pcm_24k,
                    tts_res.tts_input_text,
                    on_complete=lambda _ok: done_ev.set(),
                )
                done_ev.wait(timeout=max(4.0, tts_res.duration_s + 3.0))
                time.sleep(0.65)
                with cap_lock:
                    if vad_cap.in_speech:
                        tail = vad_cap.flush()
                        if tail is not None:
                            captured_segs.append(tail)
                    loopback_captured_segments = len(captured_segs)

                # Test barge-in cancellation on active playback
                interrupted_flags: list[bool] = []
                barge_ev = threading.Event()
                playback.enqueue(
                    tts_res.pcm_24k,
                    tts_res.tts_input_text,
                    on_complete=lambda ok_flag: (interrupted_flags.append(ok_flag), barge_ev.set()),
                )
                time.sleep(0.12)
                playback.barge_in()
                barge_ev.wait(timeout=2.0)
                barge_in_ok = bool(interrupted_flags) and (interrupted_flags[0] is False)
            finally:
                playback.close()
                lb_stream.stop()
        else:
            errors.append("Missing virtual cable or loopback endpoint for live audio routing test.")

        # 3. Full TranslationSession orchestration: Dir B ASR->MT + EchoGuard check
        # Prefer loopback-captured speech segment if Voicemod->Loopback captured it; else resampled TTS 16k
        pcm_16k_tts = np.ascontiguousarray(
            soxr.resample(tts_res.pcm_24k, 24000, 16000).astype(np.float32),
            dtype=np.float32,
        )
        # Pad 0.6s trailing silence so VAD finalizes cleanly on injection
        pcm_16k_padded = np.concatenate([pcm_16k_tts, np.zeros(int(16000 * 0.6), dtype=np.float32)])

        session.start(with_audio_io=False)
        # 3a. Verify Direction B produces a Chinese subtitle when no echo is active
        session.echo_guard.clear()
        session.inject_loopback_audio(pcm_16k_padded, flush=True)
        session.wait_for_idle(timeout_s=15.0)

        with ev_lock:
            dir_b_subs = [s for s in subtitles_seen if s.direction == Direction.DIR_B_MY_TO_ZH]
        if dir_b_subs:
            dir_b_ok = bool(dir_b_subs[-1].source_text.strip()) and bool(dir_b_subs[-1].translated_text.strip())
            dir_b_detail = {
                "my_asr_merged": dir_b_subs[-1].source_text,
                "tgt_zh": dir_b_subs[-1].translated_text,
                "e2e_ms": dir_b_subs[-1].e2e_ms,
                "loopback_segments": loopback_captured_segments,
            }
        else:
            errors.append("Direction B produced no Chinese subtitle on injected TTS audio.")

        # 3b. Verify EchoGuard drops matching incoming speech when outbound TTS was just played
        session.echo_guard.record_outbound(tts_res.tts_input_text, tts_res.duration_s, started_at=time.monotonic())
        session.inject_loopback_audio(pcm_16k_padded, flush=True)
        session.wait_for_idle(timeout_s=15.0)
        with ev_lock:
            echo_drops = [u for u in utterances_seen if u.is_echo_dropped]
        echo_guard_ok = len(echo_drops) >= 1
        if not echo_guard_ok:
            errors.append("EchoGuard did not drop simulated acoustic echo.")

        # Sample peak VRAM again after bidirectional run
        _, peak_used, peak_proc = query_gpu_vram_mib()
        if peak_used > vram_loaded_used:
            vram_loaded_used = peak_used
            if used_base >= 0:
                vram_delta_mib = max(vram_delta_mib, peak_used - used_base)
        if peak_proc > vram_loaded_proc:
            vram_loaded_proc = peak_proc

    except Exception as exc:
        errors.append(f"E2E exception: {exc}")
    finally:
        try:
            session.stop()
        except Exception:
            pass
        try:
            session.close()
        except Exception:
            pass

    vram_ok = (vram_delta_mib <= vram_budget_mib) if vram_delta_mib >= 0 else True
    if not vram_ok:
        errors.append(f"VRAM delta {vram_delta_mib} MiB exceeded {vram_budget_mib} MiB budget.")

    loopback_ok = (loopback_captured_segments >= 1) if vc_loopback is not None else (len(captured_pcm_chunks) >= 1)
    if vc_loopback is not None and loopback_captured_segments < 1:
        errors.append("Voicemod -> EndpointLoopbackStream captured 0 VAD speech segments.")

    ok = bool(dir_a_ok and dir_b_ok and echo_guard_ok and barge_in_ok and loopback_ok and vram_ok and not errors)
    summary = {
        "ok": ok,
        "virtual_cable_device": vc_dev.name if vc_dev else None,
        "loopback_device": active_lb.name if active_lb else None,
        "vram_baseline_mib": used_base,
        "vram_loaded_mib": vram_loaded_used,
        "vram_delta_mib": vram_delta_mib,
        "vram_process_mib": vram_loaded_proc,
        "vram_budget_mib": vram_budget_mib,
        "vram_ok": vram_ok,
        "loopback_captured_segments": loopback_captured_segments,
        "barge_in_ok": barge_in_ok,
        "dir_a_ok": dir_a_ok,
        "dir_b_ok": dir_b_ok,
        "echo_guard_ok": echo_guard_ok,
        "trailing_silence_s": trailing_silence_s,
        "dir_a_detail": dir_a_detail,
        "dir_b_detail": dir_b_detail,
        "errors": errors,
    }
    if out_path:
        target = Path(out_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    _safe_print_json(summary)
    return 0 if ok else 1


def launch_gui(argv: Sequence[str] | None = None) -> int:
    """Initialize compliance environment and launch the PySide6 Control Studio."""
    ensure_std_streams()
    bootstrap_portable_env(ensure_dirs=True)
    portable_root = get_portable_root()
    if check_pending_rollback_on_direct_launch(portable_root):
        return 1

    install_f5_stubs()
    cfg = load_config()
    if cfg.offline_only and all_required_models_cached(
        tier=cfg.model_tier,
        local_lang=cfg.local_lang,
        remote_lang=cfg.remote_lang,
        listen_only=(cfg.session_mode == SessionMode.LISTEN_ONLY),
    ):
        configure_offline_env(True)

    from PySide6.QtWidgets import QApplication

    from .ui.main_window import MainWindow
    from .ui.theme import apply_studio_theme

    qt_args = [sys.argv[0], *list(argv or ())]
    app = QApplication(qt_args)
    app.setApplicationName("CallTranslator")
    app.setOrganizationName("CallTranslatorLocal")
    apply_studio_theme(app)

    window = MainWindow(config=cfg)
    window.show()
    confirm_update_healthy(portable_root)
    return int(app.exec())


def main(argv: Sequence[str] | None = None) -> int:
    ensure_std_streams()
    parser = argparse.ArgumentParser(
        prog="call-translator",
        description="Purely local, API-free bidirectional multilingual call translator.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run compliance, local model cache, and audio device check, then exit.",
    )
    parser.add_argument(
        "--verify-startup",
        action="store_true",
        help="Run startup compliance & portable isolation checks and confirm healthy update, then exit.",
    )
    parser.add_argument(
        "--verify-e2e",
        action="store_true",
        help="Run self-contained 5-model + WASAPI Loopback + virtual-cable E2E verification, then exit.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Optional output JSON path for --verify-e2e summary.",
    )
    args, unknown = parser.parse_known_args(list(argv) if argv is not None else None)
    if args.check:
        return run_preflight_check()
    if args.verify_startup:
        return run_verify_startup()
    if args.verify_e2e:
        return run_e2e_verify(out_path=args.out)
    return launch_gui(unknown)


if __name__ == "__main__":
    raise SystemExit(main())
