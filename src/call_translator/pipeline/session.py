"""Full-duplex multilingual real-time call translation session orchestrator."""

from __future__ import annotations

import concurrent.futures
import gc
import json
import queue
import threading
import time
import uuid
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..audio.capture import EndpointLoopbackStream, MicCaptureStream
from ..audio.devices import (
    DeviceHotplugWatcher,
    DeviceInventory,
    clear_torch_cache_if_loaded,
    endpoints_conflict,
    enumerate_devices,
    has_gpu_accelerator,
    query_gpu_vram_mib,
    refresh_devices,
)
from ..audio.playback import PlaybackController
from ..audio.vad import TwoStageSileroVAD, gentle_low_rms_gain, is_narrowband_phone_audio
from .smart_segment import (
    has_terminal_punctuation,
    plan_smart_resplit,
    split_overlong_pass1,
    split_source_proportionally,
)
from ..core.compliance import configure_offline_env, install_f5_stubs
from ..core.config import AppConfig, get_user_data_dir
from ..core.model_paths import ALL_MODEL_SPECS, all_required_models_cached, resolve_model_status
from ..core.types import (
    AudioDeviceInfo,
    Direction,
    ModelTier,
    PendingConfirmation,
    PipelineState,
    QualityTier,
    SessionMode,
    SpeechSegment,
    SubtitleRecord,
    TelemetrySnapshot,
    UsageScenario,
    UtteranceEvent,
    make_glossary_direction,
    normalize_usage_scenario,
)
from ..core.vram import GpuVramInfo, probe_gpu_vram
from ..engines.chinese_asr import ChineseASREngine, Qwen3ASREngine, can_use_qwen3_asr
from ..engines.crisp_asr import CrispOmniASREngine, can_use_crisp_asr
from ..engines.f5_onnx_tts import can_use_f5_onnx
from ..engines.mms_onnx_tts import can_use_mms_onnx
from ..engines.multilingual_tts import MultilingualTTSEngine
from ..engines.myanmar_asr_onnx import MyanmarASROnnxEngine, resolve_myanmar_asr_onnx_dir
from ..engines.translator import AsymmetricTranslator, HyMT2Translator, ZhToMyResult, can_use_hy_mt2
from ..engines.tts import MyanmarTTSEngine
from ..languages.base import LanguagePack, ScenarioExecutionPlan
from ..languages.planner import plan_scenario
from ..languages.registry import get_language_pack, get_language_profile, get_rule_pack
from ..text.echo_guard import EchoGuard
from ..text.glossary import GlossaryStore


@dataclass(slots=True)
class PlanModelPreflight:
    """Fast pre-start model availability & graceful-fallback check result."""

    missing_keys: tuple[str, ...] = ()
    missing_names_zh: tuple[str, ...] = ()
    fallback_notices_zh: tuple[str, ...] = ()
    use_my_mms_fallback: bool = False

    @property
    def ok(self) -> bool:
        return len(self.missing_keys) == 0


@dataclass(slots=True)
class _DirATask:
    utterance_id: str
    segment: SpeechSegment
    epoch: int
    vad_ms: float
    created_ts: float


@dataclass(slots=True)
class _DirBTask:
    utterance_id: str
    segment: SpeechSegment
    vad_ms: float
    created_ts: float


@dataclass(slots=True)
class _DirBFlushTask:
    flush_gen: int
    run_seq: int
    created_ts: float


@dataclass(slots=True)
class _DirBRefineTask:
    refine_gen: int
    run_seq: int
    created_ts: float


@dataclass(slots=True)
class _RefineTurn:
    utterance_id: str
    text_a: str
    text_b: str
    pass1_text: str
    src_display: str
    src_lang: str
    tgt_lang: str
    duration_ms: float
    timestamp: float
    created_ts: float
    was_forced_or_carried: bool = False
    degraded_fallback: bool = False
    is_sliding_tail: bool = False
    refine_hops: int = 0
    locked_prev_context: str = ""


def _build_subtitle_record(**kwargs: Any) -> SubtitleRecord:
    """Construct SubtitleRecord passing `insert_after_id` when supported by core.types."""
    if "insert_after_id" in kwargs and "insert_after_id" not in SubtitleRecord.__dataclass_fields__:
        kwargs = {k: v for k, v in kwargs.items() if k != "insert_after_id"}
    return SubtitleRecord(**kwargs)


def _build_utterance_event(**kwargs: Any) -> UtteranceEvent:
    """Construct UtteranceEvent passing `insert_after_id` when supported by core.types."""
    if "insert_after_id" in kwargs and "insert_after_id" not in UtteranceEvent.__dataclass_fields__:
        kwargs = {k: v for k, v in kwargs.items() if k != "insert_after_id"}
    return UtteranceEvent(**kwargs)


@dataclass(slots=True)
class _BackTransTask:
    utterance_id: str
    zh_source: str
    tgt_text: str
    en_pivot: str
    glossary_hits: list[str]
    mt_ms: float
    src_lang: str
    tgt_lang: str
    tts_in: str
    vad_ms: float
    asr_ms: float
    tts_ms: float
    audio_dur_ms: float
    start_ts: float


@dataclass(slots=True)
class _ApprovedSpeakTask:
    pending: PendingConfirmation
    epoch: int


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hrs, rem = divmod(ms_total, 3_600_000)
    mins, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hrs:02d}:{mins:02d}:{secs:02d},{ms:03d}"


class TranslationSession:
    """Thread-safe full-duplex bidirectional call translation orchestrator."""

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        glossary: GlossaryStore | None = None,
        echo_guard: EchoGuard | None = None,
        on_state_change: Callable[[PipelineState, str], None] | None = None,
        on_subtitle: Callable[[SubtitleRecord], None] | None = None,
        on_utterance: Callable[[UtteranceEvent], None] | None = None,
        on_pending_confirmation: Callable[[PendingConfirmation], None] | None = None,
        on_confirmation_resolved: Callable[[str, str], None] | None = None,
        on_telemetry: Callable[[TelemetrySnapshot], None] | None = None,
        on_diagnostic: Callable[[str, str], None] | None = None,
        on_error: Callable[[str, Exception | None], None] | None = None,
        vad_a: TwoStageSileroVAD | None = None,
        vad_b: TwoStageSileroVAD | None = None,
        chinese_asr: Any | None = None,
        myanmar_asr: Any | None = None,
        peer_asr_secondary: Any | None = None,
        translator: Any | None = None,
        tts: Any | None = None,
    ):
        self.config = config or AppConfig()
        self._glossary_explicit = glossary is not None
        self.glossary = glossary if glossary is not None else GlossaryStore.for_pair(self.local_lang, self.remote_lang)
        self.echo_guard = echo_guard or EchoGuard(tail_s=self.config.echo_window_tail_s)

        self.on_state_change = on_state_change
        self.on_subtitle = on_subtitle
        self.on_utterance = on_utterance
        self.on_pending_confirmation = on_pending_confirmation
        self.on_confirmation_resolved = on_confirmation_resolved
        self.on_telemetry = on_telemetry
        self.on_diagnostic = on_diagnostic
        self.on_error = on_error

        self._lock = threading.RLock()
        self._audio_io_lock = threading.RLock()
        self._epoch_lock = threading.Lock()
        self._barge_in_epoch = 0

        self._state = PipelineState.IDLE
        self._state_message = "Idle"
        self._running = False
        self._run_seq = 0
        self._with_audio_io = True
        self._closed = False
        self._session_start_ts = time.time()

        # Engines (optionally injected or lazy-loaded)
        self._vad_a = vad_a
        self._vad_b = vad_b
        self._injected_vad_a = vad_a is not None
        self._injected_vad_b = vad_b is not None
        self._has_injected_engines = any(
            eng is not None for eng in (chinese_asr, myanmar_asr, peer_asr_secondary, translator, tts)
        )
        self._chinese_asr = chinese_asr
        self._myanmar_asr = myanmar_asr
        self._peer_asr_secondary = peer_asr_secondary
        self._translator = translator
        self._tts = tts
        self._loaded_tier: ModelTier | None = None
        self._loaded_mode: SessionMode | None = None
        self._loaded_scenario: UsageScenario | None = None
        self._loaded_quality_tier: str | None = None
        self._loaded_local_lang: str | None = None
        self._loaded_remote_lang: str | None = None
        self._execution_plan: ScenarioExecutionPlan | None = None
        self._dual_asr_executor: concurrent.futures.ThreadPoolExecutor | None = None
        self._last_gpu_info: GpuVramInfo | None = None

        # Audio devices & streams
        self._inventory: DeviceInventory | None = None
        self._mic_device: AudioDeviceInfo | None = None
        self._loopback_device: AudioDeviceInfo | None = None
        self._virtual_cable_device: AudioDeviceInfo | None = None
        self._monitor_device: AudioDeviceInfo | None = None

        self._mic_stream: MicCaptureStream | None = None
        self._loopback_stream: EndpointLoopbackStream | None = None
        self._playback: PlaybackController | None = None
        self._hotplug_watcher: DeviceHotplugWatcher | None = None
        self._recovering = False

        # Queues & worker threads
        self._dir_a_queue: queue.Queue[_DirATask | None] = queue.Queue(maxsize=16)
        self._dir_b_queue: queue.Queue[_DirBTask | _DirBFlushTask | _DirBRefineTask | None] = queue.Queue(maxsize=16)
        self._backtrans_queue: queue.Queue[_BackTransTask | None] = queue.Queue(maxsize=32)
        self._confirm_speak_queue: queue.Queue[_ApprovedSpeakTask | None] = queue.Queue(maxsize=16)
        self._workers: list[threading.Thread] = []
        self._telemetry_stop = threading.Event()
        self._telemetry_thread: threading.Thread | None = None
        self._active_jobs = 0
        self._utterance_seq = 0
        self._idle_cv = threading.Condition(self._lock)

        # Direction B per-language dangling-clause carry-over buffer (zero cross-language bleed)
        self._peer_pending_lock = threading.RLock()
        self._peer_pending_a: str = ""
        self._peer_pending_b: str = ""
        self._peer_pending_ts: float = 0.0
        self._peer_pending_hops: int = 0
        self._peer_pending_lang: str = ""
        self._peer_pending_tgt_lang: str = ""
        self._peer_pending_degraded: bool = False
        self._last_peer_asr_degraded: bool = False
        self._peer_pending_timer: threading.Timer | None = None
        self._peer_pending_gen: int = 0
        self._peer_pending_flush_s: float = 2.5
        self._peer_pending_max_hops: int = 2
        self._peer_pending_max_chars: int = 240

        # Direction B Idle-Queue-Only Pass-2 Commit-and-Tail Refinement buffer (v0.4.7)
        self._refine_lock = threading.RLock()
        self._refine_group: list[_RefineTurn] = []
        self._refine_timer: threading.Timer | None = None
        self._refine_gen: int = 0
        self._refine_pause_s: float = 0.65
        self._refine_max_gap_s: float = 0.45
        self._refine_max_turns: int = 2
        self._refine_max_audio_s: float = 11.0
        self._refine_max_chars: int = 220
        self._refine_max_hops: int = 2

        # Confirmation & subtitle session state (memory-only by default)
        self._pending: dict[str, PendingConfirmation] = {}
        self._subtitles: list[SubtitleRecord] = []
        self._subtitle_log_path: Path | None = None

        # Telemetry metrics
        self._mic_rms = 0.0
        self._loopback_rms = 0.0
        self._dir_a_e2e_ms = 0.0
        self._dir_b_e2e_ms = 0.0
        self._echo_dropped_count = 0
        self._last_vram: tuple[int, int, int] = (-1, -1, -1)
        self._last_vram_ts = 0.0

    # ------------------------------------------------------------------
    # Properties & State
    # ------------------------------------------------------------------

    @property
    def local_lang(self) -> str:
        return str(self.config.local_lang or "zh").strip().lower() or "zh"

    @property
    def remote_lang(self) -> str:
        return str(self.config.remote_lang or "my").strip().lower() or "my"

    @property
    def usage_scenario(self) -> UsageScenario:
        return self.config.effective_scenario

    @property
    def execution_plan(self) -> ScenarioExecutionPlan | None:
        return self._execution_plan

    @property
    def has_loaded_models(self) -> bool:
        return self._loaded_scenario is not None or self._loaded_mode is not None

    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def barge_in_epoch(self) -> int:
        with self._epoch_lock:
            return self._barge_in_epoch

    @property
    def inventory(self) -> DeviceInventory:
        if self._inventory is None:
            self._inventory = enumerate_devices(force_refresh=False)
        return self._inventory

    def _set_state(self, new_state: PipelineState, message: str = "") -> None:
        self._state = new_state
        self._state_message = message
        cb = self.on_state_change
        if cb is not None:
            try:
                cb(new_state, message)
            except Exception:
                pass

    def _emit_diagnostic(self, tag: str, message: str) -> None:
        cb = self.on_diagnostic
        if cb is not None:
            try:
                cb(tag, message)
            except Exception:
                pass

    def _emit_error(self, message: str, exc: Exception | None = None) -> None:
        cb = self.on_error
        if cb is not None:
            try:
                cb(message, exc)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Model Lifecycle, Scenario Planner & VRAM-Safe Tier Switching
    # ------------------------------------------------------------------

    def _get_pack_safe(self, lang_code: str) -> LanguagePack | None:
        try:
            return get_language_pack(lang_code)
        except KeyError:
            return None

    def compute_execution_plan(
        self,
        *,
        lang_code: str | None = None,
        local_lang: str | None = None,
        scenario: UsageScenario | SessionMode | str | None = None,
        available_vram_mib: int | None = None,
        requested_tier: QualityTier | str | None = None,
        budget_already_adjusted: bool = False,
    ) -> ScenarioExecutionPlan:
        """Compute VRAM-safe ScenarioExecutionPlan for the active or requested language & scenario."""
        rem = (lang_code or self.remote_lang).strip().lower() or "my"
        loc = (local_lang or self.local_lang).strip().lower() or "zh"
        scen = normalize_usage_scenario(scenario if scenario is not None else self.usage_scenario)
        req_tier = self.config.quality_tier if requested_tier is None else requested_tier
        req_norm = (
            req_tier.value if isinstance(req_tier, QualityTier) else str(req_tier or "auto").strip().lower()
        )
        if req_norm == "balanced":
            req_tier = "auto"
        return plan_scenario(
            rem,
            scen,
            available_vram_mib=available_vram_mib,
            requested_tier=req_tier,
            local_lang=loc,
            budget_already_adjusted=budget_already_adjusted,
        )

    def _ensure_vads(self) -> None:
        cfg = self.config
        loc_pack = self._get_pack_safe(self.local_lang)
        rem_pack = self._get_pack_safe(self.remote_lang)
        loc_prof = get_language_profile(self.local_lang)
        rem_prof = get_language_profile(self.remote_lang)

        if self._vad_a is None:
            if loc_pack is not None:
                self._vad_a = TwoStageSileroVAD.from_profile(
                    loc_pack.vad_profile,
                    preset=cfg.vad_preset,
                    rms_floor=cfg.vad_rms_floor,
                    preroll_frames=cfg.vad_preroll_frames,
                )
            else:
                hang_a = (
                    cfg.vad_mic_hangover_silence_ms
                    if self.local_lang == "zh"
                    else loc_prof.vad_hangover_silence_ms
                )
                max_a = (
                    cfg.vad_max_utterance_ms
                    if self.local_lang in ("zh", "my")
                    else loc_prof.vad_max_utterance_ms
                )
                self._vad_a = TwoStageSileroVAD(
                    rms_floor=cfg.vad_rms_floor,
                    speech_threshold=cfg.vad_speech_threshold,
                    neg_threshold=cfg.vad_neg_threshold,
                    preroll_frames=cfg.vad_preroll_frames,
                    min_speech_ms=cfg.vad_min_speech_ms,
                    hangover_silence_ms=hang_a,
                    max_utterance_ms=max_a,
                    preset=cfg.vad_preset,
                )
        if self._vad_b is None:
            if rem_pack is not None:
                self._vad_b = TwoStageSileroVAD.from_profile(
                    rem_pack.vad_profile,
                    preset=cfg.vad_preset,
                    rms_floor=cfg.vad_rms_floor,
                    preroll_frames=cfg.vad_preroll_frames,
                )
            else:
                hang_b = (
                    cfg.vad_hangover_silence_ms
                    if self.remote_lang == "my"
                    else rem_prof.vad_hangover_silence_ms
                )
                max_b = (
                    cfg.vad_max_utterance_ms
                    if self.remote_lang in ("zh", "my")
                    else rem_prof.vad_max_utterance_ms
                )
                self._vad_b = TwoStageSileroVAD(
                    rms_floor=cfg.vad_rms_floor,
                    speech_threshold=cfg.vad_speech_threshold,
                    neg_threshold=cfg.vad_neg_threshold,
                    preroll_frames=cfg.vad_preroll_frames,
                    min_speech_ms=cfg.vad_min_speech_ms,
                    hangover_silence_ms=hang_b,
                    max_utterance_ms=max_b,
                    preset=cfg.vad_preset,
                )

    def set_vad_preset(self, preset: str) -> None:
        """Update active VAD pacing preset ('auto_adaptive' | 'fast_video' | 'slow_call')."""
        norm = str(preset or "auto_adaptive").strip().lower()
        if norm not in ("auto_adaptive", "fast_video", "slow_call"):
            norm = "auto_adaptive"
        self.config.vad_preset = norm
        loc_pack = self._get_pack_safe(self.local_lang)
        rem_pack = self._get_pack_safe(self.remote_lang)
        if self._vad_a is not None and not self._injected_vad_a and hasattr(self._vad_a, "apply_vad_profile"):
            self._vad_a.apply_vad_profile(loc_pack.vad_profile if loc_pack else None, preset=norm)
        if self._vad_b is not None and not self._injected_vad_b and hasattr(self._vad_b, "apply_vad_profile"):
            self._vad_b.apply_vad_profile(rem_pack.vad_profile if rem_pack else None, preset=norm)

    def _unload_dir_a_only(self) -> None:
        """Unload Direction A models (local ASR if not shared + remote TTS) to reclaim VRAM."""
        shared_asr = self._chinese_asr is not None and (
            self._chinese_asr is self._myanmar_asr
            or self._chinese_asr is self._peer_asr_secondary
        )
        if self._chinese_asr is not None:
            if not shared_asr:
                try:
                    self._chinese_asr.close()
                except Exception:
                    pass
            self._chinese_asr = None
        if self._tts is not None:
            try:
                self._tts.close()
            except Exception:
                pass
            self._tts = None
        gc.collect()
        clear_torch_cache_if_loaded()

    def _unload_dir_b_only(self) -> None:
        """Unload Direction B models (peer primary ASR if not shared + secondary Dual-ASR) to reclaim VRAM."""
        shared_primary = self._myanmar_asr is not None and self._myanmar_asr is self._chinese_asr
        if self._myanmar_asr is not None:
            if not shared_primary:
                try:
                    self._myanmar_asr.close()
                except Exception:
                    pass
            self._myanmar_asr = None
        shared_secondary = self._peer_asr_secondary is not None and (
            self._peer_asr_secondary is self._chinese_asr
            or self._peer_asr_secondary is self._myanmar_asr
        )
        if self._peer_asr_secondary is not None:
            if not shared_secondary:
                try:
                    self._peer_asr_secondary.close()
                except Exception:
                    pass
            self._peer_asr_secondary = None
        gc.collect()
        clear_torch_cache_if_loaded()

    def _unload_secondary_peer_asr(self) -> None:
        if self._peer_asr_secondary is not None:
            shared_secondary = (
                self._peer_asr_secondary is self._chinese_asr
                or self._peer_asr_secondary is self._myanmar_asr
            )
            if not shared_secondary:
                try:
                    self._peer_asr_secondary.close()
                except Exception:
                    pass
            self._peer_asr_secondary = None
            gc.collect()
            clear_torch_cache_if_loaded()

    def _all_required_cached(self, tier: ModelTier, listen_only: bool, plan: ScenarioExecutionPlan | None = None) -> bool:
        if plan is not None and plan.required_model_keys:
            try:
                return all(resolve_model_status(k).is_ready for k in plan.required_model_keys)
            except Exception:
                pass
        try:
            return bool(
                all_required_models_cached(
                    tier,
                    local_lang=self.local_lang,
                    remote_lang=self.remote_lang,
                    listen_only=listen_only,
                )
            )
        except TypeError:
            return bool(all_required_models_cached(tier))

    def check_plan_models_ready(
        self,
        plan: ScenarioExecutionPlan | None = None,
        *,
        force_cpu: bool = False,
    ) -> PlanModelPreflight:
        """Fast pre-start availability check for the active ScenarioExecutionPlan.

        Runs BEFORE loading any heavy GPU models so missing artifacts fail fast
        with zero VRAM allocated, and detects safe cached fallbacks (such as
        falling back from missing F5-Myanmar ONNX to cached MMS-Myanmar ONNX).
        """
        active_plan = plan or self.compute_execution_plan()
        recipe = active_plan.selected_recipe
        loc_lang = self.local_lang
        rem_lang = self.remote_lang
        loc_prof = get_language_profile(loc_lang)
        rem_prof = get_language_profile(rem_lang)
        has_gpu = (not force_cpu) and has_gpu_accelerator()

        missing_keys: list[str] = []
        missing_names: list[str] = []
        fallback_notices: list[str] = []
        use_my_mms_fallback = False

        def _add_missing(key: str) -> None:
            k = (key or "").strip()
            if not k or k in missing_keys:
                return
            missing_keys.append(k)
            spec = ALL_MODEL_SPECS.get(k)
            zh_name = (spec.zh_name if spec and spec.zh_name else (spec.description if spec else k)) or k
            missing_names.append(zh_name)

        def _myanmar_asr_ready() -> bool:
            if resolve_model_status("myanmar_asr_onnx").is_ready:
                return True
            try:
                resolve_myanmar_asr_onnx_dir(None)
                return True
            except Exception:
                return False

        # 1. Peer ASR primary (secondary Dual-ASR is optional/degradable at runtime)
        if active_plan.load_peer_asr and self._myanmar_asr is None:
            p_spec = recipe.peer_asr_primary
            p_backend = p_spec.backend if p_spec is not None else rem_prof.asr_backend
            if p_backend in ("myanmar_asr_onnx", "myanmar_conformer_ctc"):
                if not _myanmar_asr_ready():
                    _add_missing("myanmar_asr_onnx")
            elif p_backend == "crisp_omniasr" and p_spec is not None:
                shares_loaded_user_omni = (
                    self._chinese_asr is not None
                    and isinstance(self._chinese_asr, CrispOmniASREngine)
                    and getattr(self._chinese_asr, "model_key", "") == p_spec.model_key
                )
                if not shares_loaded_user_omni and not can_use_crisp_asr(model_key=p_spec.model_key):
                    if not resolve_model_status("crispasr_runtime").is_ready:
                        _add_missing("crispasr_runtime")
                    if p_spec.model_key and not resolve_model_status(p_spec.model_key).is_ready:
                        _add_missing(p_spec.model_key)
            elif p_backend == "qwen3_asr" or (p_spec is not None and p_spec.model_key == "qwen3_asr_0_6b_gguf"):
                if not (self._chinese_asr is not None and isinstance(self._chinese_asr, Qwen3ASREngine)):
                    if not can_use_qwen3_asr() and not resolve_model_status("qwen3_asr_0_6b_gguf").is_ready:
                        _add_missing("qwen3_asr_0_6b_gguf")
            elif p_spec is not None and p_spec.model_key:
                if not resolve_model_status(p_spec.model_key).is_ready:
                    _add_missing(p_spec.model_key)

        # 2. User ASR
        if active_plan.load_user_asr and self._chinese_asr is None:
            u_spec = recipe.user_asr
            if loc_prof.asr_backend == "myanmar_conformer_ctc":
                if not _myanmar_asr_ready():
                    _add_missing("myanmar_asr_onnx")
            elif loc_prof.asr_backend == "crisp_omniasr":
                u_omni_key = (
                    u_spec.model_key
                    if (u_spec is not None and u_spec.backend == "crisp_omniasr" and u_spec.model_key)
                    else "omniasr_ctc_1b_v2_gguf"
                )
                shares_loaded_peer_omni = (
                    (
                        self._myanmar_asr is not None
                        and isinstance(self._myanmar_asr, CrispOmniASREngine)
                        and getattr(self._myanmar_asr, "model_key", "") == u_omni_key
                    )
                    or (
                        self._peer_asr_secondary is not None
                        and isinstance(self._peer_asr_secondary, CrispOmniASREngine)
                        and getattr(self._peer_asr_secondary, "model_key", "") == u_omni_key
                    )
                )
                if not shares_loaded_peer_omni and not can_use_crisp_asr(model_key=u_omni_key):
                    if not resolve_model_status("crispasr_runtime").is_ready:
                        _add_missing("crispasr_runtime")
                    if not resolve_model_status(u_omni_key).is_ready:
                        _add_missing(u_omni_key)
            elif u_spec is not None and u_spec.model_key == "qwen3_asr_0_6b_gguf":
                if not can_use_qwen3_asr() and not resolve_model_status("qwen3_asr_0_6b_gguf").is_ready:
                    _add_missing("qwen3_asr_0_6b_gguf")
            elif u_spec is not None and u_spec.model_key:
                if not resolve_model_status(u_spec.model_key).is_ready:
                    _add_missing(u_spec.model_key)

        # 3. Translator
        if self._translator is None:
            desired_mt_key = recipe.mt.model_key
            if can_use_hy_mt2(model_key=desired_mt_key):
                pass
            elif desired_mt_key != "hy_mt3_1_8b_gguf" and can_use_hy_mt2(model_key="hy_mt3_1_8b_gguf"):
                fallback_notices.append("未下载旗舰翻译模型，已自动使用已缓存的 Hy-MT3 1.8B 翻译模型")
            else:
                _add_missing(desired_mt_key)

        # 4. Target TTS
        if active_plan.load_tts and self._tts is None:
            tts_spec = recipe.tts
            if rem_lang == "my":
                wants_mms = (
                    force_cpu
                    or not has_gpu
                    or (tts_spec is not None and tts_spec.backend in ("mms_onnx", "mms", "mms_tts"))
                )
                mms_ready = can_use_mms_onnx("my")
                if wants_mms:
                    if not mms_ready:
                        _add_missing("mms_tts_mya_onnx")
                else:
                    f5_ready = can_use_f5_onnx()
                    if f5_ready:
                        pass
                    elif mms_ready:
                        use_my_mms_fallback = True
                        fallback_notices.append("未下载 F5 拟真音色，已自动使用已缓存的 MMS 语音合成")
                    else:
                        _add_missing((tts_spec.model_key if tts_spec and tts_spec.model_key else "") or "f5_myanmar_onnx")
            elif tts_spec is not None and tts_spec.model_key:
                tts_ready = resolve_model_status(tts_spec.model_key).is_ready
                if not tts_ready and tts_spec.backend in ("mms", "mms_onnx", "mms_tts"):
                    tts_ready = can_use_mms_onnx(rem_lang)
                if not tts_ready:
                    _add_missing(tts_spec.model_key)

        return PlanModelPreflight(
            missing_keys=tuple(missing_keys),
            missing_names_zh=tuple(missing_names),
            fallback_notices_zh=tuple(fallback_notices),
            use_my_mms_fallback=use_my_mms_fallback,
        )

    def load_models(
        self,
        tier: ModelTier | None = None,
        mode: SessionMode | UsageScenario | str | None = None,
        *,
        scenario: UsageScenario | SessionMode | str | None = None,
        quality_tier: QualityTier | str | None = None,
        available_vram_mib: int | None = None,
    ) -> ScenarioExecutionPlan:
        """Load ML inference engines on demand strictly matching the VRAM-safe ScenarioExecutionPlan."""
        target_tier = tier or self.config.model_tier
        target_scenario = normalize_usage_scenario(
            scenario if scenario is not None else (mode if mode is not None else self.usage_scenario)
        )
        target_mode = SessionMode(target_scenario.value)
        self.config.model_tier = target_tier
        self.config.set_scenario(target_scenario)
        listen_only = target_scenario == UsageScenario.LISTEN_ONLY
        loc_lang = self.local_lang
        rem_lang = self.remote_lang
        loc_prof = get_language_profile(loc_lang)
        rem_prof = get_language_profile(rem_lang)
        loc_pack = self._get_pack_safe(loc_lang)
        rem_pack = self._get_pack_safe(rem_lang)

        force_cpu = target_tier == ModelTier.CPU_FALLBACK
        if quality_tier is not None:
            req_qt: QualityTier | str | None = quality_tier
        elif force_cpu:
            req_qt = QualityTier.LITE.value
        elif tier == ModelTier.LOW_VRAM and self.config.quality_tier == "auto":
            req_qt = QualityTier.LITE.value
        else:
            req_qt = self.config.quality_tier
        req_qt_norm = (
            req_qt.value if isinstance(req_qt, QualityTier) else str(req_qt or "auto").strip().lower()
        )
        if req_qt_norm == "balanced":
            req_qt = "auto"

        plan_avail_vram = 0 if force_cpu else available_vram_mib
        plan = plan_scenario(
            rem_lang,
            target_scenario,
            available_vram_mib=plan_avail_vram,
            requested_tier=req_qt,
            local_lang=loc_lang,
        )
        self._execution_plan = plan
        recipe = plan.selected_recipe

        install_f5_stubs()
        if self.config.offline_only and self._all_required_cached(target_tier, listen_only, plan=plan):
            configure_offline_env(True)

        self._ensure_vads()

        if (
            (self._loaded_local_lang is not None and self._loaded_local_lang != loc_lang)
            or (self._loaded_remote_lang is not None and self._loaded_remote_lang != rem_lang)
            or (
                self._loaded_quality_tier is not None
                and self._loaded_quality_tier != plan.selected_tier
            )
        ):
            self.unload_models()
            self._execution_plan = plan

        # Unload engines excluded by the active scenario so VRAM is never wasted
        if not plan.load_user_asr and not plan.load_tts:
            if self._chinese_asr is not None or self._tts is not None:
                self._unload_dir_a_only()
        if not plan.load_peer_asr:
            if self._myanmar_asr is not None or self._peer_asr_secondary is not None:
                self._unload_dir_b_only()
        elif not plan.uses_dual_asr and self._peer_asr_secondary is not None:
            self._unload_secondary_peer_asr()

        scenario_matches = (
            self._loaded_scenario == target_scenario
            or (self._loaded_scenario is None and self._loaded_mode == target_mode)
        )
        tier_matches = (
            self._loaded_quality_tier == plan.selected_tier
            or (self._loaded_quality_tier is None and self._loaded_tier == target_tier)
        )
        langs_match = (
            self._loaded_local_lang == loc_lang
            and self._loaded_remote_lang == rem_lang
        )
        peer_ready = (not plan.load_peer_asr) or (self._myanmar_asr is not None)
        user_ready = (not plan.load_user_asr) or (self._chinese_asr is not None)
        tts_ready = (not plan.load_tts) or (self._tts is not None)
        if scenario_matches and tier_matches and langs_match and peer_ready and user_ready and tts_ready and self._translator is not None:
            self._loaded_scenario = target_scenario
            self._loaded_mode = target_mode
            self._loaded_quality_tier = plan.selected_tier
            return plan

        has_gpu = (not force_cpu) and has_gpu_accelerator()
        default_device = "cuda" if has_gpu else "cpu"
        whisper_key = "turbo" if target_tier == ModelTier.FLAGSHIP else "small"
        tts_steps = self.config.effective_tts_steps()

        # Fail fast BEFORE loading any heavy GPU models if required artifacts are missing
        preflight = self.check_plan_models_ready(plan, force_cpu=force_cpu)
        if not preflight.ok:
            missing_desc = "、".join(preflight.missing_names_zh)
            raise FileNotFoundError(
                f"缺少启动必需模型：{missing_desc}。请先在「模型中心」下载后再启动（未加载任何 GPU 模型）。"
            )

        self._emit_diagnostic(
            "models",
            f"Loading [{target_scenario.value} / {plan.selected_tier}] "
            f"({loc_lang}<->{rem_lang}): {plan.recipe_display_zh}",
        )
        if plan.was_downgraded and plan.downgrade_reason:
            self._emit_diagnostic("vram_guard", plan.downgrade_reason)

        engine_attrs = ("_chinese_asr", "_myanmar_asr", "_peer_asr_secondary", "_translator", "_tts")
        pre_existing_attrs = {attr for attr in engine_attrs if getattr(self, attr, None) is not None}

        try:
            # 1. Peer ASR Primary (Direction B: ONLY in bidirectional / listen_only)
            if plan.load_peer_asr and self._myanmar_asr is None:
                p_spec = recipe.peer_asr_primary
                p_backend = p_spec.backend if p_spec is not None else rem_prof.asr_backend
                if p_spec is not None:
                    p_dev = "cpu" if (not has_gpu or str(p_spec.device).lower() == "cpu") else "cuda"
                else:
                    p_dev = "cpu" if (not has_gpu or p_backend == "qwen3_asr") else "cuda"
                if p_backend in ("myanmar_asr_onnx", "myanmar_conformer_ctc"):
                    try:
                        onnx_dir = resolve_myanmar_asr_onnx_dir(None)
                        self._myanmar_asr = MyanmarASROnnxEngine(model_dir=onnx_dir, device=p_dev)
                    except FileNotFoundError:
                        from ..engines.myanmar_asr import MyanmarASREngine

                        self._myanmar_asr = MyanmarASREngine(device=p_dev)
                elif (
                    p_backend == "crisp_omniasr"
                    and p_spec is not None
                    and self._chinese_asr is not None
                    and isinstance(self._chinese_asr, CrispOmniASREngine)
                    and getattr(self._chinese_asr, "model_key", "") == p_spec.model_key
                ):
                    self._emit_diagnostic(
                        "models",
                        f"Reusing existing CrispOmniASR ({p_spec.model_key}) instance for Peer ASR ({rem_lang}).",
                    )
                    self._myanmar_asr = self._chinese_asr
                elif p_backend == "crisp_omniasr" and p_spec is not None and can_use_crisp_asr(model_key=p_spec.model_key):
                    self._myanmar_asr = CrispOmniASREngine(
                        model_key=p_spec.model_key,
                        device=p_dev,
                        default_lang=rem_lang,
                        crisp_lang_arg=p_spec.crisp_lang_arg,
                    )
                elif self._chinese_asr is not None and isinstance(self._chinese_asr, Qwen3ASREngine):
                    self._myanmar_asr = self._chinese_asr
                elif can_use_qwen3_asr():
                    self._myanmar_asr = Qwen3ASREngine(device=p_dev)
                elif rem_lang == "zh":
                    self._myanmar_asr = ChineseASREngine(
                        tier_or_model=whisper_key,
                        device=p_dev,
                        initial_prompt=self.config.chinese_asr_initial_prompt,
                        hotwords=self.config.chinese_asr_hotwords,
                    )
                else:
                    self._myanmar_asr = Qwen3ASREngine(device=p_dev)

            # 1b. Peer ASR Secondary for Dual-ASR Parallel Execution (e.g. CrispOmniASREngine on GPU)
            if plan.load_peer_asr and plan.uses_dual_asr and self._peer_asr_secondary is None:
                sec_spec = recipe.peer_asr_secondary
                if sec_spec is not None and sec_spec.backend == "crisp_omniasr":
                    if (
                        self._chinese_asr is not None
                        and isinstance(self._chinese_asr, CrispOmniASREngine)
                        and getattr(self._chinese_asr, "model_key", "") == sec_spec.model_key
                    ):
                        self._peer_asr_secondary = self._chinese_asr
                        self._emit_diagnostic(
                            "models",
                            f"Dual-ASR ready: reusing existing CrispOmniASR ({sec_spec.model_key}) across both directions.",
                        )
                    else:
                        sec_dev = "cpu" if (not has_gpu or sec_spec.device == "cpu") else "cuda"
                        if can_use_crisp_asr(model_key=sec_spec.model_key):
                            try:
                                self._peer_asr_secondary = CrispOmniASREngine(
                                    model_key=sec_spec.model_key,
                                    device=sec_dev,
                                    default_lang=rem_lang,
                                    crisp_lang_arg=sec_spec.crisp_lang_arg,
                                )
                                self._emit_diagnostic(
                                    "models",
                                    f"Dual-ASR ready: secondary CrispOmniASR ({sec_spec.model_key}, {sec_spec.crisp_lang_arg})",
                                )
                            except Exception as sec_exc:
                                self._emit_diagnostic(
                                    "warning",
                                    f"Dual-ASR secondary CrispOmniASR unavailable ({sec_exc}); continuing with primary ASR.",
                                )
                        else:
                            self._emit_diagnostic(
                                "warning",
                                f"Dual-ASR secondary artifact ({sec_spec.model_key}) not downloaded yet; using primary ASR only.",
                            )

            # 2. User ASR (Direction A: ONLY in bidirectional / speak_only; shares Qwen3 when both sides use it)
            if plan.load_user_asr and self._chinese_asr is None:
                u_spec = recipe.user_asr
                if u_spec is not None:
                    u_dev = "cpu" if (not has_gpu or str(u_spec.device).lower() == "cpu") else "cuda"
                else:
                    u_dev = "cpu" if (not has_gpu or loc_prof.asr_backend == "qwen3_asr") else "cuda"
                if loc_prof.asr_backend == "myanmar_conformer_ctc":
                    try:
                        onnx_dir = resolve_myanmar_asr_onnx_dir(None)
                        self._chinese_asr = MyanmarASROnnxEngine(model_dir=onnx_dir, device=u_dev)
                    except FileNotFoundError:
                        from ..engines.myanmar_asr import MyanmarASREngine

                        self._chinese_asr = MyanmarASREngine(device=u_dev)
                elif loc_prof.asr_backend == "crisp_omniasr":
                    u_omni_key = (
                        u_spec.model_key
                        if (u_spec is not None and u_spec.backend == "crisp_omniasr" and u_spec.model_key)
                        else "omniasr_ctc_1b_v2_gguf"
                    )
                    u_lang_arg = (
                        (u_spec.crisp_lang_arg if (u_spec is not None and u_spec.backend == "crisp_omniasr") else None)
                        or (loc_pack.crisp_lang_arg if loc_pack is not None else None)
                    )
                    if (
                        plan.load_peer_asr
                        and isinstance(self._myanmar_asr, CrispOmniASREngine)
                        and getattr(self._myanmar_asr, "model_key", "") == u_omni_key
                    ):
                        self._emit_diagnostic(
                            "models",
                            f"Sharing single CrispOmniASR ({u_omni_key}) instance across both directions ({loc_lang} <-> {rem_lang}).",
                        )
                        self._chinese_asr = self._myanmar_asr
                    elif (
                        plan.load_peer_asr
                        and isinstance(self._peer_asr_secondary, CrispOmniASREngine)
                        and getattr(self._peer_asr_secondary, "model_key", "") == u_omni_key
                    ):
                        self._emit_diagnostic(
                            "models",
                            f"Sharing single CrispOmniASR ({u_omni_key}) secondary instance across both directions ({loc_lang} <-> {rem_lang}).",
                        )
                        self._chinese_asr = self._peer_asr_secondary
                    elif can_use_crisp_asr(model_key=u_omni_key):
                        u_crisp_dev = (
                            u_dev
                            if (u_spec is not None and u_spec.backend == "crisp_omniasr")
                            else ("cuda" if (has_gpu and not force_cpu) else "cpu")
                        )
                        self._emit_diagnostic(
                            "models",
                            f"Using CrispOmniASR ({u_omni_key}, device={u_crisp_dev}) for User ASR ({loc_lang}).",
                        )
                        self._chinese_asr = CrispOmniASREngine(
                            model_key=u_omni_key,
                            device=u_crisp_dev,
                            default_lang=loc_lang,
                            crisp_lang_arg=u_lang_arg,
                        )
                    elif can_use_qwen3_asr():
                        self._emit_diagnostic(
                            "warning",
                            f"CrispOmniASR not cached for User ASR ({loc_lang}); falling back to Qwen3-ASR.",
                        )
                        self._chinese_asr = Qwen3ASREngine(
                            device=u_dev,
                            initial_prompt=self.config.chinese_asr_initial_prompt,
                            hotwords=self.config.chinese_asr_hotwords,
                        )
                    else:
                        self._chinese_asr = ChineseASREngine(
                            tier_or_model=whisper_key,
                            device=u_dev,
                            initial_prompt=self.config.chinese_asr_initial_prompt,
                            hotwords=self.config.chinese_asr_hotwords,
                        )
                elif (
                    plan.load_peer_asr
                    and isinstance(self._myanmar_asr, Qwen3ASREngine)
                    and loc_prof.asr_backend == "qwen3_asr"
                ):
                    self._emit_diagnostic("models", "Sharing single Qwen3-ASR-0.6B-Q8_0 instance across both directions.")
                    self._chinese_asr = self._myanmar_asr
                elif can_use_qwen3_asr():
                    self._emit_diagnostic("models", f"Using Qwen3-ASR-0.6B-Q8_0 GGUF (device={u_dev}) for User ASR ({loc_lang}).")
                    self._chinese_asr = Qwen3ASREngine(
                        device=u_dev,
                        initial_prompt=self.config.chinese_asr_initial_prompt,
                        hotwords=self.config.chinese_asr_hotwords,
                    )
                else:
                    self._chinese_asr = ChineseASREngine(
                        tier_or_model=whisper_key,
                        device=u_dev,
                        initial_prompt=self.config.chinese_asr_initial_prompt,
                        hotwords=self.config.chinese_asr_hotwords,
                    )

            # 3. Translator (Hy-MT3-7B-IQ3 or Hy-MT3-1.8B with exact planner -ngl & KV Q8_0)
            if self._translator is None:
                mt_spec = recipe.mt
                desired_mt_key = mt_spec.model_key
                chosen_mt_key: str | None = None
                if can_use_hy_mt2(model_key=desired_mt_key):
                    chosen_mt_key = desired_mt_key
                elif desired_mt_key != "hy_mt3_1_8b_gguf" and can_use_hy_mt2(model_key="hy_mt3_1_8b_gguf"):
                    chosen_mt_key = "hy_mt3_1_8b_gguf"
                    self._emit_diagnostic(
                        "warning",
                        f"Planned MT '{desired_mt_key}' not cached yet; falling back to 'hy_mt3_1_8b_gguf'.",
                    )

                if chosen_mt_key is not None:
                    mt_ngl = 0 if (not has_gpu or mt_spec.n_gpu_layers == 0) else mt_spec.n_gpu_layers
                    mt_dev = "cpu" if mt_ngl == 0 else "cuda"
                    self._emit_diagnostic(
                        "models",
                        f"Using {chosen_mt_key} (ngl={mt_ngl}, kv={mt_spec.kv_cache_type}) for {loc_lang}<->{rem_lang} MT.",
                    )
                    self._translator = HyMT2Translator(
                        device=mt_dev,
                        model_key=chosen_mt_key,
                        n_gpu_layers=mt_ngl,
                        ctx_size=mt_spec.ctx_size,
                        kv_cache_type=mt_spec.kv_cache_type,
                    )
                else:
                    self._translator = AsymmetricTranslator(device=default_device)

            # 4. Target TTS (Direction A output: ONLY in bidirectional / speak_only)
            if plan.load_tts and self._tts is None:
                tts_spec = recipe.tts
                tts_prep = rem_pack.prepare_for_tts if rem_pack is not None else get_rule_pack(rem_lang).prepare_for_tts
                if rem_lang == "my":
                    use_mms = (
                        force_cpu
                        or not has_gpu
                        or (tts_spec is not None and tts_spec.backend in ("mms_onnx", "mms", "mms_tts"))
                        or preflight.use_my_mms_fallback
                    )
                    if preflight.use_my_mms_fallback:
                        self._emit_diagnostic(
                            "tts_fallback",
                            "未下载 F5 拟真音色，已自动使用已缓存的 MMS 语音合成",
                        )
                    tts_backend = "mms" if use_mms else "f5"
                    tts_dev = "cpu" if use_mms else "cuda"
                    try:
                        self._tts = MyanmarTTSEngine(
                            backend=tts_backend,
                            device=tts_dev,
                            steps=tts_steps,
                            cfg_strength=self.config.tts_cfg_strength,
                            speed=self.config.tts_speed,
                        )
                    except FileNotFoundError:
                        if tts_backend == "f5" and can_use_mms_onnx("my"):
                            self._emit_diagnostic(
                                "tts_fallback",
                                "未下载 F5 拟真音色，已自动使用已缓存的 MMS 语音合成",
                            )
                            tts_backend = "mms"
                            self._tts = MyanmarTTSEngine(
                                backend="mms",
                                device="cpu",
                                steps=tts_steps,
                                cfg_strength=self.config.tts_cfg_strength,
                                speed=self.config.tts_speed,
                            )
                        else:
                            raise
                    if tts_backend == "f5":
                        try:
                            self._tts.synthesize("ပါ", steps=4)
                        except Exception:
                            pass
                else:
                    tts_dev = "cpu" if (not has_gpu or (tts_spec is not None and tts_spec.device == "cpu")) else "cuda"
                    self._tts = MultilingualTTSEngine(
                        lang_code=rem_lang,
                        tier=target_tier,
                        device=tts_dev,
                        steps=tts_steps,
                        cfg_strength=self.config.tts_cfg_strength,
                        speed=self.config.tts_speed,
                        tts_spec=tts_spec,
                        text_preprocessor=tts_prep,
                    )
        except Exception:
            # Atomic rollback: NEVER leave partially loaded llama-server / crispasr engines leaked in VRAM
            if not self._has_injected_engines:
                self.unload_models()
            else:
                closed_ids: set[int] = set()
                for attr in engine_attrs:
                    if attr in pre_existing_attrs:
                        continue
                    eng = getattr(self, attr, None)
                    if eng is not None:
                        if id(eng) not in closed_ids:
                            closed_ids.add(id(eng))
                            try:
                                eng.close()
                            except Exception:
                                pass
                        setattr(self, attr, None)
                gc.collect()
                clear_torch_cache_if_loaded()
            raise

        self._loaded_tier = target_tier
        self._loaded_mode = target_mode
        self._loaded_scenario = target_scenario
        self._loaded_quality_tier = plan.selected_tier
        self._loaded_local_lang = loc_lang
        self._loaded_remote_lang = rem_lang
        return plan

    def unload_models(self) -> None:
        """Release all GPU/CPU inference engines and reclaim CUDA memory."""
        closed_ids: set[int] = set()
        for attr in ("_chinese_asr", "_myanmar_asr", "_peer_asr_secondary", "_translator", "_tts"):
            eng = getattr(self, attr, None)
            if eng is not None:
                if id(eng) not in closed_ids:
                    closed_ids.add(id(eng))
                    try:
                        eng.close()
                    except Exception:
                        pass
                setattr(self, attr, None)
        self._loaded_tier = None
        self._loaded_mode = None
        self._loaded_scenario = None
        self._loaded_quality_tier = None
        self._loaded_local_lang = None
        self._loaded_remote_lang = None
        self._execution_plan = None
        gc.collect()
        clear_torch_cache_if_loaded()

    def switch_languages(self, local_lang: str, remote_lang: str) -> None:
        """Dynamically switch active (local_lang, remote_lang) pair, VADs, pair glossary, and engines."""
        loc = get_language_profile(local_lang).code
        rem = get_language_profile(remote_lang).code
        with self._lock:
            if (
                loc == self.local_lang
                and rem == self.remote_lang
                and self._loaded_local_lang in (None, loc)
                and self._loaded_remote_lang in (None, rem)
            ):
                return
            was_running = self._running
            was_audio_io = self._with_audio_io
            had_models = self._loaded_mode is not None or self._loaded_scenario is not None

        if was_running:
            self.stop()

        self._clear_peer_pending()
        self._clear_refine_group()
        self.config.local_lang = loc
        self.config.remote_lang = rem
        if not self._injected_vad_a:
            self._vad_a = None
        if not self._injected_vad_b:
            self._vad_b = None
        if not self._glossary_explicit:
            self.glossary = GlossaryStore.for_pair(loc, rem)

        if not had_models and not was_running:
            self._set_state(PipelineState.IDLE, f"Languages set to {loc} <-> {rem}")
            return

        self._set_state(PipelineState.LOADING, f"Switching languages to {loc} <-> {rem}...")
        try:
            self.unload_models()
            self.load_models(self.config.model_tier, scenario=self.usage_scenario)
            if was_running:
                self.start(with_audio_io=was_audio_io)
            else:
                self._set_state(PipelineState.IDLE, f"Languages switched to {loc} <-> {rem}")
        except Exception as exc:
            self._set_state(PipelineState.ERROR, f"Language switch failed: {exc}")
            self._emit_error(f"Language switch failed: {exc}", exc)
            raise

    def switch_scenario(self, new_scenario: UsageScenario | SessionMode | str) -> None:
        """Switch between BIDIRECTIONAL, LISTEN_ONLY, and SPEAK_ONLY, unloading/loading engines on demand."""
        target_scen = normalize_usage_scenario(new_scenario)
        target_mode = SessionMode(target_scen.value)
        with self._lock:
            if target_scen == self.usage_scenario and (self._loaded_scenario in (None, target_scen)) and (
                self._loaded_mode in (None, target_mode)
            ):
                return
            was_running = self._running
            was_audio_io = self._with_audio_io
            had_models = self._loaded_mode is not None or self._loaded_scenario is not None

        if was_running:
            self.stop()

        self._clear_peer_pending()
        self._clear_refine_group()
        self.config.set_scenario(target_scen)
        if not had_models and not was_running:
            self._set_state(PipelineState.IDLE, f"Scenario set to {target_scen.value}")
            return

        self._set_state(PipelineState.LOADING, f"Switching scenario to {target_scen.value}...")
        try:
            if target_scen == UsageScenario.LISTEN_ONLY:
                self._unload_dir_a_only()
            elif target_scen == UsageScenario.SPEAK_ONLY:
                self._unload_dir_b_only()
            self.load_models(self.config.model_tier, scenario=target_scen)
            if was_running:
                self.start(with_audio_io=was_audio_io)
            else:
                self._set_state(PipelineState.IDLE, f"Scenario switched to {target_scen.value}")
        except Exception as exc:
            self._set_state(PipelineState.ERROR, f"Scenario switch failed: {exc}")
            self._emit_error(f"Scenario switch failed: {exc}", exc)
            raise

    def switch_mode(self, new_mode: SessionMode | UsageScenario | str) -> None:
        """Backward-compatible alias for switch_scenario()."""
        self.switch_scenario(new_mode)

    def switch_quality_tier(self, new_quality_tier: QualityTier | str) -> ScenarioExecutionPlan:
        """Safely switch VRAM-aware quality tier ('auto' | 'ultra' | 'lite') without OOM."""
        norm = new_quality_tier.value if isinstance(new_quality_tier, QualityTier) else str(new_quality_tier or "auto").strip().lower()
        if norm not in ("auto", QualityTier.ULTRA.value, QualityTier.LITE.value):
            norm = "auto"

        plan = self.compute_execution_plan(requested_tier=norm)
        self.config.quality_tier = norm
        if plan.selected_tier == QualityTier.ULTRA.value:
            self.config.model_tier = ModelTier.FLAGSHIP
        elif plan.selected_tier == QualityTier.LITE.value and plan.estimated_vram_mib == 0:
            self.config.model_tier = ModelTier.CPU_FALLBACK
        else:
            self.config.model_tier = ModelTier.LOW_VRAM

        with self._lock:
            had_models = self._loaded_mode is not None or self._loaded_scenario is not None
            already_same = (
                had_models
                and self._loaded_quality_tier == plan.selected_tier
                and self._loaded_scenario == self.usage_scenario
            )
            was_running = self._running
            was_audio_io = self._with_audio_io

        if already_same or (not had_models and not was_running):
            self._execution_plan = plan
            return plan

        if was_running:
            self.stop()

        self._set_state(PipelineState.LOADING, f"Switching quality tier to {plan.selected_tier}...")
        try:
            self.unload_models()
            plan = self.load_models(self.config.model_tier, scenario=self.usage_scenario, quality_tier=norm)
        except Exception as exc:
            self._set_state(PipelineState.ERROR, f"Tier switch failed: {exc}")
            self._emit_error(f"Tier switch to {norm} failed: {exc}", exc)
            raise

        if was_running:
            self.start(with_audio_io=was_audio_io)
        else:
            self._set_state(PipelineState.IDLE, f"Ready ({plan.selected_tier})")
        return plan

    def switch_tier(self, new_tier: ModelTier) -> None:
        """Safely switch legacy ModelTier without transient 2x VRAM spikes."""
        if not isinstance(new_tier, ModelTier):
            new_tier = ModelTier(str(new_tier))
        qt_map = {
            ModelTier.FLAGSHIP: QualityTier.ULTRA.value,
            ModelTier.LOW_VRAM: QualityTier.LITE.value,
            ModelTier.CPU_FALLBACK: QualityTier.LITE.value,
        }
        self.config.quality_tier = qt_map.get(new_tier, "auto")
        with self._lock:
            scen = self.usage_scenario
            if scen == UsageScenario.LISTEN_ONLY:
                models_ready = self._myanmar_asr is not None and self._translator is not None
            elif scen == UsageScenario.SPEAK_ONLY:
                models_ready = self._chinese_asr is not None and self._translator is not None and self._tts is not None
            else:
                models_ready = (
                    self._chinese_asr is not None
                    and self._myanmar_asr is not None
                    and self._translator is not None
                    and self._tts is not None
                )
            if new_tier == self._loaded_tier and self._loaded_scenario == scen and models_ready:
                self.config.model_tier = new_tier
                return
            was_running = self._running
            was_audio_io = self._with_audio_io

        if was_running:
            self.stop()

        self._set_state(PipelineState.LOADING, f"Switching tier to {new_tier.value}...")
        try:
            self.unload_models()
            self.config.model_tier = new_tier
            self.load_models(new_tier, scenario=self.usage_scenario)
        except Exception as exc:
            self._set_state(PipelineState.ERROR, f"Tier switch failed: {exc}")
            self._emit_error(f"Tier switch to {new_tier.value} failed: {exc}", exc)
            raise

        if was_running:
            self.start(with_audio_io=was_audio_io)
        else:
            self._set_state(PipelineState.IDLE, f"Ready ({new_tier.value})")

    # ------------------------------------------------------------------
    # Device Binding & Audio I/O Lifecycle
    # ------------------------------------------------------------------

    def refresh_audio_devices(self) -> DeviceInventory:
        """Refresh device list (invalidating PortAudio cache when streams are stopped)."""
        can_reinit = not self._running
        inv = refresh_devices() if can_reinit else enumerate_devices(force_refresh=False)
        self._inventory = inv
        self._bind_devices_from_inventory(inv)
        return inv

    def _bind_devices_from_inventory(self, inv: DeviceInventory) -> None:
        cfg = self.config
        rec = inv.recommended_defaults()

        mic = inv.find_input(cfg.mic_device_name) if cfg.mic_device_name else rec["mic"]
        loopback = inv.find_loopback(cfg.loopback_device_name) if cfg.loopback_device_name else rec["loopback"]
        vc = inv.find_output(cfg.virtual_cable_name, prefer_virtual_cable=True) if cfg.virtual_cable_name else rec["virtual_cable"]
        if vc is None:
            vc = inv.find_output("", prefer_virtual_cable=True)
        mon = inv.find_output(cfg.monitor_device_name, prefer_physical=True) if cfg.monitor_device_name else rec["monitor"]

        self._mic_device = mic
        self._loopback_device = loopback
        self._virtual_cable_device = vc
        self._monitor_device = mon

        if mic is not None and not cfg.mic_device_name:
            cfg.mic_device_name = mic.name
        if loopback is not None and not cfg.loopback_device_name:
            cfg.loopback_device_name = loopback.name
        if vc is not None and not cfg.virtual_cable_name:
            cfg.virtual_cable_name = vc.name
        if mon is not None and not cfg.monitor_device_name:
            cfg.monitor_device_name = mon.name

    def _open_audio_streams(self) -> None:
        inv = enumerate_devices(force_refresh=False)
        self._inventory = inv
        self._bind_devices_from_inventory(inv)

        scen = self.usage_scenario
        need_dir_a = scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.SPEAK_ONLY)
        need_dir_b = scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY)

        if (
            need_dir_a
            and need_dir_b
            and self.config.local_monitor_enabled
            and endpoints_conflict(self._monitor_device, self._loopback_device)
        ):
            self.config.local_monitor_enabled = False
            self._emit_diagnostic(
                "warning",
                f"Local monitor disabled: '{self._monitor_device.name if self._monitor_device else ''}' "
                f"conflicts with WASAPI Loopback endpoint.",
            )

        if need_dir_a and (self._virtual_cable_device is not None or self._monitor_device is not None):
            self._playback = PlaybackController(
                primary_device=self._virtual_cable_device,
                monitor_device=self._monitor_device,
                loopback_device=self._loopback_device if need_dir_b else None,
                monitor_enabled=self.config.local_monitor_enabled,
                monitor_gain=self.config.local_monitor_gain,
                echo_guard=self.echo_guard,
                muted=self.config.tts_muted,
                initial_epoch=self.barge_in_epoch,
                on_error=lambda exc: self._handle_audio_fault("playback", exc),
                on_warning=lambda msg: self._emit_diagnostic("warning", msg),
            )
            self._playback.start()

        if need_dir_a:
            if self._mic_device is not None:
                self._mic_stream = MicCaptureStream(
                    self._mic_device,
                    on_audio=self._on_mic_pcm_16k,
                    on_rms=self._on_mic_rms,
                    on_error=lambda exc: self._handle_audio_fault("mic", exc),
                    muted=self.config.mic_muted,
                )
                self._mic_stream.start()
            else:
                self._emit_diagnostic("warning", "No physical microphone found.")

        if need_dir_b:
            if self._loopback_device is not None:
                self._loopback_stream = EndpointLoopbackStream(
                    self._loopback_device,
                    on_audio=self._on_loopback_pcm_16k,
                    on_inactivity=self._on_loopback_inactivity,
                    on_rms=self._on_loopback_rms,
                    on_error=lambda exc: self._handle_audio_fault("loopback", exc),
                    inactivity_timeout_s=max(0.45, self.config.vad_hangover_silence_ms / 1000.0),
                    watchdog_poll_s=0.10,
                )
                self._loopback_stream.start()
            else:
                self._emit_diagnostic("warning", "No Endpoint WASAPI Loopback device found.")

    def _close_audio_streams(self) -> None:
        if self._mic_stream is not None:
            try:
                self._mic_stream.stop()
            except Exception:
                pass
            self._mic_stream = None

        if self._loopback_stream is not None:
            try:
                self._loopback_stream.stop()
            except Exception:
                pass
            self._loopback_stream = None

        if self._playback is not None:
            try:
                self._playback.close()
            except Exception:
                pass
            self._playback = None

    def _handle_audio_fault(self, source: str, exc: Exception) -> None:
        with self._lock:
            if not self._running or self._recovering:
                return
            self._recovering = True
            seq = self._run_seq

        self._emit_diagnostic("audio_fault", f"Audio fault on {source}: {exc}")
        threading.Thread(
            target=self._recover_audio_worker,
            args=(source, exc, seq),
            name="AudioHotplugRecovery",
            daemon=True,
        ).start()

    def _recover_audio_worker(self, source: str, exc: Exception, seq: int) -> None:
        del exc
        try:
            with self._audio_io_lock:
                with self._lock:
                    if not self._running or not self._with_audio_io or seq != self._run_seq:
                        return
                self._set_state(PipelineState.RECOVERING, f"Recovering audio device ({source})...")
                self._close_audio_streams()

            time.sleep(0.35)
            with self._lock:
                if not self._running or not self._with_audio_io or seq != self._run_seq:
                    return

            inv = refresh_devices()
            with self._audio_io_lock:
                with self._lock:
                    if not self._running or not self._with_audio_io or seq != self._run_seq:
                        return
                    self._inventory = inv
                    self._bind_devices_from_inventory(inv)
                self._open_audio_streams()
                with self._lock:
                    if not self._running or seq != self._run_seq:
                        self._close_audio_streams()
                        return
                self._set_state(PipelineState.RUNNING, "Audio recovered")
                self._emit_diagnostic("recovered", f"Audio streams recovered after {source} fault.")
        except Exception as rec_exc:
            with self._lock:
                still_active = self._running and seq == self._run_seq
            if still_active:
                self._emit_error(f"Audio recovery failed after {source} fault: {rec_exc}", rec_exc)
                self._set_state(PipelineState.ERROR, f"Audio recovery failed: {rec_exc}")
        finally:
            with self._lock:
                self._recovering = False

    # ------------------------------------------------------------------
    # Start / Stop / Close
    # ------------------------------------------------------------------

    def start(self, *, with_audio_io: bool = True) -> None:
        """Load models (if needed), start worker threads, and open WASAPI audio streams."""
        with self._lock:
            if self._running:
                return
            self._closed = False
            self._with_audio_io = bool(with_audio_io)

        self._set_state(PipelineState.LOADING, f"Loading {self.config.model_tier.value} models...")
        try:
            self.load_models(self.config.model_tier)
        except Exception as exc:
            if not self._has_injected_engines:
                self.unload_models()
            self._set_state(PipelineState.ERROR, f"Model load failed: {exc}")
            self._emit_error(f"Model load failed: {exc}", exc)
            raise

        self._session_start_ts = time.time()
        self._clear_peer_pending()
        self._clear_refine_group()
        self._drain_worker_queues()
        if self._vad_a is not None:
            self._vad_a.reset()
        if self._vad_b is not None:
            self._vad_b.reset()

        with self._lock:
            self._run_seq += 1
            self._running = True
            self._telemetry_stop.clear()
            scen = self.usage_scenario
            if scen == UsageScenario.LISTEN_ONLY:
                self._workers = [
                    threading.Thread(target=self._dir_b_worker, name="DirBWorker", daemon=True),
                ]
            elif scen == UsageScenario.SPEAK_ONLY:
                self._workers = [
                    threading.Thread(target=self._dir_a_worker, name="DirAWorker", daemon=True),
                    threading.Thread(target=self._backtrans_worker, name="BackTransWorker", daemon=True),
                    threading.Thread(target=self._confirm_speak_worker, name="ConfirmSpeakWorker", daemon=True),
                ]
            else:
                self._workers = [
                    threading.Thread(target=self._dir_a_worker, name="DirAWorker", daemon=True),
                    threading.Thread(target=self._dir_b_worker, name="DirBWorker", daemon=True),
                    threading.Thread(target=self._backtrans_worker, name="BackTransWorker", daemon=True),
                    threading.Thread(target=self._confirm_speak_worker, name="ConfirmSpeakWorker", daemon=True),
                ]
            if self._peer_asr_secondary is not None and self._dual_asr_executor is None:
                self._dual_asr_executor = concurrent.futures.ThreadPoolExecutor(
                    max_workers=2,
                    thread_name_prefix="DualASR",
                )
            for th in self._workers:
                th.start()

            self._telemetry_thread = threading.Thread(
                target=self._telemetry_loop,
                name="TelemetryLoop",
                daemon=True,
            )
            self._telemetry_thread.start()

        if with_audio_io:
            try:
                with self._audio_io_lock:
                    self._open_audio_streams()
            except Exception as exc:
                self.stop(unload_models=True)
                self._set_state(PipelineState.ERROR, f"Audio stream open failed: {exc}")
                self._emit_error(f"Audio stream open failed: {exc}", exc)
                raise

        if self._hotplug_watcher is None:
            self._hotplug_watcher = DeviceHotplugWatcher(
                on_change=self._on_devices_changed,
                can_reinit_fn=lambda: not self._running,
            )
            self._hotplug_watcher.start(self._inventory)

        self._set_state(PipelineState.RUNNING, f"Running ({self.config.model_tier.value})")

    def stop(self, *, unload_models: bool = False) -> None:
        """Stop capture/playback streams and pipeline workers cleanly (optionally releasing GPU VRAM)."""
        self.barge_in()
        self._clear_peer_pending()
        self._clear_refine_group()
        with self._lock:
            self._run_seq += 1
            if not self._running and not self._workers:
                if unload_models and not self._has_injected_engines:
                    self.unload_models()
                self._set_state(PipelineState.IDLE, "Idle")
                return
            self._running = False
            self._telemetry_stop.set()
            workers = list(self._workers)
            self._workers.clear()
            tel_th = self._telemetry_thread
            self._telemetry_thread = None

        with self._audio_io_lock:
            self._close_audio_streams()

        for q in (
            self._dir_a_queue,
            self._dir_b_queue,
            self._backtrans_queue,
            self._confirm_speak_queue,
        ):
            with self._lock:
                try:
                    q.put_nowait(None)
                except queue.Full:
                    self._drain_single_queue_locked(q)
                    try:
                        q.put_nowait(None)
                    except Exception:
                        pass

        for th in workers:
            if th.is_alive() and th is not threading.current_thread():
                th.join(timeout=3.0)
        if tel_th is not None and tel_th.is_alive() and tel_th is not threading.current_thread():
            tel_th.join(timeout=1.5)

        self._drain_worker_queues()
        if self._vad_a is not None:
            self._vad_a.reset()
        if self._vad_b is not None:
            self._vad_b.reset()
        self._mic_rms = 0.0
        self._loopback_rms = 0.0
        if unload_models and not self._has_injected_engines:
            self.unload_models()
        self._set_state(PipelineState.IDLE, "Stopped")

    def close(self) -> None:
        """Stop session, stop hotplug watcher, and unload all ML models from VRAM."""
        if self._closed:
            return
        self._closed = True
        self.stop()
        if self._dual_asr_executor is not None:
            try:
                self._dual_asr_executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            self._dual_asr_executor = None
        if self._hotplug_watcher is not None:
            self._hotplug_watcher.stop()
            self._hotplug_watcher = None
        self.unload_models()

    def _on_devices_changed(self, inv: DeviceInventory) -> None:
        self._inventory = inv
        self._bind_devices_from_inventory(inv)
        self._emit_diagnostic("devices_changed", "System audio device topology updated.")

    def _drain_single_queue_locked(self, q: queue.Queue) -> None:
        while True:
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self._active_jobs = max(0, self._active_jobs - 1)
        self._idle_cv.notify_all()

    def _put_job_locked(self, q: queue.Queue, item: Any) -> None:
        try:
            q.put_nowait(item)
        except queue.Full:
            try:
                dropped = q.get_nowait()
                if dropped is not None:
                    self._active_jobs = max(0, self._active_jobs - 1)
            except queue.Empty:
                pass
            q.put_nowait(item)
        self._active_jobs += 1

    def _drain_worker_queues(self) -> None:
        with self._lock:
            self._drain_single_queue_locked(self._dir_a_queue)
            self._drain_single_queue_locked(self._dir_b_queue)
            self._drain_single_queue_locked(self._backtrans_queue)
            self._drain_single_queue_locked(self._confirm_speak_queue)
            if not self._running:
                self._active_jobs = 0
                self._idle_cv.notify_all()

    # ------------------------------------------------------------------
    # Audio Callbacks & Direct Audio Injection API
    # ------------------------------------------------------------------

    def _on_mic_rms(self, rms: float) -> None:
        self._mic_rms = rms

    def _on_loopback_rms(self, rms: float) -> None:
        self._loopback_rms = 0.0 if self.config.loopback_muted else rms

    def _on_mic_pcm_16k(self, pcm_16k: np.ndarray) -> None:
        if (
            not self._running
            or self.usage_scenario == UsageScenario.LISTEN_ONLY
            or self.config.mic_muted
            or self._vad_a is None
        ):
            return
        t0 = time.perf_counter()
        segments = self._vad_a.feed_audio(pcm_16k)
        vad_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if segments:
            epoch = self.barge_in_epoch
            for seg in segments:
                self._enqueue_dir_a(seg, epoch, vad_ms)

    def _on_loopback_pcm_16k(self, pcm_16k: np.ndarray) -> None:
        if (
            not self._running
            or self.usage_scenario == UsageScenario.SPEAK_ONLY
            or self.config.loopback_muted
            or self._vad_b is None
        ):
            return
        t0 = time.perf_counter()
        segments = self._vad_b.feed_audio(pcm_16k)
        vad_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        for seg in segments:
            self._enqueue_dir_b(seg, vad_ms)

    def _on_loopback_inactivity(self) -> None:
        """Watchdog handler: flush VAD_B when remote loopback endpoint goes silent >=450ms."""
        if (
            not self._running
            or self.usage_scenario == UsageScenario.SPEAK_ONLY
            or self.config.loopback_muted
            or self._vad_b is None
        ):
            return
        if not self._vad_b.in_speech:
            return
        t0 = time.perf_counter()
        seg = self._vad_b.flush()
        vad_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if seg is not None:
            self._emit_diagnostic("watchdog", f"Loopback silence watchdog flushed {seg.duration_ms:.0f} ms segment.")
            self._enqueue_dir_b(seg, vad_ms)

    def inject_mic_audio(self, pcm_16k: np.ndarray, *, flush: bool = True) -> list[SpeechSegment]:
        """Feed 16 kHz mono float32 audio through production VAD_A -> Dir A pipeline."""
        if self.usage_scenario == UsageScenario.LISTEN_ONLY or self.config.mic_muted:
            return []
        self._ensure_vads()
        assert self._vad_a is not None
        t0 = time.perf_counter()
        arr = np.asarray(pcm_16k, dtype=np.float32)
        self._mic_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        segments = self._vad_a.feed_audio(arr)
        if flush:
            tail = self._vad_a.flush()
            if tail is not None:
                segments.append(tail)
        vad_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        epoch = self.barge_in_epoch
        for seg in segments:
            self._enqueue_dir_a(seg, epoch, vad_ms)
        return segments

    def inject_loopback_audio(self, pcm_16k: np.ndarray, *, flush: bool = True) -> list[SpeechSegment]:
        """Feed 16 kHz mono float32 audio through production VAD_B -> Dir B pipeline."""
        if self.usage_scenario == UsageScenario.SPEAK_ONLY or self.config.loopback_muted:
            return []
        self._ensure_vads()
        assert self._vad_b is not None
        t0 = time.perf_counter()
        arr = np.asarray(pcm_16k, dtype=np.float32)
        self._loopback_rms = float(np.sqrt(np.mean(arr * arr))) if arr.size else 0.0
        segments = self._vad_b.feed_audio(arr)
        if flush:
            tail = self._vad_b.flush()
            if tail is not None:
                segments.append(tail)
        vad_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        for seg in segments:
            self._enqueue_dir_b(seg, vad_ms)
        return segments

    def _next_utterance_id(self) -> str:
        with self._lock:
            self._utterance_seq += 1
            return f"u_{self._utterance_seq}"

    def _enqueue_dir_a(self, seg: SpeechSegment, epoch: int, vad_ms: float) -> None:
        task = _DirATask(
            utterance_id=self._next_utterance_id(),
            segment=seg,
            epoch=epoch,
            vad_ms=vad_ms,
            created_ts=time.perf_counter(),
        )
        with self._lock:
            self._put_job_locked(self._dir_a_queue, task)

    def _enqueue_dir_b(self, seg: SpeechSegment, vad_ms: float) -> None:
        task = _DirBTask(
            utterance_id=self._next_utterance_id(),
            segment=seg,
            vad_ms=vad_ms,
            created_ts=time.perf_counter(),
        )
        with self._lock:
            self._put_job_locked(self._dir_b_queue, task)

    # ------------------------------------------------------------------
    # Live Call Controls (Barge-In, Mute, Monitor, Confirmation Gate)
    # ------------------------------------------------------------------

    def barge_in(self) -> int:
        """Increment monotonic barge_in_epoch, stop/fade active TTS, and truncate EchoGuard."""
        with self._epoch_lock:
            self._barge_in_epoch += 1
            new_epoch = self._barge_in_epoch
            if self._playback is not None:
                self._playback.barge_in(target_epoch=new_epoch)
            else:
                self.echo_guard.truncate_active(grace_s=0.5)

        self._emit_diagnostic("barge_in", f"Barge-in triggered (epoch={new_epoch}).")
        return new_epoch

    def set_mic_muted(self, muted: bool) -> None:
        self.config.mic_muted = bool(muted)
        if self._mic_stream is not None:
            self._mic_stream.muted = self.config.mic_muted
        if self.config.mic_muted and self._vad_a is not None:
            self._vad_a.reset()
            self._mic_rms = 0.0

    def set_loopback_muted(self, muted: bool) -> None:
        """Pause/resume remote caller audio transcription & translation (Direction B)."""
        self.config.loopback_muted = bool(muted)
        if self.config.loopback_muted:
            self._clear_peer_pending()
            self._clear_refine_group()
            if self._vad_b is not None:
                self._vad_b.reset()
            self._loopback_rms = 0.0
            with self._lock:
                self._drain_single_queue_locked(self._dir_b_queue)
        self._emit_diagnostic(
            "loopback_mute",
            "Remote caller translation PAUSED." if self.config.loopback_muted else "Remote caller translation RESUMED.",
        )

    def set_tts_muted(self, muted: bool) -> None:
        self.config.tts_muted = bool(muted)
        if self._playback is not None:
            self._playback.set_muted(self.config.tts_muted)
        if self.config.tts_muted:
            self.barge_in()

    def set_confirm_before_speak(self, enabled: bool) -> None:
        self.config.confirm_before_speak = bool(enabled)

    def set_context_refine_enabled(self, enabled: bool | None) -> None:
        """Enable/disable (or reset to scenario default via None) Direction B Pass-2 context refinement."""
        self.config.context_refine_enabled = None if enabled is None else bool(enabled)
        if not self.config.effective_context_refine_enabled():
            self._clear_refine_group()

    def set_local_monitor(
        self,
        enabled: bool,
        gain: float | None = None,
    ) -> tuple[bool, str]:
        """Toggle local headphone monitor with loopback endpoint conflict enforcement."""
        if gain is not None:
            self.config.local_monitor_gain = max(0.0, min(1.0, float(gain)))
        need_dir_b = self.usage_scenario in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY)
        if enabled and need_dir_b and endpoints_conflict(self._monitor_device, self._loopback_device):
            self.config.local_monitor_enabled = False
            msg = (
                f"Local monitor blocked: '{self._monitor_device.name if self._monitor_device else ''}' "
                f"is the same endpoint as WASAPI Loopback."
            )
            self._emit_diagnostic("warning", msg)
            return False, msg

        self.config.local_monitor_enabled = bool(enabled)
        if self._playback is not None:
            return self._playback.configure_devices(
                monitor_device=self._monitor_device,
                loopback_device=self._loopback_device if need_dir_b else None,
                monitor_enabled=self.config.local_monitor_enabled,
                monitor_gain=self.config.local_monitor_gain,
            )
        return True, "Local monitor updated"

    def set_monitor_gain(self, gain: float) -> None:
        self.config.local_monitor_gain = max(0.0, min(1.0, float(gain)))
        if self._playback is not None:
            self._playback.set_monitor_gain(self.config.local_monitor_gain)

    def select_devices(
        self,
        *,
        mic_name: str | None = None,
        loopback_name: str | None = None,
        virtual_cable_name: str | None = None,
        monitor_name: str | None = None,
    ) -> tuple[bool, str]:
        """Update persisted device names and re-open streams if currently running."""
        if mic_name is not None:
            self.config.mic_device_name = mic_name
        if loopback_name is not None:
            self.config.loopback_device_name = loopback_name
        if virtual_cable_name is not None:
            self.config.virtual_cable_name = virtual_cable_name
        if monitor_name is not None:
            self.config.monitor_device_name = monitor_name

        inv = self.inventory
        self._bind_devices_from_inventory(inv)
        if self.config.local_monitor_enabled and endpoints_conflict(self._monitor_device, self._loopback_device):
            self.config.local_monitor_enabled = False
            msg = "Monitor disabled because selected monitor matches WASAPI Loopback endpoint."
            self._emit_diagnostic("warning", msg)
        else:
            msg = "Devices updated"

        with self._audio_io_lock:
            if self._running and self._with_audio_io:
                self._close_audio_streams()
                self._open_audio_streams()
        return (not (self.config.local_monitor_enabled is False and "Monitor disabled" in msg)), msg

    # ------------------------------------------------------------------
    # Critical-Scene Confirmation Queue
    # ------------------------------------------------------------------

    def list_pending_confirmations(self) -> list[PendingConfirmation]:
        with self._lock:
            return list(self._pending.values())

    def approve_confirmation(
        self,
        utterance_id: str,
        *,
        edited_my_text: str | None = None,
        edited_zh_text: str | None = None,
    ) -> PendingConfirmation | None:
        """Approve (and optionally edit) a queued confirmation item for TTS + playback."""
        with self._lock:
            pending = self._pending.pop(utterance_id, None)
        if pending is None:
            return None

        resolved_emitted = False
        try:
            zh_src = pending.zh_source
            en_pivot = pending.en_pivot
            my_text = pending.my_translated
            glossary_hits = list(pending.glossary_hits)
            back_zh = pending.back_translation
            tts_in = pending.tts_input_text

            if edited_zh_text is not None and edited_zh_text.strip() and edited_zh_text.strip() != pending.zh_source:
                if self._translator is None:
                    raise RuntimeError("Translator is not loaded.")
                src_lang = pending.src_lang or self.local_lang
                tgt_lang = pending.tgt_lang or self.remote_lang
                zh_src = edited_zh_text.strip()
                tgt_text_out, en_pivot, glossary_hits, _mt_ms, _src_proc = self._run_translate(zh_src, src_lang, tgt_lang)
                my_text = tgt_text_out
                tts_in = get_rule_pack(tgt_lang).prepare_for_tts(my_text)
                back_zh = self._safe_back_translate(my_text, src_lang=tgt_lang, tgt_lang=src_lang)
            elif edited_my_text is not None and edited_my_text.strip():
                src_lang = pending.src_lang or self.local_lang
                tgt_lang = pending.tgt_lang or self.remote_lang
                my_text = edited_my_text.strip()
                tts_in = get_rule_pack(tgt_lang).prepare_for_tts(my_text)
                if self._translator is not None:
                    back_zh = self._safe_back_translate(my_text, src_lang=tgt_lang, tgt_lang=src_lang)

            updated = replace(
                pending,
                zh_source=zh_src,
                en_pivot=en_pivot,
                my_translated=my_text,
                tts_input_text=tts_in,
                back_translation=back_zh,
                glossary_hits=glossary_hits,
            )

            cur_epoch = self.barge_in_epoch
            with self._lock:
                is_running = self._running
                if is_running:
                    self._put_job_locked(
                        self._confirm_speak_queue,
                        _ApprovedSpeakTask(pending=updated, epoch=cur_epoch),
                    )

            cb_res = self.on_confirmation_resolved
            if cb_res is not None:
                try:
                    cb_res(utterance_id, "approved")
                except Exception:
                    pass
            resolved_emitted = True

            if not is_running:
                self._execute_approved_speak(_ApprovedSpeakTask(pending=updated, epoch=cur_epoch))
            return updated
        except Exception as exc:
            if not resolved_emitted:
                with self._lock:
                    if utterance_id not in self._pending:
                        self._pending[utterance_id] = pending
            self._emit_error(f"Confirmation approval failed: {exc}", exc)
            raise

    def cancel_confirmation(self, utterance_id: str) -> bool:
        with self._lock:
            removed = self._pending.pop(utterance_id, None)
        if removed is None:
            return False
        cb_res = self.on_confirmation_resolved
        if cb_res is not None:
            try:
                cb_res(utterance_id, "cancelled")
            except Exception:
                pass
        return True

    # ------------------------------------------------------------------
    # Subtitles & Optional Export (Memory-Only by Default)
    # ------------------------------------------------------------------

    def get_subtitles(self) -> list[SubtitleRecord]:
        with self._lock:
            return list(self._subtitles)

    def clear_subtitles(self) -> None:
        with self._lock:
            self._subtitles.clear()
        self._clear_refine_group()

    def set_record_subtitles(self, enabled: bool, log_path: Path | str | None = None) -> Path | None:
        """Toggle optional disk subtitle recording (strictly OFF by default)."""
        self.config.record_subtitles = bool(enabled)
        if not self.config.record_subtitles:
            self._subtitle_log_path = None
            return None
        if log_path is not None:
            self._subtitle_log_path = Path(log_path)
        elif self._subtitle_log_path is None:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self._subtitle_log_path = get_user_data_dir() / "subtitles" / f"call_{stamp}.jsonl"
        return self._subtitle_log_path

    def export_subtitles(self, path: Path | str, fmt: str = "txt") -> Path:
        """Export in-memory session subtitles to .txt, .srt, or .json on explicit user request."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        chosen = fmt.strip().lower().lstrip(".")
        with self._lock:
            records = list(self._subtitles)

        if chosen == "json":
            payload = [
                {
                    "utterance_id": r.utterance_id,
                    "direction": r.direction.value,
                    "speaker": r.speaker,
                    "source_text": r.source_text,
                    "translated_text": r.translated_text,
                    "back_translation": r.back_translation,
                    "timestamp": r.timestamp,
                    "duration_ms": r.duration_ms,
                    "e2e_ms": r.e2e_ms,
                }
                for r in records
            ]
            target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        elif chosen == "srt":
            blocks: list[str] = []
            for idx, r in enumerate(records, start=1):
                rel_start = max(0.0, r.timestamp - self._session_start_ts)
                dur_s = max(1.5, r.duration_ms / 1000.0 if r.duration_ms > 0 else 2.5)
                lines = [
                    str(idx),
                    f"{_format_srt_ts(rel_start)} --> {_format_srt_ts(rel_start + dur_s)}",
                    f"[{r.speaker}] {r.source_text}",
                    r.translated_text,
                ]
                if r.back_translation:
                    lines.append(f"(回译: {r.back_translation})")
                blocks.append("\n".join(lines))
            target.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")
        else:
            lines_out: list[str] = []
            for r in records:
                ts_str = datetime.fromtimestamp(r.timestamp).strftime("%H:%M:%S")
                line = f"[{ts_str}] {r.speaker}: {r.source_text} -> {r.translated_text}"
                if r.back_translation:
                    line += f" (回译: {r.back_translation})"
                lines_out.append(line)
            target.write_text("\n".join(lines_out) + ("\n" if lines_out else ""), encoding="utf-8")
        return target

    def _record_subtitle(self, rec: SubtitleRecord) -> None:
        with self._lock:
            replaces_ids = tuple(str(x) for x in (getattr(rec, "replaces_ids", ()) or ()) if x)
            if replaces_ids:
                replace_set = set(replaces_ids)
                first_idx: int | None = None
                kept: list[SubtitleRecord] = []
                for idx_i, existing in enumerate(self._subtitles):
                    if existing.utterance_id in replace_set:
                        if first_idx is None:
                            first_idx = len(kept)
                    else:
                        kept.append(existing)
                if first_idx is not None:
                    kept.insert(first_idx, rec)
                else:
                    kept.append(rec)
                self._subtitles = kept
            else:
                insert_after_id = str(getattr(rec, "insert_after_id", "") or "")
                inserted = False
                if insert_after_id:
                    for idx_i, existing in enumerate(self._subtitles):
                        if existing.utterance_id == insert_after_id:
                            self._subtitles.insert(idx_i + 1, rec)
                            inserted = True
                            break
                if not inserted:
                    self._subtitles.append(rec)
            should_log = self.config.record_subtitles
            log_path = self._subtitle_log_path

        if should_log and log_path is not None:
            try:
                log_path.parent.mkdir(parents=True, exist_ok=True)
                entry = {
                    "utterance_id": rec.utterance_id,
                    "direction": rec.direction.value,
                    "speaker": rec.speaker,
                    "source_text": rec.source_text,
                    "translated_text": rec.translated_text,
                    "back_translation": rec.back_translation,
                    "timestamp": rec.timestamp,
                    "duration_ms": rec.duration_ms,
                    "e2e_ms": rec.e2e_ms,
                }
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            except Exception:
                pass

        cb = self.on_subtitle
        if cb is not None:
            try:
                cb(rec)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Pipeline Workers
    # ------------------------------------------------------------------

    def _begin_job(self) -> None:
        with self._lock:
            self._active_jobs += 1

    def _end_job(self) -> None:
        with self._lock:
            self._active_jobs = max(0, self._active_jobs - 1)
            self._idle_cv.notify_all()

    def wait_for_idle(self, timeout_s: float = 15.0) -> bool:
        """Wait until all queued ASR/MT/TTS/BackTrans jobs and playback finish."""
        deadline = time.monotonic() + max(0.1, float(timeout_s))
        with self._lock:
            while True:
                queues_empty = (
                    self._dir_a_queue.empty()
                    and self._dir_b_queue.empty()
                    and self._backtrans_queue.empty()
                    and self._confirm_speak_queue.empty()
                )
                pb_idle = self._playback is None or not self._playback.is_playing
                if self._active_jobs == 0 and queues_empty and pb_idle:
                    return True
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._idle_cv.wait(timeout=min(0.05, rem))

    def _safe_back_translate(
        self,
        remote_text: str,
        *,
        src_lang: str | None = None,
        tgt_lang: str | None = None,
    ) -> str:
        if self._translator is None:
            return ""
        s_lang = (src_lang or self.remote_lang).strip().lower()
        t_lang = (tgt_lang or self.local_lang).strip().lower()
        if s_lang == "my" and t_lang == "zh" and hasattr(self._translator, "back_translate_my_to_zh"):
            try:
                return self._translator.back_translate_my_to_zh(
                    remote_text,
                    beam_size=self.config.back_translation_beam_size,
                    glossary=self.glossary,
                )
            except TypeError:
                return self._translator.back_translate_my_to_zh(
                    remote_text,
                    beam_size=self.config.back_translation_beam_size,
                )
        if hasattr(self._translator, "back_translate"):
            try:
                return self._translator.back_translate(
                    remote_text,
                    src_lang=s_lang,
                    tgt_lang=t_lang,
                    beam_size=self.config.back_translation_beam_size,
                    glossary=self.glossary,
                )
            except TypeError:
                return self._translator.back_translate(
                    remote_text,
                    src_lang=s_lang,
                    tgt_lang=t_lang,
                    beam_size=self.config.back_translation_beam_size,
                )
        if hasattr(self._translator, "translate"):
            res = self._translator.translate(
                remote_text,
                src_lang=s_lang,
                tgt_lang=t_lang,
                glossary=self.glossary,
                beam_size=self.config.back_translation_beam_size,
            )
            return str(getattr(res, "tgt_text", "") or "")
        return ""

    def _build_local_hotwords(self, lang_code: str) -> str:
        """Combine configured ASR hotwords with active glossary terms for `lang_code`."""
        tokens = [tok for tok in (self.config.chinese_asr_hotwords or "").split() if tok] if lang_code == "zh" else []
        seen = set(tokens)
        try:
            direction = make_glossary_direction(lang_code, self.remote_lang)
            for entry in self.glossary.list_entries(direction, enabled_only=True):
                term = entry.src_term.strip()
                if term and term not in seen:
                    seen.add(term)
                    tokens.append(term)
        except Exception:
            pass
        return " ".join(tokens[:40])

    def _run_asr(
        self,
        engine: Any,
        pcm_16k: np.ndarray,
        lang_code: str,
        *,
        hotwords: str = "",
        crisp_lang_arg: str | None = None,
        hallucination_flag: list[bool] | None = None,
    ) -> tuple[str, str, float]:
        """Run ASR across ChineseASREngine, Qwen3ASREngine, MyanmarASREngine, CrispOmniASREngine, or stubs."""
        pack = self._get_pack_safe(lang_code)
        if isinstance(engine, CrispOmniASREngine) or hasattr(engine, "crisp_lang_arg"):
            lang_arg = crisp_lang_arg or (pack.crisp_lang_arg if pack is not None else None)
            try:
                res = engine.transcribe(pcm_16k, language=lang_code, crisp_lang_arg=lang_arg)
            except TypeError:
                res = engine.transcribe(pcm_16k)
            if hallucination_flag is not None:
                if hasattr(res, "hallucination_filtered"):
                    hallucination_flag.append(bool(getattr(res, "hallucination_filtered", False)))
                else:
                    hallucination_flag.append(bool(getattr(engine, "last_hallucination_filtered", False)))
            raw_txt = (getattr(res, "merged_text", None) or getattr(res, "text", "") or "").strip()
            cleaned = pack.postprocess_asr(raw_txt) if (pack is not None and raw_txt) else raw_txt
            if pack is not None and cleaned:
                cleaned = pack.filter_asr_hallucinations(cleaned)
            latency = float(getattr(res, "latency_ms", 0.0) or 0.0)
            return cleaned, cleaned, latency

        if lang_code == "my":
            res = engine.transcribe(pcm_16k)
            merged = (getattr(res, "merged_text", None) or getattr(res, "text", "") or "").strip()
            raw = (getattr(res, "raw_syllables", None) or merged).strip()
            if pack is not None:
                merged = pack.filter_asr_hallucinations(pack.postprocess_asr(merged)) if merged else ""
                if not merged:
                    raw = ""
            latency = float(getattr(res, "latency_ms", 0.0) or 0.0)
            return raw, merged, latency

        kwargs: dict[str, Any] = {}
        if lang_code == "zh" and hotwords:
            kwargs["hotwords"] = hotwords
        kwargs["language"] = lang_code
        try:
            res = engine.transcribe(pcm_16k, **kwargs)
        except TypeError:
            try:
                if lang_code == "zh" and hotwords:
                    res = engine.transcribe(pcm_16k, hotwords=hotwords)
                else:
                    res = engine.transcribe(pcm_16k)
            except TypeError:
                res = engine.transcribe(pcm_16k)

        raw_txt = (getattr(res, "text", None) or getattr(res, "merged_text", "") or "").strip()
        if pack is not None and raw_txt:
            cleaned = pack.filter_asr_hallucinations(pack.postprocess_asr(raw_txt))
        else:
            cleaned = get_rule_pack(lang_code).postprocess_asr(raw_txt) if raw_txt else ""
        latency = float(getattr(res, "latency_ms", 0.0) or 0.0)
        return cleaned, cleaned, latency

    def _run_translate(
        self,
        text: str,
        src_lang: str,
        tgt_lang: str,
        *,
        noisy_asr_repair: bool = False,
    ) -> tuple[str, str, list[str], float, str]:
        """Run MT via isolated LanguagePack MT rules (preserving legacy zh<->my test stubs)."""
        src_pack = self._get_pack_safe(src_lang)
        tgt_pack = self._get_pack_safe(tgt_lang)
        active_mt_rules = (
            src_pack.mt_rules
            if (src_pack is not None and src_lang != "zh")
            else (tgt_pack.mt_rules if tgt_pack is not None else None)
        )

        if src_lang == "zh" and tgt_lang == "my" and hasattr(self._translator, "translate_zh_to_my") and not isinstance(
            self._translator, HyMT2Translator
        ):
            mt_res = self._translator.translate_zh_to_my(
                text,
                glossary=self.glossary,
                beam_size=self.config.mt_beam_size,
            )
            return (
                mt_res.tgt_my,
                mt_res.en_pivot,
                list(mt_res.glossary_hits),
                float(mt_res.latency_ms),
                mt_res.src_zh,
            )
        if src_lang == "my" and tgt_lang == "zh" and hasattr(self._translator, "translate_my_to_zh") and not isinstance(
            self._translator, HyMT2Translator
        ):
            mt_res = self._translator.translate_my_to_zh(
                text,
                glossary=self.glossary,
                beam_size=self.config.mt_beam_size,
            )
            return (
                mt_res.tgt_zh,
                "",
                list(mt_res.glossary_hits),
                float(mt_res.latency_ms),
                mt_res.src_my_merged,
            )
        if noisy_asr_repair:
            try:
                mt_res = self._translator.translate(
                    text,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                    beam_size=self.config.mt_beam_size,
                    mt_rules=active_mt_rules,
                    noisy_asr_repair=True,
                )
            except TypeError:
                try:
                    mt_res = self._translator.translate(
                        text,
                        src_lang=src_lang,
                        tgt_lang=tgt_lang,
                        glossary=self.glossary,
                        beam_size=self.config.mt_beam_size,
                        mt_rules=active_mt_rules,
                    )
                except TypeError:
                    mt_res = self._translator.translate(
                        text,
                        src_lang=src_lang,
                        tgt_lang=tgt_lang,
                        glossary=self.glossary,
                        beam_size=self.config.mt_beam_size,
                    )
        else:
            try:
                mt_res = self._translator.translate(
                    text,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                    beam_size=self.config.mt_beam_size,
                    mt_rules=active_mt_rules,
                )
            except TypeError:
                mt_res = self._translator.translate(
                    text,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                    beam_size=self.config.mt_beam_size,
                )
        return (
            mt_res.tgt_text,
            getattr(mt_res, "en_pivot", ""),
            list(getattr(mt_res, "glossary_hits", [])),
            float(getattr(mt_res, "latency_ms", 0.0)),
            getattr(mt_res, "src_text", text),
        )

    def _run_dual_asr_peer(
        self,
        pcm_16k: np.ndarray,
        src_lang: str,
    ) -> tuple[str, str, str, float]:
        """Run primary & secondary Peer ASR in parallel; returns (primary_raw, primary_disp, secondary_disp, wall_ms)."""
        t0 = time.perf_counter()
        self._last_peer_asr_degraded = False
        pack = self._get_pack_safe(src_lang)
        crisp_arg = pack.crisp_lang_arg if pack is not None else None
        primary_engine = self._myanmar_asr
        secondary_engine = self._peer_asr_secondary

        if secondary_engine is None:
            raw_a, disp_a, asr_ms = self._run_asr(primary_engine, pcm_16k, src_lang)
            return raw_a, disp_a, "", asr_ms

        # v0.4.6: For languages opted into narrowband_skip_secondary_asr (e.g. 'my'), skip
        # wideband-only secondary GPU ASR on 8 kHz narrowband telephone audio and flag degraded
        # fallback so Hy-MT3 applies P2a noisy-ASR homophone repair on primary output (0 VRAM).
        skip_narrowband = bool(getattr(pack, "narrowband_skip_secondary_asr", False)) if pack is not None else False
        if skip_narrowband and is_narrowband_phone_audio(pcm_16k):
            raw_a, disp_a, asr_ms = self._run_asr(primary_engine, pcm_16k, src_lang)
            if disp_a:
                self._last_peer_asr_degraded = True
            self._emit_diagnostic(
                "narrowband_skip",
                f"Narrowband phone audio detected for '{src_lang}': skipped secondary ASR, enabling noisy-ASR repair.",
            )
            return raw_a, disp_a, "", asr_ms

        ex = self._dual_asr_executor
        local_ex = False
        if ex is None:
            ex = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="DualASR")
            local_ex = True

        sec_halluc_flag: list[bool] = []
        try:
            fut_a = ex.submit(self._run_asr, primary_engine, pcm_16k, src_lang)
            fut_b = ex.submit(
                self._run_asr,
                secondary_engine,
                pcm_16k,
                src_lang,
                crisp_lang_arg=crisp_arg,
                hallucination_flag=sec_halluc_flag,
            )

            raw_a, disp_a = "", ""
            disp_b = ""
            try:
                raw_a, disp_a, _ = fut_a.result()
            except Exception as exc_a:
                self._emit_diagnostic("warning", f"Dual-ASR primary failed: {exc_a}")
            try:
                _raw_b, disp_b, _ = fut_b.result()
            except Exception as exc_b:
                self._emit_diagnostic("warning", f"Dual-ASR secondary failed: {exc_b}")
        finally:
            if local_ex:
                ex.shutdown(wait=False)

        sec_filtered = (
            bool(sec_halluc_flag[-1])
            if sec_halluc_flag
            else bool(getattr(secondary_engine, "last_hallucination_filtered", False))
        )
        if disp_a and not disp_b and sec_filtered:
            self._last_peer_asr_degraded = True
            self._emit_diagnostic(
                "asr_hallucination_fallback",
                f"Secondary ASR wrong-script hallucination filtered for '{src_lang}'; enabling noisy-ASR repair.",
            )

        wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return raw_a, disp_a, disp_b, wall_ms

    def _dir_a_worker(self) -> None:
        while self._running:
            try:
                task = self._dir_a_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if task is None:
                break
            try:
                self._process_dir_a_task(task)
            except Exception as exc:
                self._emit_error(f"Direction A error: {exc}", exc)
            finally:
                self._end_job()

    def _process_dir_a_task(self, task: _DirATask) -> None:
        if task.epoch != self.barge_in_epoch or not self._running:
            self._emit_diagnostic("stale_discarded", f"Discarded stale Dir A segment {task.utterance_id} before ASR.")
            return
        if self._chinese_asr is None or self._translator is None:
            return

        src_lang = self.local_lang
        tgt_lang = self.remote_lang
        local_hotwords = self._build_local_hotwords(src_lang)
        raw_for_mt, src_display, asr_ms = self._run_asr(
            self._chinese_asr,
            task.segment.pcm_16k,
            src_lang,
            hotwords=local_hotwords,
        )
        if not src_display:
            return

        if task.epoch != self.barge_in_epoch or not self._running:
            self._emit_diagnostic("stale_discarded", f"Discarded stale Dir A utterance {task.utterance_id} before MT.")
            return

        tgt_text, en_pivot, glossary_hits, mt_ms, _src_proc = self._run_translate(raw_for_mt, src_lang, tgt_lang)
        if not tgt_text:
            return

        tts_in = get_rule_pack(tgt_lang).prepare_for_tts(tgt_text)

        if self.config.confirm_before_speak:
            back_local = self._safe_back_translate(tgt_text, src_lang=tgt_lang, tgt_lang=src_lang)
            pending = PendingConfirmation(
                utterance_id=task.utterance_id,
                epoch=task.epoch,
                zh_source=src_display,
                en_pivot=en_pivot,
                my_translated=tgt_text,
                tts_input_text=tts_in,
                back_translation=back_local,
                glossary_hits=list(glossary_hits),
                vad_ms=task.vad_ms,
                asr_ms=asr_ms,
                mt_ms=mt_ms,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
            )
            with self._lock:
                self._pending[task.utterance_id] = pending
            cb_pend = self.on_pending_confirmation
            if cb_pend is not None:
                try:
                    cb_pend(pending)
                except Exception:
                    pass
            return

        tts_ms = 0.0
        # Check epoch & mute BEFORE TTS synthesis
        if not self.config.tts_muted and task.epoch == self.barge_in_epoch and self._tts is not None:
            tts_res = self._tts.synthesize(tgt_text, steps=self.config.effective_tts_steps())
            tts_ms = tts_res.latency_ms
            if tts_res.tts_input_text:
                tts_in = tts_res.tts_input_text

            # Re-check epoch & mute IMMEDIATELY BEFORE PlaybackController.enqueue()
            if task.epoch != self.barge_in_epoch or self.config.tts_muted or not self._running:
                self._emit_diagnostic(
                    "stale_discarded",
                    f"Discarded stale TTS audio for {task.utterance_id} before playback enqueue.",
                )
            elif tts_res.pcm_24k.size > 0:
                if self._playback is not None:
                    self._playback.enqueue(tts_res.pcm_24k, tts_in, epoch=task.epoch)
                else:
                    # Headless/injection mode without physical PlaybackController still anchors EchoGuard
                    self.echo_guard.record_outbound(tts_in, tts_res.duration_s, started_at=time.monotonic())

        with self._lock:
            self._put_job_locked(
                self._backtrans_queue,
                _BackTransTask(
                    utterance_id=task.utterance_id,
                    zh_source=src_display,
                    tgt_text=tgt_text,
                    en_pivot=en_pivot,
                    glossary_hits=list(glossary_hits),
                    mt_ms=mt_ms,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    tts_in=tts_in,
                    vad_ms=task.vad_ms,
                    asr_ms=asr_ms,
                    tts_ms=tts_ms,
                    audio_dur_ms=task.segment.duration_ms,
                    start_ts=task.created_ts,
                ),
            )

    def _backtrans_worker(self) -> None:
        while self._running:
            try:
                bt = self._backtrans_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if bt is None:
                break
            try:
                back_local = ""
                if self._translator is not None:
                    back_local = self._safe_back_translate(
                        bt.tgt_text,
                        src_lang=bt.tgt_lang,
                        tgt_lang=bt.src_lang,
                    )
                e2e_ms = round((time.perf_counter() - bt.start_ts) * 1000.0, 2)
                self._dir_a_e2e_ms = e2e_ms

                rec = SubtitleRecord(
                    utterance_id=bt.utterance_id,
                    direction=Direction.DIR_A_ZH_TO_MY,
                    speaker="You",
                    source_text=bt.zh_source,
                    translated_text=bt.tgt_text,
                    back_translation=back_local,
                    timestamp=time.time(),
                    duration_ms=bt.audio_dur_ms,
                    e2e_ms=e2e_ms,
                    src_lang=bt.src_lang,
                    tgt_lang=bt.tgt_lang,
                )
                self._record_subtitle(rec)

                cb_u = self.on_utterance
                if cb_u is not None:
                    try:
                        cb_u(
                            UtteranceEvent(
                                utterance_id=bt.utterance_id,
                                direction=Direction.DIR_A_ZH_TO_MY,
                                src_text=bt.zh_source,
                                tgt_text=bt.tgt_text,
                                back_translation=back_local,
                                en_pivot=bt.en_pivot,
                                tts_input_text=bt.tts_in,
                                glossary_hits=list(bt.glossary_hits),
                                vad_ms=bt.vad_ms,
                                asr_ms=bt.asr_ms,
                                mt_ms=bt.mt_ms,
                                tts_ms=bt.tts_ms,
                                e2e_ms=e2e_ms,
                                status="completed",
                                src_lang=bt.src_lang,
                                tgt_lang=bt.tgt_lang,
                            )
                        )
                    except Exception:
                        pass
            except Exception as exc:
                self._emit_error(f"Back-translation error: {exc}", exc)
            finally:
                self._end_job()

    def _confirm_speak_worker(self) -> None:
        while self._running:
            try:
                task = self._confirm_speak_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if task is None:
                break
            try:
                self._execute_approved_speak(task)
            except Exception as exc:
                self._emit_error(f"Confirmed playback error: {exc}", exc)
            finally:
                self._end_job()

    def _execute_approved_speak(self, task: _ApprovedSpeakTask) -> None:
        p = task.pending
        tts_in = p.tts_input_text
        tts_ms = 0.0
        t0 = time.perf_counter()

        if not self.config.tts_muted and task.epoch == self.barge_in_epoch and self._tts is not None:
            tts_res = self._tts.synthesize(p.my_translated, steps=self.config.effective_tts_steps())
            tts_ms = tts_res.latency_ms
            if tts_res.tts_input_text:
                tts_in = tts_res.tts_input_text

            if task.epoch == self.barge_in_epoch and not self.config.tts_muted and tts_res.pcm_24k.size > 0:
                if self._playback is not None:
                    self._playback.enqueue(tts_res.pcm_24k, tts_in, epoch=task.epoch)
                else:
                    self.echo_guard.record_outbound(tts_in, tts_res.duration_s, started_at=time.monotonic())

        e2e_ms = round((time.perf_counter() - t0) * 1000.0 + p.vad_ms + p.asr_ms + p.mt_ms, 2)
        self._dir_a_e2e_ms = e2e_ms
        rec = SubtitleRecord(
            utterance_id=p.utterance_id,
            direction=Direction.DIR_A_ZH_TO_MY,
            speaker="You",
            source_text=p.zh_source,
            translated_text=p.my_translated,
            back_translation=p.back_translation,
            timestamp=time.time(),
            e2e_ms=e2e_ms,
            src_lang=p.src_lang or self.local_lang,
            tgt_lang=p.tgt_lang or self.remote_lang,
        )
        self._record_subtitle(rec)
        cb_u = self.on_utterance
        if cb_u is not None:
            try:
                cb_u(
                    UtteranceEvent(
                        utterance_id=p.utterance_id,
                        direction=Direction.DIR_A_ZH_TO_MY,
                        src_text=p.zh_source,
                        tgt_text=p.my_translated,
                        back_translation=p.back_translation,
                        en_pivot=p.en_pivot,
                        tts_input_text=tts_in,
                        glossary_hits=list(p.glossary_hits),
                        vad_ms=p.vad_ms,
                        asr_ms=p.asr_ms,
                        mt_ms=p.mt_ms,
                        tts_ms=tts_ms,
                        e2e_ms=e2e_ms,
                        status="approved",
                        src_lang=p.src_lang or self.local_lang,
                        tgt_lang=p.tgt_lang or self.remote_lang,
                    )
                )
            except Exception:
                pass

    def _clear_peer_pending(self) -> None:
        """Cancel any pending Direction B clause-flush timer and clear carried-over text."""
        with self._peer_pending_lock:
            timer = self._peer_pending_timer
            self._peer_pending_timer = None
            self._peer_pending_gen += 1
            self._peer_pending_a = ""
            self._peer_pending_b = ""
            self._peer_pending_ts = 0.0
            self._peer_pending_hops = 0
            self._peer_pending_lang = ""
            self._peer_pending_tgt_lang = ""
            self._peer_pending_degraded = False
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _arm_peer_pending_timer_locked(self, gen: int, run_seq: int) -> None:
        old = self._peer_pending_timer
        self._peer_pending_timer = None
        if old is not None:
            try:
                old.cancel()
            except Exception:
                pass
        delay_s = max(0.05, float(self._peer_pending_flush_s))
        timer = threading.Timer(delay_s, self._on_peer_pending_timeout, args=(gen, run_seq))
        timer.daemon = True
        self._peer_pending_timer = timer
        timer.start()

    def _on_peer_pending_timeout(self, expected_gen: int, expected_run_seq: int) -> None:
        with self._peer_pending_lock:
            if expected_gen != self._peer_pending_gen or (not self._peer_pending_a and not self._peer_pending_b):
                return
            self._peer_pending_timer = None

        with self._lock:
            has_workers = bool(self._workers)
            is_running = self._running
            cur_seq = self._run_seq

        if not is_running or self.config.loopback_muted:
            self._clear_peer_pending()
            return
        if has_workers and expected_run_seq != cur_seq:
            return

        if has_workers:
            flush_task = _DirBFlushTask(
                flush_gen=expected_gen,
                run_seq=cur_seq,
                created_ts=time.perf_counter(),
            )
            self._begin_job()
            try:
                self._dir_b_queue.put_nowait(flush_task)
            except queue.Full:
                self._end_job()
                self._flush_peer_pending(expected_gen=expected_gen)
        else:
            self._flush_peer_pending(expected_gen=expected_gen)

    def _flush_peer_pending(self, *, expected_gen: int | None = None) -> bool:
        """Translate and emit any held Direction B dangling clause after timeout."""
        with self._peer_pending_lock:
            if expected_gen is not None and expected_gen != self._peer_pending_gen:
                return False
            pend_a = self._peer_pending_a
            pend_b = self._peer_pending_b
            src_lang = self._peer_pending_lang or self.remote_lang
            tgt_lang = self._peer_pending_tgt_lang or self.local_lang
            pend_degraded = self._peer_pending_degraded
            if not pend_a and not pend_b:
                return False
            timer = self._peer_pending_timer
            self._peer_pending_timer = None
            self._peer_pending_gen += 1
            self._peer_pending_a = ""
            self._peer_pending_b = ""
            self._peer_pending_ts = 0.0
            self._peer_pending_hops = 0
            self._peer_pending_lang = ""
            self._peer_pending_tgt_lang = ""
            self._peer_pending_degraded = False
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

        if not self._running or self._translator is None or self.config.loopback_muted:
            return False
        if src_lang != self.remote_lang:
            return False

        self._emit_diagnostic(
            "clause_flush",
            f"Auto-flushed pending {src_lang} dangling clause after {self._peer_pending_flush_s:.1f}s timeout.",
        )
        self._translate_and_emit_peer(
            utterance_id=self._next_utterance_id(),
            text_a=pend_a,
            text_b=pend_b,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            vad_ms=0.0,
            asr_ms=0.0,
            duration_ms=0.0,
            created_ts=time.perf_counter(),
            was_forced_or_carried=True,
            degraded_fallback=pend_degraded,
        )
        return True

    def _clear_refine_group(self) -> None:
        """Cancel any pending Pass-2 context-refinement timer and clear accumulated turns."""
        with self._refine_lock:
            timer = self._refine_timer
            self._refine_timer = None
            self._refine_gen += 1
            self._refine_group.clear()
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

    def _arm_refine_timer_locked(self, gen: int, run_seq: int) -> None:
        old = self._refine_timer
        self._refine_timer = None
        if old is not None:
            try:
                old.cancel()
            except Exception:
                pass
        delay_s = max(0.05, float(self._refine_pause_s))
        timer = threading.Timer(delay_s, self._on_refine_timeout, args=(gen, run_seq))
        timer.daemon = True
        self._refine_timer = timer
        timer.start()

    def _dispatch_refine_task(self, gen: int, run_seq: int) -> None:
        with self._lock:
            has_workers = bool(self._workers)
            is_running = self._running
            cur_seq = self._run_seq
        if not is_running or self.config.loopback_muted or not self.config.effective_context_refine_enabled():
            self._clear_refine_group()
            return
        if has_workers and run_seq != cur_seq:
            return
        if has_workers:
            # STRICT Pass-1 Priority: skip/defer if live audio tasks are already waiting in queue
            if not self._dir_b_queue.empty():
                return
            refine_task = _DirBRefineTask(
                refine_gen=gen,
                run_seq=cur_seq,
                created_ts=time.perf_counter(),
            )
            self._begin_job()
            try:
                self._dir_b_queue.put_nowait(refine_task)
            except queue.Full:
                self._end_job()
        else:
            self._run_context_refine(expected_gen=gen)

    def _on_refine_timeout(self, expected_gen: int, expected_run_seq: int) -> None:
        with self._refine_lock:
            if expected_gen != self._refine_gen or len(self._refine_group) < 2:
                return
            self._refine_timer = None
        self._dispatch_refine_task(expected_gen, expected_run_seq)

    def _record_turn_for_refine(self, turn: _RefineTurn) -> None:
        """Smart Merge Gate: accumulate eligible peer turns and arm idle-queue Pass-2 refinement."""
        if not self.config.effective_context_refine_enabled():
            return
        if self._translator is None or not hasattr(self._translator, "translate_context_refine"):
            return

        turn_src_len = len(turn.text_a or turn.text_b)
        turn_complete = has_terminal_punctuation(turn.pass1_text, lang=turn.tgt_lang)
        # Rule 1: NEVER merge an already-long complete turn
        is_long_complete_turn = (
            (turn.duration_ms >= 6500.0 or turn_src_len >= 95)
            and turn_complete
            and not turn.was_forced_or_carried
            and not turn.is_sliding_tail
        )

        trigger_gen: int | None = None
        trigger_seq: int = self._run_seq
        with self._refine_lock:
            old_timer = self._refine_timer
            self._refine_timer = None
            if old_timer is not None:
                try:
                    old_timer.cancel()
                except Exception:
                    pass

            if is_long_complete_turn:
                self._refine_group.clear()
                self._refine_gen += 1
                return

            if self._refine_group:
                prev = self._refine_group[-1]
                same_pair = prev.src_lang == turn.src_lang and prev.tgt_lang == turn.tgt_lang
                prev_complete = has_terminal_punctuation(prev.pass1_text, lang=prev.tgt_lang)
                est_gap_s = max(0.0, (turn.created_ts - prev.created_ts) - (turn.duration_ms / 1000.0))
                prev_short = (prev.duration_ms <= 3500.0) or (len(prev.pass1_text.strip()) <= 18)
                turn_short = (turn.duration_ms <= 3500.0) or (len(turn.pass1_text.strip()) <= 18)
                forced_pair = bool(turn.was_forced_or_carried or prev.was_forced_or_carried)

                # Rule 2: NEVER merge two medium/long complete turns that weren't forced/carried
                both_medium_long_complete = (
                    prev_complete
                    and turn_complete
                    and not forced_pair
                    and not prev.is_sliding_tail
                    and not prev_short
                    and not turn_short
                )
                # Rule 3: Merge ONLY on sliding tail (within hops), unfinished prev, forced/carried, or tight-gap short
                if prev.is_sliding_tail and prev.refine_hops >= self._refine_max_hops:
                    wants_merge = False
                else:
                    wants_merge = (
                        prev.is_sliding_tail
                        or (not prev_complete)
                        or forced_pair
                        or (est_gap_s <= self._refine_max_gap_s and (prev_short or turn_short))
                    )
                proj_audio_s = (
                    sum(t.duration_ms for t in self._refine_group) + turn.duration_ms
                ) / 1000.0
                proj_chars = sum(len(t.text_a or t.text_b) for t in self._refine_group) + turn_src_len
                within_caps = (
                    len(self._refine_group) < self._refine_max_turns
                    and proj_audio_s <= self._refine_max_audio_s
                    and proj_chars <= self._refine_max_chars
                )
                if not (same_pair and wants_merge and not both_medium_long_complete and within_caps):
                    self._refine_group.clear()

            self._refine_group.append(turn)
            self._refine_gen += 1
            cur_gen = self._refine_gen

            if len(self._refine_group) >= self._refine_max_turns:
                trigger_gen = cur_gen
            elif len(self._refine_group) >= 2:
                self._arm_refine_timer_locked(cur_gen, trigger_seq)

        if trigger_gen is not None:
            self._dispatch_refine_task(trigger_gen, trigger_seq)

    def _run_context_refine(self, *, expected_gen: int | None = None) -> bool:
        """Execute Pass-2 Commit-and-Tail context refinement when idle and atomically update subtitles."""
        with self._refine_lock:
            if expected_gen is not None and expected_gen != self._refine_gen:
                return False
            if len(self._refine_group) < 2:
                return False
            group = list(self._refine_group)
            self._refine_group.clear()
            timer = self._refine_timer
            self._refine_timer = None
            self._refine_gen += 1
        if timer is not None:
            try:
                timer.cancel()
            except Exception:
                pass

        if (
            not self._running
            or self._translator is None
            or self.config.loopback_muted
            or not self.config.effective_context_refine_enabled()
            or not hasattr(self._translator, "translate_context_refine")
        ):
            return False

        src_lang = group[0].src_lang
        tgt_lang = group[0].tgt_lang
        if src_lang != self.remote_lang:
            return False

        src_pack = self._get_pack_safe(src_lang)
        mt_rules = src_pack.mt_rules if src_pack is not None else None
        group_a = [t.text_a for t in group]
        group_b = [t.text_b for t in group if t.text_b]
        pass1_outputs = [t.pass1_text for t in group]
        any_degraded = any(t.degraded_fallback for t in group)
        locked_ctx = group[0].locked_prev_context
        next_hops = max(t.refine_hops for t in group) + 1

        try:
            res, accepted, reason = self._translator.translate_context_refine(
                group_a,
                group_b,
                pass1_outputs,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                glossary=self.glossary,
                mt_rules=mt_rules,
                noisy_asr_repair=any_degraded,
                locked_prev_context=locked_ctx,
            )
        except TypeError:
            try:
                res, accepted, reason = self._translator.translate_context_refine(
                    group_a,
                    group_b,
                    pass1_outputs,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                    mt_rules=mt_rules,
                )
            except TypeError:
                res, accepted, reason = self._translator.translate_context_refine(
                    group_a,
                    group_b,
                    pass1_outputs,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                )
        except Exception as exc:
            self._emit_diagnostic("context_refine_skip", f"Pass-2 context refine error ({exc}); kept Pass-1.")
            return False

        if not accepted or res is None:
            self._emit_diagnostic("context_refine_skip", f"Pass-2 context refine rejected ({reason}); kept Pass-1.")
            return False

        refined_tgt = str(getattr(res, "tgt_text", "") or "").strip()
        if not refined_tgt or not any(ch.isalnum() for ch in refined_tgt):
            return False

        committed_parts, tail_part = plan_smart_resplit(refined_tgt, lang=tgt_lang)
        emitted_texts = [*committed_parts, *([tail_part] if tail_part else [])]
        if not emitted_texts:
            return False

        p1_stripped = [p.strip() for p in pass1_outputs]
        joined_p1_tight = "".join(p1_stripped)
        joined_p1_spaced = " ".join(p1_stripped)
        if emitted_texts == p1_stripped:
            return False
        if (
            len(emitted_texts) == 1
            and refined_tgt in (joined_p1_tight, joined_p1_spaced)
            and all(has_terminal_punctuation(p, lang=tgt_lang) for p in p1_stripped)
        ):
            return False

        # Re-check session is still running in the same language after MT finished
        if not self._running or self.config.loopback_muted or src_lang != self.remote_lang:
            return False

        def _join_src(parts: list[str]) -> str:
            out = ""
            for p in parts:
                s = (p or "").strip()
                if not s:
                    continue
                if not out:
                    out = s
                elif src_pack is not None and hasattr(src_pack, "join_carried_text"):
                    out = src_pack.join_carried_text(out, s)
                else:
                    out = f"{out} {s}".strip()
            return out

        old_ids = tuple(t.utterance_id for t in group if t.utterance_id)
        merged_src = _join_src([t.src_display for t in group])
        merged_a = _join_src(group_a)
        merged_b = _join_src(group_b) if group_b else ""
        total_dur_ms = sum(t.duration_ms for t in group)
        mt_ms = float(getattr(res, "latency_ms", 0.0))
        glossary_hits = list(getattr(res, "glossary_hits", []))

        src_parts = split_source_proportionally(merged_src, emitted_texts, src_lang)
        a_parts = split_source_proportionally(merged_a, emitted_texts, src_lang)
        b_parts = split_source_proportionally(merged_b, emitted_texts, src_lang) if merged_b else [""] * len(emitted_texts)
        weights = [max(1, len(t)) for t in emitted_texts]
        total_w = float(sum(weights))
        dur_parts = [round(total_dur_ms * (w / total_w), 2) for w in weights]

        prev_card_id = ""
        emitted_ids: list[str] = []
        base_ts = group[0].timestamp
        for idx, card_tgt in enumerate(emitted_texts):
            card_id = self._next_utterance_id()
            card_replaces = old_ids if idx == 0 else ()
            card_insert_after = "" if idx == 0 else prev_card_id
            card_src = src_parts[idx] if idx < len(src_parts) else merged_src
            card_dur = dur_parts[idx]
            card_rec = _build_subtitle_record(
                utterance_id=card_id,
                direction=Direction.DIR_B_MY_TO_ZH,
                speaker="Caller",
                source_text=card_src,
                translated_text=card_tgt,
                timestamp=base_ts + (idx * 0.001),
                duration_ms=card_dur,
                e2e_ms=mt_ms if idx == 0 else 0.0,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                replaces_ids=card_replaces,
                is_refined=True,
                insert_after_id=card_insert_after,
            )
            self._record_subtitle(card_rec)

            cb_u = self.on_utterance
            if cb_u is not None:
                try:
                    cb_u(
                        _build_utterance_event(
                            utterance_id=card_id,
                            direction=Direction.DIR_B_MY_TO_ZH,
                            src_text=card_src,
                            tgt_text=card_tgt,
                            glossary_hits=list(glossary_hits) if idx == 0 else [],
                            vad_ms=0.0,
                            asr_ms=0.0,
                            mt_ms=mt_ms if idx == 0 else 0.0,
                            e2e_ms=mt_ms if idx == 0 else 0.0,
                            status="refined",
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                            replaces_ids=card_replaces,
                            is_refined=True,
                            insert_after_id=card_insert_after,
                        )
                    )
                except Exception:
                    pass
            prev_card_id = card_id
            emitted_ids.append(card_id)

        # Commit-and-Tail: all committed_parts are permanently locked; ONLY tail_part slides forward (within hops)
        if tail_part and next_hops <= self._refine_max_hops:
            tail_locked_ctx = committed_parts[-1] if committed_parts else locked_ctx
            tail_turn = _RefineTurn(
                utterance_id=emitted_ids[-1],
                text_a=a_parts[-1] if a_parts else merged_a,
                text_b=b_parts[-1] if b_parts else "",
                pass1_text=tail_part,
                src_display=src_parts[-1] if src_parts else merged_src,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                duration_ms=dur_parts[-1],
                timestamp=group[-1].timestamp,
                created_ts=group[-1].created_ts,
                was_forced_or_carried=False,
                degraded_fallback=any_degraded,
                is_sliding_tail=True,
                refine_hops=next_hops,
                locked_prev_context=tail_locked_ctx,
            )
            retrigger_gen: int | None = None
            retrigger_seq = self._run_seq
            with self._refine_lock:
                if not self._refine_group:
                    self._refine_group.append(tail_turn)
                    self._refine_gen += 1
                elif (
                    len(self._refine_group) < self._refine_max_turns
                    and self._refine_group[0].src_lang == src_lang
                    and self._refine_group[0].tgt_lang == tgt_lang
                ):
                    proj_audio_s = (tail_turn.duration_ms + sum(t.duration_ms for t in self._refine_group)) / 1000.0
                    proj_chars = len(tail_turn.text_a or tail_turn.text_b) + sum(
                        len(t.text_a or t.text_b) for t in self._refine_group
                    )
                    if proj_audio_s <= self._refine_max_audio_s and proj_chars <= self._refine_max_chars:
                        self._refine_group.insert(0, tail_turn)
                        self._refine_gen += 1
                        if len(self._refine_group) >= self._refine_max_turns:
                            retrigger_gen = self._refine_gen
                        else:
                            self._arm_refine_timer_locked(self._refine_gen, retrigger_seq)
            if retrigger_gen is not None:
                self._dispatch_refine_task(retrigger_gen, retrigger_seq)

        self._emit_diagnostic(
            "context_refine",
            f"Pass-2 commit-and-tail refined {len(old_ids)} turns -> {len(emitted_ids)} card(s) "
            f"(committed={len(committed_parts)}, tail={bool(tail_part)}, hops={next_hops}, {mt_ms:.0f}ms).",
        )
        return True

    def _translate_and_emit_peer(
        self,
        *,
        utterance_id: str,
        text_a: str,
        text_b: str,
        src_lang: str,
        tgt_lang: str,
        vad_ms: float,
        asr_ms: float,
        duration_ms: float,
        created_ts: float,
        was_forced_or_carried: bool = False,
        degraded_fallback: bool = False,
    ) -> None:
        if not self._running or self._translator is None:
            return
        src_pack = self._get_pack_safe(src_lang)
        clean_a = (text_a or "").strip()
        clean_b = (text_b or "").strip()
        src_display = clean_a or clean_b
        if not src_display:
            return

        if (
            self._peer_asr_secondary is not None
            and clean_a
            and clean_b
            and hasattr(self._translator, "translate_dual_asr")
        ):
            mt_rules = src_pack.mt_rules if src_pack is not None else None
            try:
                dual_res = self._translator.translate_dual_asr(
                    clean_a,
                    clean_b,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                    mt_rules=mt_rules,
                )
            except TypeError:
                dual_res = self._translator.translate_dual_asr(
                    clean_a,
                    clean_b,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    glossary=self.glossary,
                )
            tgt_text = dual_res.tgt_text
            glossary_hits = list(getattr(dual_res, "glossary_hits", []))
            mt_ms = float(getattr(dual_res, "latency_ms", 0.0))
            src_final = getattr(dual_res, "src_text", clean_a) or clean_a
        else:
            effective_src = clean_a if clean_a else clean_b
            use_repair = bool(degraded_fallback and clean_a and not clean_b)
            tgt_text, _en_pivot, glossary_hits, mt_ms, src_final = self._run_translate(
                effective_src,
                src_lang,
                tgt_lang,
                noisy_asr_repair=use_repair,
            )
        if not any(ch.isalnum() for ch in tgt_text):
            return
        e2e_ms = round((time.perf_counter() - created_ts) * 1000.0, 2)
        self._dir_b_e2e_ms = e2e_ms

        full_src = src_final or src_display
        if len(tgt_text) > 48:
            p1_committed, p1_tail = split_overlong_pass1(tgt_text, lang=tgt_lang)
            p1_parts = [*p1_committed, *([p1_tail] if p1_tail else [])]
        else:
            p1_committed, p1_tail = [tgt_text], ""
            p1_parts = [tgt_text]
        if not p1_parts:
            p1_parts = [tgt_text]
            p1_tail = ""

        now_ts = time.time()
        if len(p1_parts) == 1:
            rec = _build_subtitle_record(
                utterance_id=utterance_id,
                direction=Direction.DIR_B_MY_TO_ZH,
                speaker="Caller",
                source_text=full_src,
                translated_text=tgt_text,
                timestamp=now_ts,
                duration_ms=duration_ms,
                e2e_ms=e2e_ms,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
            )
            self._record_subtitle(rec)

            cb_u = self.on_utterance
            if cb_u is not None:
                try:
                    cb_u(
                        _build_utterance_event(
                            utterance_id=utterance_id,
                            direction=Direction.DIR_B_MY_TO_ZH,
                            src_text=full_src,
                            tgt_text=tgt_text,
                            glossary_hits=list(glossary_hits),
                            vad_ms=vad_ms,
                            asr_ms=asr_ms,
                            mt_ms=mt_ms,
                            e2e_ms=e2e_ms,
                            status="completed",
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                        )
                    )
                except Exception:
                    pass

            self._record_turn_for_refine(
                _RefineTurn(
                    utterance_id=utterance_id,
                    text_a=clean_a,
                    text_b=clean_b,
                    pass1_text=tgt_text,
                    src_display=full_src,
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    duration_ms=duration_ms,
                    timestamp=rec.timestamp,
                    created_ts=created_ts,
                    was_forced_or_carried=was_forced_or_carried,
                    degraded_fallback=degraded_fallback,
                )
            )
            return

        # Overlong Pass-1 auto-resplit (>48 chars, >=2 sentences or sentence+tail): 0ms clean card split
        src_parts = split_source_proportionally(full_src, p1_parts, src_lang)
        a_parts = split_source_proportionally(clean_a, p1_parts, src_lang) if clean_a else [""] * len(p1_parts)
        b_parts = split_source_proportionally(clean_b, p1_parts, src_lang) if clean_b else [""] * len(p1_parts)
        weights = [max(1, len(p)) for p in p1_parts]
        total_w = float(sum(weights))
        dur_parts = [round(duration_ms * (w / total_w), 2) for w in weights]

        prev_id = ""
        emitted_ids: list[str] = []
        for idx, part_tgt in enumerate(p1_parts):
            part_id = utterance_id if idx == 0 else self._next_utterance_id()
            part_insert_after = "" if idx == 0 else prev_id
            part_src = src_parts[idx] if idx < len(src_parts) else full_src
            part_dur = dur_parts[idx]
            rec = _build_subtitle_record(
                utterance_id=part_id,
                direction=Direction.DIR_B_MY_TO_ZH,
                speaker="Caller",
                source_text=part_src,
                translated_text=part_tgt,
                timestamp=now_ts + (idx * 0.001),
                duration_ms=part_dur,
                e2e_ms=e2e_ms if idx == 0 else 0.0,
                src_lang=src_lang,
                tgt_lang=tgt_lang,
                insert_after_id=part_insert_after,
            )
            self._record_subtitle(rec)

            cb_u = self.on_utterance
            if cb_u is not None:
                try:
                    cb_u(
                        _build_utterance_event(
                            utterance_id=part_id,
                            direction=Direction.DIR_B_MY_TO_ZH,
                            src_text=part_src,
                            tgt_text=part_tgt,
                            glossary_hits=list(glossary_hits) if idx == 0 else [],
                            vad_ms=vad_ms if idx == 0 else 0.0,
                            asr_ms=asr_ms if idx == 0 else 0.0,
                            mt_ms=mt_ms if idx == 0 else 0.0,
                            e2e_ms=e2e_ms if idx == 0 else 0.0,
                            status="completed",
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                            insert_after_id=part_insert_after,
                        )
                    )
                except Exception:
                    pass
            prev_id = part_id
            emitted_ids.append(part_id)

        # Lock all preceding split cards; ONLY register the final card for Pass-2 if unfinished or short
        final_tgt = p1_parts[-1]
        final_is_eligible = bool(p1_tail) or (not has_terminal_punctuation(final_tgt, lang=tgt_lang)) or (len(final_tgt) <= 18)
        if final_is_eligible:
            self._record_turn_for_refine(
                _RefineTurn(
                    utterance_id=emitted_ids[-1],
                    text_a=a_parts[-1],
                    text_b=b_parts[-1],
                    pass1_text=final_tgt,
                    src_display=src_parts[-1],
                    src_lang=src_lang,
                    tgt_lang=tgt_lang,
                    duration_ms=dur_parts[-1],
                    timestamp=now_ts + ((len(p1_parts) - 1) * 0.001),
                    created_ts=created_ts,
                    was_forced_or_carried=was_forced_or_carried,
                    degraded_fallback=degraded_fallback,
                    is_sliding_tail=bool(p1_tail),
                    locked_prev_context=p1_parts[-2],
                )
            )
        else:
            # All split cards are complete & committed -> clear any stale pending refine group
            with self._refine_lock:
                self._refine_group.clear()
                self._refine_gen += 1

    def _dir_b_worker(self) -> None:
        while self._running:
            try:
                task = self._dir_b_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if task is None:
                break
            try:
                if isinstance(task, _DirBFlushTask):
                    if task.run_seq == self._run_seq:
                        self._flush_peer_pending(expected_gen=task.flush_gen)
                elif isinstance(task, _DirBRefineTask):
                    # STRICT Pass-1 Priority: never delay an incoming live audio task behind Pass-2
                    if task.run_seq == self._run_seq and self._dir_b_queue.empty():
                        self._run_context_refine(expected_gen=task.refine_gen)
                else:
                    self._process_dir_b_task(task)
            except Exception as exc:
                self._emit_error(f"Direction B error: {exc}", exc)
            finally:
                self._end_job()

    def _process_dir_b_task(self, task: _DirBTask) -> None:
        if not self._running or self._myanmar_asr is None or self._translator is None:
            return

        src_lang = self.remote_lang
        tgt_lang = self.local_lang
        src_pack = self._get_pack_safe(src_lang)
        peer_pcm = gentle_low_rms_gain(task.segment.pcm_16k)

        if self._peer_asr_secondary is not None:
            raw_for_mt, disp_a, disp_b, asr_ms = self._run_dual_asr_peer(peer_pcm, src_lang)
            cur_degraded = bool(self._last_peer_asr_degraded)
            src_display = disp_a or disp_b
        else:
            raw_for_mt, src_display, asr_ms = self._run_asr(self._myanmar_asr, peer_pcm, src_lang)
            disp_a, disp_b = src_display, ""
            cur_degraded = False

        if not src_display:
            return

        is_echo, score, matched = self.echo_guard.is_echo(src_display)
        if is_echo:
            self._echo_dropped_count += 1
            self._emit_diagnostic(
                "echo_dropped",
                f"EchoGuard dropped Dir B echo (score={score:.1f}, matched='{matched}'): '{src_display}'",
            )
            cb_u = self.on_utterance
            if cb_u is not None:
                try:
                    cb_u(
                        UtteranceEvent(
                            utterance_id=task.utterance_id,
                            direction=Direction.DIR_B_MY_TO_ZH,
                            src_text=src_display,
                            tgt_text="",
                            vad_ms=task.vad_ms,
                            asr_ms=asr_ms,
                            is_echo_dropped=True,
                            status="echo_dropped",
                            src_lang=src_lang,
                            tgt_lang=tgt_lang,
                        )
                    )
                except Exception:
                    pass
            return

        # 1. Atomically pop any pending dangling tail for the SAME remote language & disarm old timer
        with self._peer_pending_lock:
            old_timer = self._peer_pending_timer
            self._peer_pending_timer = None
            self._peer_pending_gen += 1
            if self._peer_pending_lang == src_lang:
                prev_a = self._peer_pending_a
                prev_b = self._peer_pending_b
                prev_hops = self._peer_pending_hops
                prev_degraded = self._peer_pending_degraded
            else:
                prev_a = ""
                prev_b = ""
                prev_hops = 0
                prev_degraded = False
            self._peer_pending_a = ""
            self._peer_pending_b = ""
            self._peer_pending_ts = 0.0
            self._peer_pending_hops = 0
            self._peer_pending_lang = ""
            self._peer_pending_tgt_lang = ""
            self._peer_pending_degraded = False
        if old_timer is not None:
            try:
                old_timer.cancel()
            except Exception:
                pass

        # 2. Merge carried-over dangling prefix with current segment using language-isolated joiner
        cur_a = (raw_for_mt or disp_a).strip()
        cur_b = (disp_b or "").strip()

        def _join_carried(prefix: str, nxt: str) -> str:
            if not prefix:
                return nxt
            if not nxt:
                return prefix
            if src_pack is not None and hasattr(src_pack, "join_carried_text"):
                return src_pack.join_carried_text(prefix, nxt)
            return f"{prefix} {nxt}".strip()

        merged_a = _join_carried(prev_a, cur_a)
        merged_b = _join_carried(prev_b, cur_b) if (prev_b or cur_b) else ""
        merged_degraded = bool((cur_degraded or prev_degraded) and not merged_b)

        # 3. Apply strictly per-language complete-vs-dangling clause boundary split
        if src_pack is not None and hasattr(src_pack, "split_dual_complete_and_dangling"):
            (comp_a, comp_b), (tail_a, tail_b) = src_pack.split_dual_complete_and_dangling(merged_a, merged_b)
        else:
            (comp_a, comp_b), (tail_a, tail_b) = (merged_a, merged_b), ("", "")

        has_comp = bool(comp_a or comp_b)
        has_tail = bool(tail_a or tail_b)
        tail_len = max(len(tail_a), len(tail_b))

        if has_tail:
            if not has_comp:
                next_hops = prev_hops + 1
                if next_hops < self._peer_pending_max_hops and tail_len <= self._peer_pending_max_chars:
                    with self._peer_pending_lock:
                        self._peer_pending_gen += 1
                        gen = self._peer_pending_gen
                        self._peer_pending_a = tail_a
                        self._peer_pending_b = tail_b
                        self._peer_pending_ts = time.monotonic()
                        self._peer_pending_hops = next_hops
                        self._peer_pending_lang = src_lang
                        self._peer_pending_tgt_lang = tgt_lang
                        self._peer_pending_degraded = merged_degraded
                        self._arm_peer_pending_timer_locked(gen, self._run_seq)
                    self._emit_diagnostic(
                        "clause_hold",
                        f"Holding dangling {src_lang} clause (hop {next_hops}): '{tail_a or tail_b}'",
                    )
                    return
                # Carry-over cap reached -> force-emit full merged text immediately
                comp_a, comp_b = merged_a, merged_b
                tail_a = tail_b = ""
            elif tail_len <= self._peer_pending_max_chars:
                with self._peer_pending_lock:
                    self._peer_pending_gen += 1
                    gen = self._peer_pending_gen
                    self._peer_pending_a = tail_a
                    self._peer_pending_b = tail_b
                    self._peer_pending_ts = time.monotonic()
                    self._peer_pending_hops = 1
                    self._peer_pending_lang = src_lang
                    self._peer_pending_tgt_lang = tgt_lang
                    self._peer_pending_degraded = merged_degraded
                    self._arm_peer_pending_timer_locked(gen, self._run_seq)
                self._emit_diagnostic(
                    "clause_split",
                    f"Split {src_lang} clause: emit='{comp_a or comp_b}' | carry='{tail_a or tail_b}'",
                )
            else:
                # Dangling tail exceeds max carry length -> emit entire merged utterance
                comp_a, comp_b = merged_a, merged_b

        self._translate_and_emit_peer(
            utterance_id=task.utterance_id,
            text_a=comp_a,
            text_b=comp_b,
            src_lang=src_lang,
            tgt_lang=tgt_lang,
            vad_ms=task.vad_ms,
            asr_ms=asr_ms,
            duration_ms=task.segment.duration_ms,
            created_ts=task.created_ts,
            was_forced_or_carried=bool(prev_a or prev_b or has_tail),
            degraded_fallback=merged_degraded,
        )

    # ------------------------------------------------------------------
    # Telemetry
    # ------------------------------------------------------------------

    def get_telemetry_snapshot(self, *, refresh_vram: bool = False) -> TelemetrySnapshot:
        now = time.monotonic()
        if refresh_vram or (now - self._last_vram_ts) >= 2.0:
            self._last_vram = query_gpu_vram_mib()
            self._last_gpu_info = probe_gpu_vram(force_refresh=refresh_vram)
            self._last_vram_ts = now
        total_mib, used_mib, proc_mib = self._last_vram
        gpu_info = self._last_gpu_info
        if gpu_info is not None and total_mib <= 0 and gpu_info.total_mib > 0:
            total_mib = gpu_info.total_mib
            used_mib = gpu_info.used_mib

        with self._lock:
            pending_cnt = len(self._pending)
        queued = self._playback.queued_count if self._playback is not None else 0
        active_qt = (
            self._execution_plan.selected_tier
            if self._execution_plan is not None
            else (self._loaded_quality_tier or self.config.quality_tier)
        )
        return TelemetrySnapshot(
            state=self._state,
            tier=self.config.model_tier,
            gpu_total_mib=total_mib,
            gpu_used_mib=used_mib,
            gpu_process_mib=proc_mib,
            dir_a_e2e_ms=self._dir_a_e2e_ms,
            dir_b_e2e_ms=self._dir_b_e2e_ms,
            mic_rms=self._mic_rms,
            loopback_rms=self._loopback_rms,
            mic_in_speech=bool(self._vad_a.in_speech) if self._vad_a is not None else False,
            loopback_in_speech=bool(self._vad_b.in_speech) if self._vad_b is not None else False,
            playback_queued=queued,
            pending_confirmations=pending_cnt,
            echo_dropped_count=self._echo_dropped_count,
            message=self._state_message,
            timestamp=time.time(),
            usage_scenario=self.usage_scenario,
            quality_tier=active_qt,
            gpu_name=gpu_info.gpu_name if gpu_info is not None else "",
            gpu_free_mib=gpu_info.free_mib if gpu_info is not None else -1,
            gpu_safe_budget_mib=gpu_info.safe_budget_mib if gpu_info is not None else -1,
        )

    def _telemetry_loop(self) -> None:
        while not self._telemetry_stop.wait(timeout=0.25):
            if not self._running:
                break
            cb = self.on_telemetry
            if cb is not None:
                try:
                    cb(self.get_telemetry_snapshot())
                except Exception:
                    pass
