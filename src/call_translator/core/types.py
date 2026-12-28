"""Shared contracts, enums, and dataclasses across all CallTranslator layers."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Optional

import numpy as np


class ModelTier(StrEnum):
    FLAGSHIP = "flagship"
    LOW_VRAM = "low_vram"
    CPU_FALLBACK = "cpu_fallback"


class QualityTier(StrEnum):
    """VRAM-aware execution quality tiers for per-language scenario recipes."""

    ULTRA = "ultra"
    BALANCED = "balanced"
    LITE = "lite"


QUALITY_TIER_LABELS_ZH: dict[QualityTier, tuple[str, str]] = {
    QualityTier.ULTRA: ("旗舰极准", "优先使用最高精度组合（支持双路 ASR 融合与 7B 翻译模型）"),
    QualityTier.BALANCED: ("均衡推荐", "在精度与显存/速度间取得最佳平衡，适合主流 6~8GB 显卡"),
    QualityTier.LITE: ("省显存轻快", "最低显存占用与最快响应，低显存显卡或纯 CPU 也可稳定运行"),
}


class UsageScenario(StrEnum):
    """Three fixed user-facing translation scenarios."""

    BIDIRECTIONAL = "bidirectional"
    LISTEN_ONLY = "listen_only"
    SPEAK_ONLY = "speak_only"


USAGE_SCENARIO_LABELS_ZH: dict[UsageScenario, tuple[str, str]] = {
    UsageScenario.BIDIRECTIONAL: (
        "双向通话",
        "听对方说外语译为中文 + 我说中文译为外语并发音给对方",
    ),
    UsageScenario.LISTEN_ONLY: (
        "仅译对方",
        "只听对方外语实时译为中文，不加载己方语音识别与发音模型，省显存更精准",
    ),
    UsageScenario.SPEAK_ONLY: (
        "仅译我说的话",
        "只听我麦克风说中文译为外语并发音给对方，不加载对方识别模型、不捕获扬声器",
    ),
}


class SessionMode(StrEnum):
    """Backward-compatible session mode enum mirroring UsageScenario."""

    BIDIRECTIONAL = "bidirectional"
    LISTEN_ONLY = "listen_only"
    SPEAK_ONLY = "speak_only"


def normalize_usage_scenario(value: UsageScenario | SessionMode | str | None) -> UsageScenario:
    """Coerce a UsageScenario, legacy SessionMode, or raw string into UsageScenario."""
    if isinstance(value, UsageScenario):
        return value
    if isinstance(value, SessionMode):
        return UsageScenario(value.value)
    raw = str(value or "").strip().lower()
    if raw in ("bidirectional", "both", "full"):
        return UsageScenario.BIDIRECTIONAL
    if raw in ("listen_only", "listen", "peer_only"):
        return UsageScenario.LISTEN_ONLY
    if raw in ("speak_only", "speak", "self_only"):
        return UsageScenario.SPEAK_ONLY
    return UsageScenario.BIDIRECTIONAL


class PipelineState(StrEnum):
    IDLE = "idle"
    LOADING = "loading"
    RUNNING = "running"
    RECOVERING = "recovering"
    ERROR = "error"


class Direction(StrEnum):
    DIR_A_ZH_TO_MY = "zh_to_my"
    DIR_B_MY_TO_ZH = "my_to_zh"


class GlossaryDirection(StrEnum):
    ZH_TO_MY = "zh->my"
    EN_TO_MY = "en->my"
    MY_TO_ZH = "my->zh"
    MY_ASR_FIX = "my->my"

    @classmethod
    def pair(cls, src_lang: str, tgt_lang: str) -> str:
        return make_glossary_direction(src_lang, tgt_lang)


def make_glossary_direction(src_lang: str, tgt_lang: str) -> str:
    """Construct a normalized '<src>-><tgt>' glossary direction key for any language pair."""
    src = (src_lang or "").strip().lower()
    tgt = (tgt_lang or "").strip().lower()
    if not src or not tgt:
        raise ValueError(f"Invalid language pair for glossary direction: {src_lang!r} -> {tgt_lang!r}")
    return f"{src}->{tgt}"


def normalize_glossary_direction(direction: GlossaryDirection | str) -> str:
    """Normalize either a GlossaryDirection enum or arbitrary '<src>-><tgt>' string."""
    raw = direction.value if isinstance(direction, GlossaryDirection) else str(direction)
    cleaned = raw.strip().lower()
    if "->" in cleaned:
        src, tgt = cleaned.split("->", 1)
        return f"{src.strip()}->{tgt.strip()}"
    return cleaned


@dataclass(slots=True)
class AudioDeviceInfo:
    """Normalized representation of a system audio input, output, or WASAPI loopback endpoint."""

    index: int
    name: str
    hostapi: str
    kind: str  # "input" | "output" | "loopback"
    max_input_channels: int = 0
    max_output_channels: int = 0
    default_sample_rate: float = 48000.0
    is_loopback: bool = False
    is_virtual_cable: bool = False
    is_default: bool = False
    endpoint_key: str = ""

    @property
    def persistent_key(self) -> tuple[str, str, str]:
        return (self.name, self.hostapi, self.kind)


@dataclass(slots=True)
class SpeechSegment:
    """Segmented speech utterance emitted by TwoStageSileroVAD."""

    pcm_16k: np.ndarray
    duration_ms: float
    peak_rms: float
    timestamp: float = field(default_factory=time.time)


@dataclass(slots=True)
class UtteranceEvent:
    """Completed or dropped utterance event for UI display and diagnostics."""

    utterance_id: str
    direction: Direction
    src_text: str
    tgt_text: str
    back_translation: str = ""
    en_pivot: str = ""
    tts_input_text: str = ""
    glossary_hits: list[str] = field(default_factory=list)
    vad_ms: float = 0.0
    asr_ms: float = 0.0
    mt_ms: float = 0.0
    tts_ms: float = 0.0
    e2e_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)
    is_echo_dropped: bool = False
    status: str = "completed"
    src_lang: str = ""
    tgt_lang: str = ""
    replaces_ids: tuple[str, ...] = ()
    is_refined: bool = False
    insert_after_id: str = ""


@dataclass(slots=True)
class PendingConfirmation:
    """Critical-scene confirmation queue item waiting for user approval/editing."""

    utterance_id: str
    epoch: int
    zh_source: str
    en_pivot: str
    my_translated: str
    tts_input_text: str
    back_translation: str
    glossary_hits: list[str] = field(default_factory=list)
    vad_ms: float = 0.0
    asr_ms: float = 0.0
    mt_ms: float = 0.0
    created_at: float = field(default_factory=time.time)
    src_lang: str = ""
    tgt_lang: str = ""


@dataclass(slots=True)
class SubtitleRecord:
    """Active-session bilingual subtitle entry (kept in memory unless user exports)."""

    utterance_id: str
    direction: Direction
    speaker: str
    source_text: str
    translated_text: str
    back_translation: str = ""
    timestamp: float = field(default_factory=time.time)
    duration_ms: float = 0.0
    e2e_ms: float = 0.0
    src_lang: str = ""
    tgt_lang: str = ""
    replaces_ids: tuple[str, ...] = ()
    is_refined: bool = False
    insert_after_id: str = ""


@dataclass(slots=True)
class TelemetrySnapshot:
    """Live system, VRAM, RMS, and latency telemetry snapshot."""

    state: PipelineState = PipelineState.IDLE
    tier: ModelTier = ModelTier.FLAGSHIP
    gpu_total_mib: int = -1
    gpu_used_mib: int = -1
    gpu_process_mib: int = -1
    gpu_budget_mib: int = 4915  # 4.8 GiB hard limit
    dir_a_e2e_ms: float = 0.0
    dir_b_e2e_ms: float = 0.0
    mic_rms: float = 0.0
    loopback_rms: float = 0.0
    mic_in_speech: bool = False
    loopback_in_speech: bool = False
    playback_queued: int = 0
    pending_confirmations: int = 0
    echo_dropped_count: int = 0
    message: str = ""
    timestamp: float = field(default_factory=time.time)
    usage_scenario: UsageScenario = UsageScenario.BIDIRECTIONAL
    quality_tier: str = ""
    gpu_name: str = ""
    gpu_free_mib: int = -1
    gpu_safe_budget_mib: int = -1


@dataclass(slots=True)
class ComplianceAuditResult:
    """Result of static + runtime zero-Chinese-dependency and loopback compliance audit."""

    ok: bool
    forbidden_packages: list[str] = field(default_factory=list)
    source_violations: list[str] = field(default_factory=list)
    stub_issues: list[str] = field(default_factory=list)
    offline_env_ready: bool = False
    portable_issues: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ModelArtifactStatus:
    """Resolution status for a single local/cached ML artifact."""

    key: str
    repo_id: str
    description: str
    required_tiers: tuple[str, ...]
    resolved_path: Optional[Path]
    source: str  # "app_models" | "bench_models" | "hf_cache" | "missing"
    is_ready: bool
    missing_files: list[str] = field(default_factory=list)
