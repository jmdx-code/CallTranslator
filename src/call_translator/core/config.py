"""Application configuration, defaults, and path helpers."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .portable import get_app_dir, get_data_dir
from .types import ModelTier, QualityTier, SessionMode, UsageScenario, normalize_usage_scenario


def get_app_root() -> Path:
    """Return the runtime application root (frozen executable dir or workspace root)."""
    return get_app_dir()


def get_user_data_dir() -> Path:
    """Return portable persistent data directory (delegates to get_data_dir; never %APPDATA%)."""
    return get_data_dir()


def get_default_config_path() -> Path:
    return get_user_data_dir() / "config.json"


def get_default_glossary_path() -> Path:
    return get_user_data_dir() / "glossary.json"


@dataclass
class AppConfig:
    """Persistent application configuration (privacy-safe defaults: subtitle history OFF)."""

    model_tier: ModelTier = ModelTier.FLAGSHIP
    session_mode: SessionMode = SessionMode.BIDIRECTIONAL
    usage_scenario: UsageScenario = UsageScenario.BIDIRECTIONAL
    quality_tier: str = "auto"  # "auto" | "ultra" | "lite"
    vad_preset: str = "auto_adaptive"  # "auto_adaptive" | "fast_video" | "slow_call"
    context_refine_enabled: bool | None = None  # None = smart default (ON in listen_only, OFF in bidirectional/speak_only)

    # Persistent audio device names (re-bound by name across PortAudio re-inits)
    mic_device_name: str = ""
    loopback_device_name: str = ""
    virtual_cable_name: str = ""
    monitor_device_name: str = ""

    # Live call controls
    local_monitor_enabled: bool = False
    local_monitor_gain: float = 0.35
    mic_muted: bool = False
    loopback_muted: bool = False
    tts_muted: bool = False
    confirm_before_speak: bool = False
    record_subtitles: bool = False  # Strictly OFF by default

    # Inference parameters
    tts_steps: int = 16
    tts_cfg_strength: float = 2.0
    tts_speed: float = 1.0
    mt_beam_size: int = 2
    back_translation_beam_size: int = 2
    chinese_asr_initial_prompt: str = (
        "以下是中缅实时通话翻译的普通话口语对话，使用简体中文。"
        "常见词汇：缅甸语、缅文、中文、译文、翻译、表格、本地、声音。"
    )
    chinese_asr_hotwords: str = "缅甸语 缅文 中文 译文 翻译 表格 本地 仰光 曼德勒"

    # Two-stage VAD parameters (16 kHz, 512 samples = 32 ms per frame)
    vad_rms_floor: float = 0.004
    vad_speech_threshold: float = 0.45
    vad_neg_threshold: float = 0.30
    vad_preroll_frames: int = 8
    vad_min_speech_ms: int = 450
    vad_hangover_silence_ms: int = 450
    vad_mic_hangover_silence_ms: int = 650
    vad_max_utterance_ms: int = 9000

    # Echo guard & overlay
    echo_window_tail_s: float = 2.0
    overlay_enabled: bool = False
    overlay_opacity: float = 0.85
    overlay_font_size: int = 15
    overlay_show_source: bool = True

    # Storage & offline isolation
    glossary_path: str = ""
    offline_only: bool = True

    # Dynamic language pair & hot-update / model repository settings
    local_lang: str = "zh"
    remote_lang: str = "my"
    update_repo: str = "jmdx-code/CallTranslator"
    update_manifest_url: str = ""
    hf_model_repo: str = "dagiaelgag/CallTranslator-Models"
    auto_check_updates: bool = False

    def __post_init__(self) -> None:
        # Keep usage_scenario and legacy session_mode synchronized regardless of which was set.
        if not isinstance(self.usage_scenario, UsageScenario):
            self.usage_scenario = normalize_usage_scenario(self.usage_scenario)
        if not isinstance(self.session_mode, SessionMode):
            self.session_mode = SessionMode(normalize_usage_scenario(self.session_mode).value)

        if self.usage_scenario.value != self.session_mode.value:
            if self.usage_scenario != UsageScenario.BIDIRECTIONAL:
                self.session_mode = SessionMode(self.usage_scenario.value)
            else:
                self.usage_scenario = UsageScenario(self.session_mode.value)

        qt = str(self.quality_tier or "auto").strip().lower()
        if qt == QualityTier.BALANCED.value:
            qt = "auto"
        elif qt not in ("auto", QualityTier.ULTRA.value, QualityTier.LITE.value):
            qt = "auto"
        self.quality_tier = qt

        vp = str(self.vad_preset or "auto_adaptive").strip().lower()
        if vp not in ("auto_adaptive", "fast_video", "slow_call"):
            vp = "auto_adaptive"
        self.vad_preset = vp

        if self.context_refine_enabled is not None:
            if isinstance(self.context_refine_enabled, str):
                raw_cr = self.context_refine_enabled.strip().lower()
                if raw_cr in ("", "none", "null", "auto"):
                    self.context_refine_enabled = None
                elif raw_cr in ("false", "0", "no", "off"):
                    self.context_refine_enabled = False
                else:
                    self.context_refine_enabled = True
            else:
                self.context_refine_enabled = bool(self.context_refine_enabled)

    @property
    def effective_scenario(self) -> UsageScenario:
        """Return canonical UsageScenario even if legacy session_mode was mutated directly."""
        if self.session_mode.value != self.usage_scenario.value:
            return UsageScenario(self.session_mode.value)
        return self.usage_scenario

    def set_scenario(self, scenario: UsageScenario | SessionMode | str) -> UsageScenario:
        """Update both usage_scenario and session_mode atomically."""
        norm = normalize_usage_scenario(scenario)
        self.usage_scenario = norm
        self.session_mode = SessionMode(norm.value)
        return norm

    def effective_context_refine_enabled(self) -> bool:
        """Return whether Pass-2 context refinement is active for the current scenario."""
        scen = self.effective_scenario
        if scen == UsageScenario.SPEAK_ONLY:
            return False
        if self.context_refine_enabled is not None:
            return bool(self.context_refine_enabled)
        return scen == UsageScenario.LISTEN_ONLY

    def effective_tts_steps(self) -> int:
        if self.model_tier == ModelTier.LOW_VRAM and self.tts_steps > 12:
            return 12
        return self.tts_steps

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["model_tier"] = self.model_tier.value
        scen = self.effective_scenario
        data["usage_scenario"] = scen.value
        data["session_mode"] = scen.value
        data["quality_tier"] = self.quality_tier
        data["vad_preset"] = self.vad_preset
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AppConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        if "model_tier" in filtered:
            try:
                filtered["model_tier"] = ModelTier(str(filtered["model_tier"]))
            except ValueError:
                filtered["model_tier"] = ModelTier.FLAGSHIP

        # Clean scenario migration priority: usage_scenario -> session_mode -> legacy listen_only bool
        if "usage_scenario" in raw and raw.get("usage_scenario") is not None:
            scen = normalize_usage_scenario(raw.get("usage_scenario"))
            filtered["usage_scenario"] = scen
            filtered["session_mode"] = SessionMode(scen.value)
        elif "session_mode" in raw and raw.get("session_mode") is not None:
            scen = normalize_usage_scenario(raw.get("session_mode"))
            filtered["usage_scenario"] = scen
            filtered["session_mode"] = SessionMode(scen.value)
        elif "listen_only" in raw:
            scen = UsageScenario.LISTEN_ONLY if bool(raw.get("listen_only")) else UsageScenario.BIDIRECTIONAL
            filtered["usage_scenario"] = scen
            filtered["session_mode"] = SessionMode(scen.value)

        cfg = cls(**filtered)
        cfg.local_monitor_gain = max(0.0, min(1.0, float(cfg.local_monitor_gain)))
        cfg.overlay_opacity = max(0.35, min(1.0, float(cfg.overlay_opacity)))
        cfg.overlay_font_size = max(11, min(26, int(cfg.overlay_font_size)))
        cfg.tts_steps = max(4, min(64, int(cfg.tts_steps)))
        cfg.local_lang = str(cfg.local_lang or "zh").strip().lower() or "zh"
        cfg.remote_lang = str(cfg.remote_lang or "my").strip().lower() or "my"
        def _sanitize_repo_slug(raw_val: str, default: str) -> str:
            slug = str(raw_val or default).strip()
            if (
                not slug
                or "\\" in slug
                or ".." in slug
                or not re.match(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", slug)
            ):
                return default
            owner, repo = slug.split("/", 1)
            if owner in (".", "..") or repo in (".", ".."):
                return default
            return slug

        cfg.update_repo = _sanitize_repo_slug(cfg.update_repo, "jmdx-code/CallTranslator")
        cfg.update_manifest_url = str(cfg.update_manifest_url or "").strip()
        cfg.hf_model_repo = _sanitize_repo_slug(cfg.hf_model_repo, "dagiaelgag/CallTranslator-Models")
        cfg.auto_check_updates = bool(cfg.auto_check_updates)
        return cfg


def load_config(path: Path | None = None) -> AppConfig:
    target = path or get_default_config_path()
    if not target.exists():
        return AppConfig()
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return AppConfig.from_dict(raw)
    except Exception:
        pass
    return AppConfig()


def save_config(cfg: AppConfig, path: Path | None = None) -> Path:
    target = path or get_default_config_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(cfg.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return target
