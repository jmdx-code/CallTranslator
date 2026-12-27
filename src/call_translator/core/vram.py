"""GPU VRAM prober with zero-PyTorch nvidia-smi primary probe and safe Windows/CPU fallbacks."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

DEFAULT_VRAM_HEADROOM_MIB = 384
_CACHE_TTL_S = 2.0


@dataclass(frozen=True, slots=True)
class GpuVramInfo:
    """Detected GPU adapter and usable VRAM budget (in MiB)."""

    gpu_name: str
    total_mib: int
    free_mib: int
    used_mib: int
    reserved_headroom_mib: int
    safe_budget_mib: int
    has_gpu: bool
    backend: str  # "nvidia-smi" | "windows-cim" | "cpu_only"

    @property
    def total_gib(self) -> float:
        return round(self.total_mib / 1024.0, 2) if self.total_mib > 0 else 0.0

    @property
    def free_gib(self) -> float:
        return round(self.free_mib / 1024.0, 2) if self.free_mib > 0 else 0.0

    @property
    def used_gib(self) -> float:
        return round(self.used_mib / 1024.0, 2) if self.used_mib > 0 else 0.0

    @property
    def safe_budget_gib(self) -> float:
        return round(self.safe_budget_mib / 1024.0, 2) if self.safe_budget_mib > 0 else 0.0

    @property
    def summary_zh(self) -> str:
        if not self.has_gpu or self.total_mib <= 0:
            return "未检测到独立显卡 · 仅 CPU 模式（安全显存预算 0 GB）"
        return (
            f"{self.gpu_name} · 可用 {self.free_gib:.1f} GB / 总计 {self.total_gib:.1f} GB"
            f"（安全预算 {self.safe_budget_gib:.1f} GB）"
        )


_CACHE_LOCK = threading.Lock()
_CACHED_INFO: tuple[float, int, GpuVramInfo] | None = None


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def compute_safe_vram_budget_mib(
    free_mib: int,
    *,
    total_mib: int | None = None,
    headroom_mib: int = DEFAULT_VRAM_HEADROOM_MIB,
) -> int:
    """Compute safe usable VRAM budget reserving OS/DWM headroom (default 384 MiB, ~0.38 GiB)."""
    if free_mib <= 0:
        return 0
    capped_free = min(free_mib, total_mib) if (total_mib is not None and total_mib > 0) else free_mib
    return max(0, int(capped_free) - max(0, int(headroom_mib)))


def _probe_nvidia_smi(headroom_mib: int) -> GpuVramInfo | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.0,
            stderr=subprocess.DEVNULL,
            creationflags=_subprocess_creationflags(),
        )
    except Exception:
        return None

    best: GpuVramInfo | None = None
    for raw_line in out.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            name = parts[0] or "NVIDIA GPU"
            total_mib = max(0, int(float(parts[1])))
            free_mib = max(0, int(float(parts[2])))
            used_mib = max(0, int(float(parts[3])))
        except ValueError:
            continue
        if total_mib <= 0:
            continue
        safe_budget = compute_safe_vram_budget_mib(
            free_mib, total_mib=total_mib, headroom_mib=headroom_mib
        )
        cand = GpuVramInfo(
            gpu_name=name,
            total_mib=total_mib,
            free_mib=free_mib,
            used_mib=used_mib,
            reserved_headroom_mib=max(0, int(headroom_mib)),
            safe_budget_mib=safe_budget,
            has_gpu=True,
            backend="nvidia-smi",
        )
        if best is None or cand.free_mib > best.free_mib:
            best = cand
    return best


def _probe_windows_cim_gpu(headroom_mib: int) -> GpuVramInfo | None:
    """Safe non-NVIDIA Windows fallback (AMD/Intel Vulkan adapters via CIM/Registry)."""
    if sys.platform != "win32":
        return None
    ps_cmd = (
        "Get-CimInstance Win32_VideoController | "
        "Where-Object { $_.AdapterRAM -gt 0 } | "
        "Sort-Object AdapterRAM -Descending | "
        "Select-Object -First 3 Name,AdapterRAM | "
        "ForEach-Object { \"$($_.Name)|$($_.AdapterRAM)\" }"
    )
    try:
        out = subprocess.check_output(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_cmd],
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4.0,
            stderr=subprocess.DEVNULL,
            creationflags=_subprocess_creationflags(),
        )
    except Exception:
        return None

    best: GpuVramInfo | None = None
    for line in out.splitlines():
        raw = line.strip()
        if "|" not in raw:
            continue
        name, ram_str = raw.rsplit("|", 1)
        name = name.strip()
        if not name or "microsoft basic" in name.lower():
            continue
        try:
            ram_bytes = int(ram_str.strip())
        except ValueError:
            continue
        total_mib = ram_bytes // (1024 * 1024)
        if total_mib < 512:
            continue
        # Win32_VideoController does not report live free VRAM; conservatively assume 75% free.
        est_free = int(total_mib * 0.75)
        est_used = max(0, total_mib - est_free)
        safe_budget = compute_safe_vram_budget_mib(
            est_free, total_mib=total_mib, headroom_mib=headroom_mib
        )
        cand = GpuVramInfo(
            gpu_name=name,
            total_mib=total_mib,
            free_mib=est_free,
            used_mib=est_used,
            reserved_headroom_mib=max(0, int(headroom_mib)),
            safe_budget_mib=safe_budget,
            has_gpu=True,
            backend="windows-cim",
        )
        if best is None or cand.total_mib > best.total_mib:
            best = cand
    return best


def _cpu_only_info() -> GpuVramInfo:
    return GpuVramInfo(
        gpu_name="未检测到独立显卡（仅 CPU 模式）",
        total_mib=0,
        free_mib=0,
        used_mib=0,
        reserved_headroom_mib=0,
        safe_budget_mib=0,
        has_gpu=False,
        backend="cpu_only",
    )


def probe_gpu_vram(
    headroom_mib: int = DEFAULT_VRAM_HEADROOM_MIB,
    *,
    force_refresh: bool = False,
) -> GpuVramInfo:
    """Probe real GPU name and total/free/safe VRAM in MiB without importing PyTorch.

    Reserves ``headroom_mib`` (default 384 MiB, ~0.38 GiB) for Windows DWM/OS stability so
    ``safe_budget_mib = max(0, free_mib - headroom_mib)``.
    """
    global _CACHED_INFO
    headroom = max(0, int(headroom_mib))

    # Optional test/dev override via env var (e.g. CALL_TRANSLATOR_SIMULATED_FREE_VRAM_MIB=3800)
    sim_env = os.environ.get("CALL_TRANSLATOR_SIMULATED_FREE_VRAM_MIB", "").strip()
    if sim_env:
        try:
            sim_free = max(0, int(sim_env))
            if sim_free == 0:
                return _cpu_only_info()
            sim_total = max(sim_free, sim_free + 1024)
            return GpuVramInfo(
                gpu_name="模拟 GPU (测试预算模式)",
                total_mib=sim_total,
                free_mib=sim_free,
                used_mib=max(0, sim_total - sim_free),
                reserved_headroom_mib=headroom,
                safe_budget_mib=compute_safe_vram_budget_mib(
                    sim_free, total_mib=sim_total, headroom_mib=headroom
                ),
                has_gpu=True,
                backend="simulated",
            )
        except ValueError:
            pass

    now = time.monotonic()
    with _CACHE_LOCK:
        if (
            not force_refresh
            and _CACHED_INFO is not None
            and _CACHED_INFO[1] == headroom
            and (now - _CACHED_INFO[0]) < _CACHE_TTL_S
        ):
            return _CACHED_INFO[2]

    info = _probe_nvidia_smi(headroom)
    if info is None:
        info = _probe_windows_cim_gpu(headroom)
    if info is None:
        info = _cpu_only_info()

    with _CACHE_LOCK:
        _CACHED_INFO = (time.monotonic(), headroom, info)
    return info
