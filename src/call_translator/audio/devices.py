"""Audio device enumeration, PortAudio cache invalidation, conflict checks, and GPU telemetry."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import sounddevice as sd

from ..core.types import AudioDeviceInfo

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover - fallback for non-Windows environments
    pyaudio = None  # type: ignore[assignment]


_PORTAUDIO_LOCK = threading.RLock()
_LOOPBACK_SUFFIX_RE = re.compile(r"\s*\[loopback\]\s*$", re.IGNORECASE)
_VIRTUAL_CABLE_KEYWORDS: tuple[str, ...] = (
    "voicemod",
    "vb-audio",
    "cable input",
    "cable output",
    "virtual audio",
    "virtual cable",
    "blackhole",
    "soundflower",
)


def is_virtual_cable_name(name: str) -> bool:
    low = (name or "").strip().lower()
    return any(kw in low for kw in _VIRTUAL_CABLE_KEYWORDS)


def normalize_endpoint_name(device_or_name: AudioDeviceInfo | str | None) -> str:
    """Normalize an audio endpoint name for loopback vs. monitor conflict matching."""
    if device_or_name is None:
        return ""
    raw = device_or_name.name if isinstance(device_or_name, AudioDeviceInfo) else str(device_or_name)
    cleaned = _LOOPBACK_SUFFIX_RE.sub("", raw or "").strip()
    return re.sub(r"\s+", " ", cleaned).lower()


def endpoints_conflict(
    monitor_device: AudioDeviceInfo | str | None,
    loopback_device: AudioDeviceInfo | str | None,
) -> bool:
    """Return True when local monitor output targets the exact same endpoint as WASAPI Loopback."""
    mon_key = normalize_endpoint_name(monitor_device)
    lb_key = normalize_endpoint_name(loopback_device)
    if not mon_key or not lb_key:
        return False
    return mon_key == lb_key


@dataclass(slots=True)
class DeviceInventory:
    """Point-in-time snapshot of system WASAPI input, output, and endpoint loopback devices."""

    inputs: list[AudioDeviceInfo] = field(default_factory=list)
    outputs: list[AudioDeviceInfo] = field(default_factory=list)
    loopbacks: list[AudioDeviceInfo] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    @property
    def signature(self) -> tuple[tuple[str, str, str, int, int, int], ...]:
        items: list[tuple[str, str, str, int, int, int]] = []
        for dev in (*self.inputs, *self.outputs, *self.loopbacks):
            items.append(
                (
                    dev.kind,
                    dev.name,
                    dev.hostapi,
                    dev.max_input_channels,
                    dev.max_output_channels,
                    int(round(dev.default_sample_rate)),
                )
            )
        return tuple(sorted(items))

    def find_input(self, name_or_key: str = "") -> AudioDeviceInfo | None:
        return _match_device(self.inputs, name_or_key, prefer_non_virtual=True)

    def find_output(
        self,
        name_or_key: str = "",
        *,
        prefer_virtual_cable: bool = False,
        prefer_physical: bool = False,
    ) -> AudioDeviceInfo | None:
        return _match_device(
            self.outputs,
            name_or_key,
            prefer_virtual_cable=prefer_virtual_cable,
            prefer_non_virtual=prefer_physical,
        )

    def find_loopback(self, name_or_key: str = "") -> AudioDeviceInfo | None:
        return _match_device(self.loopbacks, name_or_key, prefer_non_virtual=True)

    def recommended_defaults(self) -> dict[str, AudioDeviceInfo | None]:
        """Select sensible non-conflicting default devices for call translation."""
        mic = self.find_input("")
        virtual_cable = self.find_output("", prefer_virtual_cable=True)
        if virtual_cable is not None and not virtual_cable.is_virtual_cable:
            virtual_cable = None

        # Prefer default physical output (non-virtual) for caller audio / loopback
        physical_outputs = [d for d in self.outputs if not d.is_virtual_cable]
        default_out = next((d for d in physical_outputs if d.is_default), None)
        if default_out is None and physical_outputs:
            default_out = physical_outputs[0]

        loopback: AudioDeviceInfo | None = None
        if default_out is not None:
            default_key = normalize_endpoint_name(default_out)
            loopback = next(
                (d for d in self.loopbacks if normalize_endpoint_name(d) == default_key),
                None,
            )
        if loopback is None:
            non_virtual_lbs = [d for d in self.loopbacks if not d.is_virtual_cable]
            loopback = non_virtual_lbs[0] if non_virtual_lbs else (self.loopbacks[0] if self.loopbacks else None)

        # Monitor output must NOT conflict with selected loopback endpoint
        monitor: AudioDeviceInfo | None = None
        for cand in physical_outputs:
            if not endpoints_conflict(cand, loopback):
                monitor = cand
                break

        return {
            "mic": mic,
            "virtual_cable": virtual_cable,
            "loopback": loopback,
            "monitor": monitor,
        }


def _match_device(
    devices: list[AudioDeviceInfo],
    name_or_key: str,
    *,
    prefer_virtual_cable: bool = False,
    prefer_non_virtual: bool = False,
) -> AudioDeviceInfo | None:
    if not devices:
        return None
    target = (name_or_key or "").strip()
    if target:
        # 1. Exact name match
        for d in devices:
            if d.name == target:
                return d
        # 2. Case-insensitive / normalized endpoint match
        norm_target = normalize_endpoint_name(target)
        for d in devices:
            if d.name.lower() == target.lower() or normalize_endpoint_name(d) == norm_target:
                return d
        # 3. Substring match
        low = target.lower()
        for d in devices:
            if low in d.name.lower():
                return d

    # Fallback selection when target is empty or unplugged
    pool = devices
    if prefer_virtual_cable:
        virt = [d for d in devices if d.is_virtual_cable]
        if virt:
            pool = virt
    elif prefer_non_virtual:
        phys = [d for d in devices if not d.is_virtual_cable]
        if phys:
            pool = phys

    default_dev = next((d for d in pool if d.is_default), None)
    return default_dev or pool[0]


def _select_preferred_hostapi_index() -> int | None:
    hostapis = sd.query_hostapis()
    preferred_names = ("Windows WASAPI", "Core Audio", "ALSA", "PulseAudio")
    for pname in preferred_names:
        for idx, h in enumerate(hostapis):
            if str(h.get("name", "")).lower() == pname.lower():
                return idx
    try:
        return int(sd.default.hostapi)
    except Exception:
        return 0 if hostapis else None


def reinit_portaudio() -> None:
    """Invalidate Windows PortAudio device cache by terminating and re-initializing sounddevice."""
    with _PORTAUDIO_LOCK:
        try:
            sd._terminate()
        except Exception:
            pass
        sd._initialize()


def _query_sounddevice_wasapi() -> tuple[list[AudioDeviceInfo], list[AudioDeviceInfo]]:
    inputs: list[AudioDeviceInfo] = []
    outputs: list[AudioDeviceInfo] = []
    with _PORTAUDIO_LOCK:
        hostapis = sd.query_hostapis()
        pref_idx = _select_preferred_hostapi_index()
        all_devs = sd.query_devices()

        default_in_idx = -1
        default_out_idx = -1
        if pref_idx is not None and 0 <= pref_idx < len(hostapis):
            default_in_idx = int(hostapis[pref_idx].get("default_input_device", -1))
            default_out_idx = int(hostapis[pref_idx].get("default_output_device", -1))

        for idx, raw in enumerate(all_devs):
            h_idx = int(raw.get("hostapi", -1))
            if pref_idx is not None and h_idx != pref_idx:
                continue
            hostapi_name = str(hostapis[h_idx].get("name", "")) if 0 <= h_idx < len(hostapis) else ""
            name = str(raw.get("name", "")).strip()
            max_in = int(raw.get("max_input_channels", 0))
            max_out = int(raw.get("max_output_channels", 0))
            sr = float(raw.get("default_samplerate", 48000.0) or 48000.0)
            ep_key = normalize_endpoint_name(name)
            virt = is_virtual_cable_name(name)

            if max_in > 0:
                inputs.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=name,
                        hostapi=hostapi_name,
                        kind="input",
                        max_input_channels=max_in,
                        max_output_channels=0,
                        default_sample_rate=sr,
                        is_loopback=False,
                        is_virtual_cable=virt,
                        is_default=(idx == default_in_idx),
                        endpoint_key=ep_key,
                    )
                )
            if max_out > 0:
                outputs.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=name,
                        hostapi=hostapi_name,
                        kind="output",
                        max_input_channels=0,
                        max_output_channels=max_out,
                        default_sample_rate=sr,
                        is_loopback=False,
                        is_virtual_cable=virt,
                        is_default=(idx == default_out_idx),
                        endpoint_key=ep_key,
                    )
                )
    return inputs, outputs


def _query_pyaudiowpatch_loopbacks() -> list[AudioDeviceInfo]:
    """Enumerate Windows Endpoint WASAPI Loopback devices exclusively via PyAudioWPatch."""
    if pyaudio is None:
        return []
    loopbacks: list[AudioDeviceInfo] = []
    with _PORTAUDIO_LOCK:
        pa = pyaudio.PyAudio()
        try:
            gen = getattr(pa, "get_loopback_device_info_generator", None)
            if callable(gen):
                raw_iter = list(gen())
            else:
                raw_iter = [
                    pa.get_device_info_by_index(i)
                    for i in range(pa.get_device_count())
                    if pa.get_device_info_by_index(i).get("isLoopbackDevice", False)
                ]

            default_speakers_name = ""
            try:
                wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
                def_out = pa.get_device_info_by_index(int(wasapi_info["defaultOutputDevice"]))
                default_speakers_name = normalize_endpoint_name(str(def_out.get("name", "")))
            except Exception:
                pass

            for raw in raw_iter:
                if not raw.get("isLoopbackDevice", False):
                    continue
                idx = int(raw["index"])
                name = str(raw.get("name", "")).strip()
                h_idx = int(raw.get("hostApi", -1))
                try:
                    h_name = str(pa.get_host_api_info_by_index(h_idx).get("name", "Windows WASAPI"))
                except Exception:
                    h_name = "Windows WASAPI"
                ep_key = normalize_endpoint_name(name)
                loopbacks.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=name,
                        hostapi=h_name,
                        kind="loopback",
                        max_input_channels=int(raw.get("maxInputChannels", 2) or 2),
                        max_output_channels=0,
                        default_sample_rate=float(raw.get("defaultSampleRate", 48000.0) or 48000.0),
                        is_loopback=True,
                        is_virtual_cable=is_virtual_cable_name(name),
                        is_default=(bool(default_speakers_name) and ep_key == default_speakers_name),
                        endpoint_key=ep_key,
                    )
                )
        finally:
            try:
                pa.terminate()
            except Exception:
                pass
    return loopbacks


def enumerate_devices(force_refresh: bool = False) -> DeviceInventory:
    """Enumerate WASAPI inputs, outputs, and PyAudioWPatch Endpoint WASAPI Loopbacks."""
    if force_refresh:
        reinit_portaudio()
    inputs, outputs = _query_sounddevice_wasapi()
    loopbacks = _query_pyaudiowpatch_loopbacks()
    return DeviceInventory(inputs=inputs, outputs=outputs, loopbacks=loopbacks)


def refresh_devices() -> DeviceInventory:
    """Invalidate PortAudio caches (sounddevice + PyAudioWPatch) and return fresh inventory."""
    return enumerate_devices(force_refresh=True)


class DeviceHotplugWatcher:
    """Lightweight watcher detecting audio device hot-plug changes when safe to refresh."""

    def __init__(
        self,
        on_change: Callable[[DeviceInventory], None],
        *,
        poll_interval_s: float = 3.0,
        can_reinit_fn: Callable[[], bool] | None = None,
    ):
        self._on_change = on_change
        self._poll_interval_s = max(0.5, float(poll_interval_s))
        self._can_reinit_fn = can_reinit_fn
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_signature: tuple | None = None
        self._lock = threading.Lock()

    def start(self, initial_inventory: DeviceInventory | None = None) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            inv = initial_inventory or enumerate_devices(force_refresh=False)
            self._last_signature = inv.signature
            self._stop_event.clear()
            self._wake_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="AudioHotplugWatcher",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        self._stop_event.set()
        self._wake_event.set()
        with self._lock:
            th = self._thread
            self._thread = None
        if th is not None and th.is_alive() and th is not threading.current_thread():
            th.join(timeout=timeout_s)

    def trigger_refresh(self) -> None:
        """Wake watcher immediately (e.g. after a stream disconnect)."""
        self._wake_event.set()

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            woke = self._wake_event.wait(timeout=self._poll_interval_s)
            self._wake_event.clear()
            if self._stop_event.is_set():
                break
            can_reinit = True if self._can_reinit_fn is None else bool(self._can_reinit_fn())
            if not can_reinit and not woke:
                # Avoid terminating sounddevice PortAudio while active streams are open.
                continue
            try:
                inv = enumerate_devices(force_refresh=can_reinit)
                sig = inv.signature
                if self._last_signature is not None and sig != self._last_signature:
                    self._last_signature = sig
                    self._on_change(inv)
                else:
                    self._last_signature = sig
            except Exception:
                pass


def query_gpu_vram_mib() -> tuple[int, int, int]:
    """Return (gpu_total_mib, gpu_used_mib, process_vram_mib) safely without console flashes."""
    total_mib = -1
    used_mib = -1
    proc_mib = -1

    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=creationflags,
        )
        if res.returncode == 0 and res.stdout.strip():
            line = res.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                if parts[0].isdigit():
                    total_mib = int(parts[0])
                if parts[1].isdigit():
                    used_mib = int(parts[1])
    except Exception:
        pass

    pid_str = str(os.getpid())
    try:
        res_p = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            creationflags=creationflags,
        )
        if res_p.returncode == 0 and res_p.stdout.strip():
            acc = 0
            found = False
            for line in res_p.stdout.strip().splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0] == pid_str and parts[1].isdigit():
                    acc += int(parts[1])
                    found = True
            if found:
                proc_mib = acc
    except Exception:
        pass

    if "torch" in sys.modules:
        try:
            torch = sys.modules["torch"]
            if torch.cuda.is_available():
                if total_mib < 0 or used_mib < 0:
                    free_b, total_b = torch.cuda.mem_get_info()
                    total_mib = int(total_b // (1024 * 1024))
                    used_mib = int((total_b - free_b) // (1024 * 1024))
                if proc_mib < 0:
                    proc_mib = int(torch.cuda.memory_reserved() // (1024 * 1024))
        except Exception:
            pass

    return total_mib, used_mib, proc_mib


def has_gpu_accelerator() -> bool:
    """Detect GPU acceleration (DirectML / CUDA / nvidia-smi) without importing torch."""
    try:
        import onnxruntime as ort

        avail = ort.get_available_providers()
        if "DmlExecutionProvider" in avail or "CUDAExecutionProvider" in avail:
            return True
    except Exception:
        pass
    total_mib, _, _ = query_gpu_vram_mib()
    if total_mib > 0:
        return True
    if "torch" in sys.modules:
        try:
            return bool(sys.modules["torch"].cuda.is_available())
        except Exception:
            pass
    return False


def clear_torch_cache_if_loaded() -> None:
    """Reclaim CUDA cache only if PyTorch is actually loaded in this process."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available():
            torch_mod.cuda.synchronize()
            torch_mod.cuda.empty_cache()
            torch_mod.cuda.ipc_collect()
    except Exception:
        pass
