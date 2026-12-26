"""Persistent OutputStream playback controller, local monitor, PlaybackQueue, and barge-in."""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
import sounddevice as sd
import soxr

from ..core.types import AudioDeviceInfo
from ..text.echo_guard import EchoGuard
from .devices import endpoints_conflict

TTS_SAMPLE_RATE = 24000


@dataclass(slots=True)
class PlaybackItem:
    """Single queued TTS utterance awaiting persistent stream playback."""

    pcm_24k: np.ndarray
    tts_in_text: str
    epoch: int
    on_start: Callable[[], None] | None = None
    on_complete: Callable[[bool], None] | None = None


class _ActiveStreamBuffer:
    """Lock-guarded mono playback buffer read by a persistent sounddevice OutputStream callback."""

    def __init__(self, sample_rate: int, gain: float = 1.0):
        self.sample_rate = max(8000, int(sample_rate))
        self._lock = threading.Lock()
        self._samples = np.zeros(0, dtype=np.float32)
        self._pos = 0
        self._gain = float(gain)
        self._fading_out = False
        self._fade_pos = 0
        self._fade_len = max(1, int(round(self.sample_rate * 0.020)))  # 20 ms fade-out
        self._done_event = threading.Event()
        self._done_event.set()
        self._was_interrupted = False

    @property
    def gain(self) -> float:
        return self._gain

    @gain.setter
    def gain(self, value: float) -> None:
        self._gain = max(0.0, min(1.0, float(value)))

    @property
    def is_playing(self) -> bool:
        return not self._done_event.is_set()

    def load(self, samples_mono: np.ndarray) -> None:
        arr = np.ascontiguousarray(np.asarray(samples_mono, dtype=np.float32).reshape(-1))
        with self._lock:
            self._samples = arr
            self._pos = 0
            self._fading_out = False
            self._fade_pos = 0
            self._was_interrupted = False
            if arr.size > 0:
                self._done_event.clear()
            else:
                self._done_event.set()

    def begin_fade_out(self) -> None:
        with self._lock:
            if self._pos < len(self._samples) and not self._fading_out:
                self._fading_out = True
                self._fade_pos = 0
                self._was_interrupted = True

    def clear_immediately(self) -> None:
        with self._lock:
            self._samples = np.zeros(0, dtype=np.float32)
            self._pos = 0
            self._fading_out = False
            self._fade_pos = 0
            self._was_interrupted = True
            self._done_event.set()

    def wait_done(self, timeout_s: float | None = None) -> bool:
        return self._done_event.wait(timeout=timeout_s)

    def fill_outdata(self, outdata: np.ndarray, frames: int) -> None:
        gain = self._gain
        with self._lock:
            total = len(self._samples)
            if total == 0 or self._pos >= total:
                outdata.fill(0.0)
                self._done_event.set()
                return

            avail = min(frames, total - self._pos)
            chunk = self._samples[self._pos : self._pos + avail].copy()
            self._pos += avail

            if self._fading_out:
                remaining_fade = max(0, self._fade_len - self._fade_pos)
                if remaining_fade <= 0:
                    outdata.fill(0.0)
                    self._pos = total
                    self._done_event.set()
                    return
                n_ramp = min(avail, remaining_fade)
                start_g = 1.0 - (self._fade_pos / float(self._fade_len))
                end_g = 1.0 - ((self._fade_pos + n_ramp) / float(self._fade_len))
                ramp = np.linspace(start_g, end_g, n_ramp, dtype=np.float32)
                chunk[:n_ramp] *= ramp
                if n_ramp < avail:
                    chunk[n_ramp:] = 0.0
                self._fade_pos += n_ramp
                if self._fade_pos >= self._fade_len:
                    self._pos = total

            if gain != 1.0:
                chunk *= gain

            n_ch = outdata.shape[1] if outdata.ndim == 2 else 1
            if outdata.ndim == 2:
                for ch in range(n_ch):
                    outdata[:avail, ch] = chunk
                if avail < frames:
                    outdata[avail:, :] = 0.0
            else:
                outdata[:avail] = chunk
                if avail < frames:
                    outdata[avail:] = 0.0

            if self._pos >= total:
                self._done_event.set()


def _open_persistent_output_stream(
    device: AudioDeviceInfo,
    callback: Callable,
    block_ms: float = 20.0,
) -> tuple[sd.OutputStream, int, int]:
    """Open a persistent OutputStream preferring 24 kHz WASAPI auto_convert, with native SR fallback."""
    channels = max(1, min(2, int(device.max_output_channels or 2)))
    native_sr = max(8000, int(round(device.default_sample_rate or 48000.0)))
    is_wasapi = "wasapi" in (device.hostapi or "").lower()

    attempts: list[tuple[int, int, object | None]] = []
    if is_wasapi and hasattr(sd, "WasapiSettings"):
        try:
            attempts.append((TTS_SAMPLE_RATE, channels, sd.WasapiSettings(auto_convert=True)))
        except Exception:
            pass
    attempts.append((TTS_SAMPLE_RATE, channels, None))
    if native_sr != TTS_SAMPLE_RATE:
        attempts.append((native_sr, channels, None))
    if channels != 1:
        attempts.append((native_sr, 1, None))

    last_exc: Exception | None = None
    for sr, ch, extra in attempts:
        blocksize = max(128, int(round(sr * (block_ms / 1000.0))))
        try:
            kwargs: dict[str, object] = {
                "device": device.index,
                "samplerate": sr,
                "channels": ch,
                "dtype": "float32",
                "blocksize": blocksize,
                "callback": callback,
            }
            if extra is not None:
                kwargs["extra_settings"] = extra
            stream = sd.OutputStream(**kwargs)  # type: ignore[arg-type]
            stream.start()
            return stream, sr, ch
        except Exception as exc:
            last_exc = exc

    raise RuntimeError(
        f"Failed to open persistent OutputStream on '{device.name}' (idx={device.index}): {last_exc}"
    ) from last_exc


def play_test_tone(
    device_or_index: AudioDeviceInfo | int,
    freq: float = 440.0,
    duration_s: float = 0.6,
    amplitude: float = 0.22,
) -> None:
    """Play a short click-free diagnostic sine tone to a selected output device."""
    if isinstance(device_or_index, AudioDeviceInfo):
        dev_idx = device_or_index.index
        dev_info = sd.query_devices(dev_idx)
        hostapi_name = device_or_index.hostapi
    else:
        dev_idx = int(device_or_index)
        dev_info = sd.query_devices(dev_idx)
        h_idx = int(dev_info.get("hostapi", 0))
        hostapi_name = str(sd.query_hostapis(h_idx).get("name", ""))

    sr = max(8000, int(round(float(dev_info.get("default_samplerate", 48000.0) or 48000.0))))
    ch = max(1, min(2, int(dev_info.get("max_output_channels", 2) or 2)))
    n_samples = max(1, int(round(sr * max(0.05, float(duration_s)))))
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    tone = (float(amplitude) * np.sin(2.0 * np.pi * float(freq) * t)).astype(np.float32)

    fade = min(n_samples // 4, int(round(sr * 0.015)))
    if fade > 1:
        env = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32)))
        tone[:fade] *= env
        tone[-fade:] *= env[::-1]

    data = np.column_stack([tone] * ch) if ch > 1 else tone[:, None]
    extra = None
    if "wasapi" in hostapi_name.lower() and hasattr(sd, "WasapiSettings"):
        try:
            extra = sd.WasapiSettings(auto_convert=True)
        except Exception:
            extra = None

    with sd.OutputStream(
        device=dev_idx,
        samplerate=sr,
        channels=ch,
        dtype="float32",
        extra_settings=extra,
    ) as stream:
        stream.write(np.ascontiguousarray(data, dtype=np.float32))


class PlaybackController:
    """Persistent OutputStream playback queue with optional monitor, EchoGuard anchoring, and barge-in."""

    def __init__(
        self,
        primary_device: AudioDeviceInfo | None = None,
        *,
        monitor_device: AudioDeviceInfo | None = None,
        loopback_device: AudioDeviceInfo | None = None,
        monitor_enabled: bool = False,
        monitor_gain: float = 0.35,
        echo_guard: EchoGuard | None = None,
        muted: bool = False,
        initial_epoch: int = 0,
        on_error: Callable[[Exception], None] | None = None,
        on_warning: Callable[[str], None] | None = None,
    ):
        self._primary_device = primary_device
        self._monitor_device = monitor_device
        self._loopback_device = loopback_device
        self._monitor_enabled = bool(monitor_enabled)
        self._monitor_gain = max(0.0, min(1.0, float(monitor_gain)))
        self._echo_guard = echo_guard
        self._muted = bool(muted)
        self._on_error = on_error
        self._on_warning = on_warning

        self._lock = threading.RLock()
        self._queue: queue.Queue[PlaybackItem | None] = queue.Queue(maxsize=16)
        self._epoch = int(initial_epoch)
        self._running = False
        self._worker: threading.Thread | None = None
        self._fault_reported = False

        self._primary_stream: sd.OutputStream | None = None
        self._primary_sr = TTS_SAMPLE_RATE
        self._primary_buf = _ActiveStreamBuffer(TTS_SAMPLE_RATE, gain=1.0)

        self._monitor_stream: sd.OutputStream | None = None
        self._monitor_sr = TTS_SAMPLE_RATE
        self._monitor_buf = _ActiveStreamBuffer(TTS_SAMPLE_RATE, gain=self._monitor_gain)

        self._idle_event = threading.Event()
        self._idle_event.set()
        self._queued_count = 0

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    @property
    def muted(self) -> bool:
        return self._muted

    @property
    def queued_count(self) -> int:
        with self._lock:
            return self._queued_count + (1 if self._primary_buf.is_playing else 0)

    @property
    def is_playing(self) -> bool:
        return self._primary_buf.is_playing or not self._idle_event.is_set()

    @property
    def is_monitor_active(self) -> bool:
        with self._lock:
            return self._monitor_stream is not None and self._monitor_enabled

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._fault_reported = False
            try:
                self._open_primary_locked()
                self._reconcile_monitor_locked()
            except Exception:
                self._close_monitor_locked()
                self._close_primary_locked()
                raise
            self._running = True
            self._worker = threading.Thread(
                target=self._playback_worker,
                name="PlaybackQueueWorker",
                daemon=True,
            )
            self._worker.start()

    def close(self) -> None:
        self.stop_all()
        with self._lock:
            self._running = False
            worker = self._worker
            self._worker = None
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                self._drain_queue_locked()
                try:
                    self._queue.put_nowait(None)
                except Exception:
                    pass
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=2.0)
        with self._lock:
            self._close_primary_locked()
            self._close_monitor_locked()

    def _open_primary_locked(self) -> None:
        if self._primary_device is None:
            return
        stream, sr, _ch = _open_persistent_output_stream(
            self._primary_device,
            callback=self._primary_callback,
        )
        self._primary_stream = stream
        self._primary_sr = sr
        self._primary_buf = _ActiveStreamBuffer(sr, gain=1.0)

    def _close_primary_locked(self) -> None:
        stream = self._primary_stream
        self._primary_stream = None
        self._primary_buf.clear_immediately()
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _open_monitor_locked(self) -> None:
        if self._monitor_device is None:
            return
        stream, sr, _ch = _open_persistent_output_stream(
            self._monitor_device,
            callback=self._monitor_callback,
        )
        self._monitor_stream = stream
        self._monitor_sr = sr
        self._monitor_buf = _ActiveStreamBuffer(sr, gain=self._monitor_gain)

    def _close_monitor_locked(self) -> None:
        stream = self._monitor_stream
        self._monitor_stream = None
        self._monitor_buf.clear_immediately()
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass

    def _reconcile_monitor_locked(self) -> tuple[bool, str]:
        self._close_monitor_locked()
        if not self._monitor_enabled:
            return True, "Local monitor disabled"
        if self._monitor_device is None:
            self._monitor_enabled = False
            return False, "No monitor output device available"
        if endpoints_conflict(self._monitor_device, self._loopback_device):
            self._monitor_enabled = False
            msg = (
                f"Local monitor blocked: '{self._monitor_device.name}' matches "
                f"WASAPI Loopback endpoint '{self._loopback_device.name if self._loopback_device else ''}'."
            )
            if self._on_warning is not None:
                try:
                    self._on_warning(msg)
                except Exception:
                    pass
            return False, msg
        self._open_monitor_locked()
        return True, "Local monitor active"

    def configure_devices(
        self,
        *,
        primary_device: AudioDeviceInfo | None = None,
        monitor_device: AudioDeviceInfo | None = None,
        loopback_device: AudioDeviceInfo | None = None,
        monitor_enabled: bool | None = None,
        monitor_gain: float | None = None,
    ) -> tuple[bool, str]:
        """Update output/monitor devices safely, enforcing loopback conflict guard."""
        with self._lock:
            primary_changed = primary_device is not None and primary_device != self._primary_device
            if primary_device is not None:
                self._primary_device = primary_device
            if monitor_device is not None:
                self._monitor_device = monitor_device
            if loopback_device is not None:
                self._loopback_device = loopback_device
            if monitor_enabled is not None:
                self._monitor_enabled = bool(monitor_enabled)
            if monitor_gain is not None:
                self._monitor_gain = max(0.0, min(1.0, float(monitor_gain)))
                self._monitor_buf.gain = self._monitor_gain

            if self._running and primary_changed:
                self._close_primary_locked()
                self._open_primary_locked()

            if self._running:
                return self._reconcile_monitor_locked()

            if self._monitor_enabled and endpoints_conflict(self._monitor_device, self._loopback_device):
                self._monitor_enabled = False
                return False, "Local monitor blocked: conflicts with WASAPI Loopback endpoint."
            return True, "Configured"

    def set_monitor_gain(self, gain: float) -> None:
        self._monitor_gain = max(0.0, min(1.0, float(gain)))
        self._monitor_buf.gain = self._monitor_gain

    def sync_epoch(self, epoch: int) -> None:
        """Align controller epoch to an external monotonic session epoch."""
        with self._lock:
            self._epoch = int(epoch)

    def set_muted(self, muted: bool) -> None:
        dropped_callbacks: list[Callable[[bool], None]] = []
        with self._lock:
            self._muted = bool(muted)
            if self._muted:
                dropped_callbacks = self._flush_active_locked()
        if self._muted:
            if self._echo_guard is not None:
                self._echo_guard.truncate_active(grace_s=0.5)
            for cb in dropped_callbacks:
                try:
                    cb(False)
                except Exception:
                    pass

    def enqueue(
        self,
        pcm_24k: np.ndarray,
        tts_in_text: str,
        epoch: int | None = None,
        *,
        on_start: Callable[[], None] | None = None,
        on_complete: Callable[[bool], None] | None = None,
    ) -> bool:
        """Enqueue synthesized 24 kHz mono audio if not muted and epoch is still current."""
        arr = np.asarray(pcm_24k, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return False

        with self._lock:
            if not self._running or self._muted:
                return False
            if epoch is not None and epoch != self._epoch:
                return False
            use_epoch = self._epoch if epoch is None else int(epoch)
            item = PlaybackItem(
                pcm_24k=np.ascontiguousarray(arr, dtype=np.float32),
                tts_in_text=tts_in_text,
                epoch=use_epoch,
                on_start=on_start,
                on_complete=on_complete,
            )
            try:
                self._queue.put_nowait(item)
            except queue.Full:
                # Drop oldest queued item if backlogged so live speech stays fresh
                try:
                    dropped = self._queue.get_nowait()
                    self._queued_count = max(0, self._queued_count - 1)
                    if dropped is not None and dropped.on_complete is not None:
                        dropped.on_complete(False)
                except queue.Empty:
                    pass
                self._queue.put_nowait(item)
            self._queued_count += 1
            self._idle_event.clear()
            return True

    def _flush_active_locked(self) -> list[Callable[[bool], None]]:
        dropped_callbacks = self._drain_queue_locked()
        self._primary_buf.begin_fade_out()
        self._monitor_buf.begin_fade_out()
        return dropped_callbacks

    def barge_in(self, target_epoch: int | None = None) -> int:
        """Interrupt active playback (20 ms fade-out), flush queue, and truncate EchoGuard."""
        dropped_callbacks: list[Callable[[bool], None]] = []
        with self._lock:
            if target_epoch is not None:
                self._epoch = int(target_epoch)
            else:
                self._epoch += 1
            new_epoch = self._epoch
            dropped_callbacks = self._flush_active_locked()

        if self._echo_guard is not None:
            self._echo_guard.truncate_active(grace_s=0.5)

        for cb in dropped_callbacks:
            try:
                cb(False)
            except Exception:
                pass
        return new_epoch

    def stop_all(self, target_epoch: int | None = None) -> int:
        """Alias for barge_in() flushing all pending and active audio cleanly."""
        return self.barge_in(target_epoch=target_epoch)

    def wait_until_idle(self, timeout_s: float | None = None) -> bool:
        return self._idle_event.wait(timeout=timeout_s)

    def _drain_queue_locked(self) -> list[Callable[[bool], None]]:
        cbs: list[Callable[[bool], None]] = []
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                self._queued_count = max(0, self._queued_count - 1)
                if item.on_complete is not None:
                    cbs.append(item.on_complete)
        return cbs

    def _report_fault(self, exc: Exception) -> None:
        with self._lock:
            if self._fault_reported or not self._running:
                return
            self._fault_reported = True
        if self._on_error is not None:
            try:
                self._on_error(exc)
            except Exception:
                pass

    def _primary_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        del time_info
        if status and getattr(status, "output_underflow", False) is False:
            # PortAudio callback error on unplug / host error
            if getattr(status, "priming_output", False) is False:
                self._report_fault(RuntimeError(f"Primary OutputStream status error: {status}"))
                outdata.fill(0.0)
                return
        self._primary_buf.fill_outdata(outdata, frames)

    def _monitor_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        del time_info, status
        self._monitor_buf.fill_outdata(outdata, frames)

    def _playback_worker(self) -> None:
        while self._running:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                with self._lock:
                    if self._queue.empty() and not self._primary_buf.is_playing:
                        self._idle_event.set()
                continue

            if item is None:
                break

            with self._lock:
                self._queued_count = max(0, self._queued_count - 1)
                stale = self._muted or (item.epoch != self._epoch) or not self._running

            if stale:
                if item.on_complete is not None:
                    try:
                        item.on_complete(False)
                    except Exception:
                        pass
                continue

            pcm_24k = item.pcm_24k
            duration_s = float(len(pcm_24k)) / float(TTS_SAMPLE_RATE)

            # Prepare target-rate arrays before starting playback
            with self._lock:
                prim_sr = self._primary_sr
                mon_sr = self._monitor_sr
                has_primary = self._primary_stream is not None
                has_monitor = self._monitor_stream is not None and self._monitor_enabled

            prim_audio = (
                soxr.resample(pcm_24k, TTS_SAMPLE_RATE, prim_sr).astype(np.float32)
                if (has_primary and prim_sr != TTS_SAMPLE_RATE)
                else pcm_24k
            )
            mon_audio = (
                soxr.resample(pcm_24k, TTS_SAMPLE_RATE, mon_sr).astype(np.float32)
                if (has_monitor and mon_sr != TTS_SAMPLE_RATE)
                else pcm_24k
            )

            # Re-verify epoch right before starting actual playback
            with self._lock:
                if self._muted or item.epoch != self._epoch or not self._running:
                    stale = True
                else:
                    if self._echo_guard is not None and item.tts_in_text:
                        self._echo_guard.record_outbound(
                            item.tts_in_text,
                            duration_s,
                            started_at=time.monotonic(),
                        )
                    if has_primary:
                        self._primary_buf.load(prim_audio)
                    if has_monitor:
                        self._monitor_buf.load(mon_audio)
                    stale = False

            if stale:
                if item.on_complete is not None:
                    try:
                        item.on_complete(False)
                    except Exception:
                        pass
                continue

            if item.on_start is not None:
                try:
                    item.on_start()
                except Exception:
                    pass

            # Wait for active playback completion (or barge-in fade-out completion)
            completed = True
            if has_primary:
                deadline = time.monotonic() + max(1.0, duration_s + 2.0)
                while self._running:
                    if self._primary_buf.wait_done(timeout_s=0.05):
                        break
                    stream_fault: Exception | None = None
                    with self._lock:
                        p_stream = self._primary_stream
                        if p_stream is not None:
                            try:
                                if not p_stream.active:
                                    stream_fault = RuntimeError(
                                        "Primary OutputStream became inactive (device unplugged)."
                                    )
                            except Exception as exc:
                                stream_fault = exc
                    if stream_fault is not None:
                        self._report_fault(stream_fault)
                        self._primary_buf.clear_immediately()
                        completed = False
                        break
                    if time.monotonic() > deadline:
                        self._primary_buf.clear_immediately()
                        completed = False
                        break
                if self._primary_buf._was_interrupted:
                    completed = False
            elif has_monitor:
                self._monitor_buf.wait_done(timeout_s=max(1.0, duration_s + 2.0))
                if self._monitor_buf._was_interrupted:
                    completed = False

            if item.on_complete is not None:
                try:
                    item.on_complete(completed)
                except Exception:
                    pass

            with self._lock:
                if self._queue.empty() and not self._primary_buf.is_playing:
                    self._idle_event.set()
