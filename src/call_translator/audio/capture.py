"""Audio capture streams: physical WASAPI mic (sounddevice) and Endpoint WASAPI Loopback (PyAudioWPatch)."""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd
import soxr

from ..core.types import AudioDeviceInfo

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover - fallback for non-Windows environments
    pyaudio = None  # type: ignore[assignment]


TARGET_SAMPLE_RATE = 16000


def _compute_rms(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(arr * arr)))


class MicCaptureStream:
    """WASAPI physical microphone capture via sounddevice + stateful soxr 16 kHz mono resampler."""

    def __init__(
        self,
        device: AudioDeviceInfo,
        on_audio: Callable[[np.ndarray], None],
        *,
        on_rms: Callable[[float], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        block_ms: float = 32.0,
        muted: bool = False,
    ):
        self.device = device
        self._on_audio = on_audio
        self._on_rms = on_rms
        self._on_error = on_error
        self._block_ms = max(10.0, float(block_ms))
        self._muted = bool(muted)

        self._lock = threading.Lock()
        self._running = False
        self._stream: sd.InputStream | None = None
        self._resampler: soxr.ResampleStream | None = None
        self._native_sr = int(round(device.default_sample_rate or 48000.0))
        self._channels = max(1, int(device.max_input_channels or 1))
        self._rms = 0.0
        self._fault_reported = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def muted(self) -> bool:
        return self._muted

    @muted.setter
    def muted(self, value: bool) -> None:
        self._muted = bool(value)
        if self._muted:
            self._rms = 0.0
            if self._on_rms is not None:
                try:
                    self._on_rms(0.0)
                except Exception:
                    pass

    @property
    def current_rms(self) -> float:
        return 0.0 if self._muted else self._rms

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._fault_reported = False
            self._rms = 0.0
            sr = max(8000, int(round(self.device.default_sample_rate or 48000.0)))
            self._native_sr = sr
            blocksize = max(128, int(round(sr * (self._block_ms / 1000.0))))

            cand_channels = []
            max_ch = max(1, int(self.device.max_input_channels or 1))
            if max_ch not in cand_channels:
                cand_channels.append(max_ch)
            if 1 not in cand_channels:
                cand_channels.append(1)
            if 2 <= max_ch and 2 not in cand_channels:
                cand_channels.append(2)

            last_exc: Exception | None = None
            stream: sd.InputStream | None = None
            chosen_ch = max_ch
            for ch in cand_channels:
                try:
                    stream = sd.InputStream(
                        device=self.device.index,
                        samplerate=sr,
                        channels=ch,
                        dtype="float32",
                        blocksize=blocksize,
                        callback=self._audio_callback,
                    )
                    chosen_ch = ch
                    break
                except Exception as exc:
                    last_exc = exc

            if stream is None:
                raise RuntimeError(
                    f"Failed to open MicCaptureStream on '{self.device.name}' (idx={self.device.index}): {last_exc}"
                ) from last_exc

            self._channels = chosen_ch
            self._resampler = (
                soxr.ResampleStream(sr, TARGET_SAMPLE_RATE, 1, dtype="float32")
                if sr != TARGET_SAMPLE_RATE
                else None
            )
            self._stream = stream
            self._running = True
            try:
                stream.start()
            except Exception as exc:
                self._running = False
                try:
                    stream.close()
                except Exception:
                    pass
                self._stream = None
                self._resampler = None
                raise RuntimeError(f"Failed to start MicCaptureStream: {exc}") from exc

    def stop(self) -> None:
        with self._lock:
            self._running = False
            stream = self._stream
            self._stream = None
            self._rms = 0.0
        if stream is not None:
            try:
                stream.stop()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        with self._lock:
            self._resampler = None
        if self._on_rms is not None:
            try:
                self._on_rms(0.0)
            except Exception:
                pass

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

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        del frames, time_info
        if not self._running:
            return
        if status:
            #input_overflow alone is recoverable; other status flags or dead device signal fault
            if getattr(status, "input_underflow", False) is False and not getattr(status, "input_overflow", False):
                self._report_fault(RuntimeError(f"MicCaptureStream PortAudio status error: {status}"))
                return

        if self._muted:
            self._rms = 0.0
            if self._on_rms is not None:
                try:
                    self._on_rms(0.0)
                except Exception:
                    pass
            return

        try:
            arr = np.asarray(indata, dtype=np.float32)
            if arr.ndim == 2:
                mono = arr[:, 0] if arr.shape[1] == 1 else arr.mean(axis=1)
            else:
                mono = np.reshape(arr, (-1,))
            mono = np.ascontiguousarray(mono, dtype=np.float32)

            if self._resampler is not None:
                pcm_16k = self._resampler.resample_chunk(mono, last=False)
            else:
                pcm_16k = mono

            if pcm_16k.size == 0:
                return
            pcm_16k = np.ascontiguousarray(pcm_16k, dtype=np.float32)
            rms = _compute_rms(pcm_16k)
            self._rms = rms
            if self._on_rms is not None:
                self._on_rms(rms)
            self._on_audio(pcm_16k)
        except Exception as exc:
            self._report_fault(exc)


class EndpointLoopbackStream:
    """Exclusive PyAudioWPatch Endpoint WASAPI Loopback capture with 100 ms silence watchdog."""

    def __init__(
        self,
        device: AudioDeviceInfo,
        on_audio: Callable[[np.ndarray], None],
        *,
        on_inactivity: Callable[[], None] | None = None,
        on_rms: Callable[[float], None] | None = None,
        on_error: Callable[[Exception], None] | None = None,
        block_ms: float = 32.0,
        inactivity_timeout_s: float = 0.45,
        watchdog_poll_s: float = 0.10,
    ):
        if pyaudio is None:
            raise RuntimeError("PyAudioWPatch is required for Endpoint WASAPI Loopback capture.")
        if not device.is_loopback:
            raise ValueError(f"Device '{device.name}' is not an Endpoint WASAPI Loopback device.")

        self.device = device
        self._on_audio = on_audio
        self._on_inactivity = on_inactivity
        self._on_rms = on_rms
        self._on_error = on_error
        self._block_ms = max(10.0, float(block_ms))
        self._inactivity_timeout_s = max(0.20, float(inactivity_timeout_s))
        self._watchdog_poll_s = max(0.05, float(watchdog_poll_s))

        self._lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._pa = None
        self._stream = None
        self._resampler: soxr.ResampleStream | None = None
        self._watchdog_thread: threading.Thread | None = None

        self._native_sr = int(round(device.default_sample_rate or 48000.0))
        self._channels = max(1, int(device.max_input_channels or 2))
        self._rms = 0.0
        self._last_frame_ts = 0.0
        self._has_received_audio = False
        self._inactivity_fired = False
        self._fault_reported = False

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    @property
    def current_rms(self) -> float:
        return self._rms

    def start(self) -> None:
        with self._lock:
            if self._running:
                return
            self._fault_reported = False
            self._has_received_audio = False
            self._inactivity_fired = False
            self._last_frame_ts = time.monotonic()
            self._rms = 0.0
            self._stop_event.clear()

            pa = pyaudio.PyAudio()
            try:
                dev_info = pa.get_device_info_by_index(int(self.device.index))
                if not dev_info.get("isLoopbackDevice", False):
                    raise RuntimeError(
                        f"PyAudioWPatch device {self.device.index} ({dev_info.get('name')}) is not a loopback endpoint."
                    )
                sr = max(8000, int(round(float(dev_info.get("defaultSampleRate") or self.device.default_sample_rate))))
                ch = max(1, int(dev_info.get("maxInputChannels") or self.device.max_input_channels or 2))
                frames_per_buffer = max(128, int(round(sr * (self._block_ms / 1000.0))))

                self._native_sr = sr
                self._channels = ch
                self._resampler = (
                    soxr.ResampleStream(sr, TARGET_SAMPLE_RATE, 1, dtype="float32")
                    if sr != TARGET_SAMPLE_RATE
                    else None
                )
                stream = pa.open(
                    format=pyaudio.paFloat32,
                    channels=ch,
                    rate=sr,
                    input=True,
                    input_device_index=int(dev_info["index"]),
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=self._loopback_callback,
                )
                self._pa = pa
                self._stream = stream
                self._running = True
                stream.start_stream()

                self._watchdog_thread = threading.Thread(
                    target=self._watchdog_loop,
                    name="LoopbackSilenceWatchdog",
                    daemon=True,
                )
                self._watchdog_thread.start()
            except Exception as exc:
                self._running = False
                self._resampler = None
                try:
                    if self._stream is not None:
                        self._stream.close()
                except Exception:
                    pass
                self._stream = None
                try:
                    pa.terminate()
                except Exception:
                    pass
                self._pa = None
                raise RuntimeError(
                    f"Failed to start EndpointLoopbackStream on '{self.device.name}': {exc}"
                ) from exc

    def stop(self) -> None:
        self._stop_event.set()
        with self._lock:
            self._running = False
            stream = self._stream
            pa = self._pa
            wd = self._watchdog_thread
            self._stream = None
            self._pa = None
            self._watchdog_thread = None
            self._rms = 0.0

        if wd is not None and wd.is_alive() and wd is not threading.current_thread():
            wd.join(timeout=1.5)
        if stream is not None:
            try:
                if stream.is_active():
                    stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
        with self._lock:
            self._resampler = None
        if self._on_rms is not None:
            try:
                self._on_rms(0.0)
            except Exception:
                pass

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

    def _loopback_callback(self, in_data, frame_count, time_info, status_flags):
        del frame_count, time_info, status_flags
        if not self._running:
            return (None, pyaudio.paComplete)
        try:
            raw = np.frombuffer(in_data, dtype=np.float32)
            if raw.size == 0:
                return (None, pyaudio.paContinue)
            if self._channels > 1:
                usable = (raw.size // self._channels) * self._channels
                if usable == 0:
                    return (None, pyaudio.paContinue)
                mono = raw[:usable].reshape(-1, self._channels).mean(axis=1)
            else:
                mono = raw
            mono = np.ascontiguousarray(mono, dtype=np.float32)

            self._last_frame_ts = time.monotonic()
            self._has_received_audio = True
            self._inactivity_fired = False

            if self._resampler is not None:
                pcm_16k = self._resampler.resample_chunk(mono, last=False)
            else:
                pcm_16k = mono

            if pcm_16k.size > 0:
                pcm_16k = np.ascontiguousarray(pcm_16k, dtype=np.float32)
                rms = _compute_rms(pcm_16k)
                self._rms = rms
                if self._on_rms is not None:
                    self._on_rms(rms)
                self._on_audio(pcm_16k)
        except Exception as exc:
            self._report_fault(exc)
            return (None, pyaudio.paAbort)
        return (None, pyaudio.paContinue)

    def _watchdog_loop(self) -> None:
        """Poll every ~100ms: flush VAD if loopback goes silent >=450ms and detect stream disconnect."""
        while not self._stop_event.wait(timeout=self._watchdog_poll_s):
            if not self._running:
                break
            stream = self._stream
            if stream is not None:
                try:
                    if not stream.is_active():
                        self._report_fault(
                            RuntimeError(f"EndpointLoopbackStream '{self.device.name}' became inactive.")
                        )
                        break
                except Exception as exc:
                    self._report_fault(exc)
                    break

            now = time.monotonic()
            if (
                self._has_received_audio
                and not self._inactivity_fired
                and (now - self._last_frame_ts) >= self._inactivity_timeout_s
            ):
                self._inactivity_fired = True
                self._rms = 0.0
                if self._on_rms is not None:
                    try:
                        self._on_rms(0.0)
                    except Exception:
                        pass
                if self._on_inactivity is not None:
                    try:
                        self._on_inactivity()
                    except Exception:
                        pass
