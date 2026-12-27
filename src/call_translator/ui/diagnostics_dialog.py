"""Live Audio Diagnostics, Simplified Soundcard Setup & Hot-Plug Recovery dialog (Chinese UI)."""

from __future__ import annotations

import threading
import time

import numpy as np
import soundfile as sf
import soxr
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..audio.capture import EndpointLoopbackStream, MicCaptureStream
from ..audio.devices import DeviceInventory, endpoints_conflict
from ..audio.playback import play_test_tone
from ..core.config import get_app_root
from ..core.types import AudioDeviceInfo, UsageScenario
from ..languages.registry import get_language_profile
from ..pipeline.session import TranslationSession


def _diag_lang_zh(code: str) -> str:
    norm = (code or "").strip().lower()
    if norm == "zh":
        return "中文"
    if norm == "my":
        return "缅语"
    try:
        return get_language_profile(norm).name_zh
    except KeyError:
        return norm or "外语"


class _DiagSignalBridge(QObject):
    mic_rms = Signal(float)
    loopback_rms = Signal(float)
    log_line = Signal(str, str)
    devices_refreshed = Signal(object)
    probe_busy = Signal(bool)
    loopback_probe_finished = Signal()


def _rms_to_vu_pct(rms: float) -> int:
    if rms <= 1e-6:
        return 0
    db = 20.0 * float(np.log10(max(rms, 1e-6)))
    pct = int(round(((db + 60.0) / 57.0) * 100.0))
    return max(0, min(100, pct))


class AudioDiagnosticsDialog(QDialog):
    """Beginner-friendly soundcard routing, live dual VU meters, 1-click auto-config & probes."""

    devices_applied = Signal()

    def __init__(
        self,
        session: TranslationSession,
        *,
        auto_start_probes: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("audio_diagnostics_dialog")
        loc_zh = _diag_lang_zh(session.local_lang)
        rem_zh = _diag_lang_zh(session.remote_lang)
        self.setWindowTitle(f"通话翻译助手 ({loc_zh} ↔ {rem_zh}) — 声卡详细设置与实时音量检测")
        self.resize(860, 700)
        self._session = session
        self._inventory: DeviceInventory = session.inventory
        self._auto_start_probes = auto_start_probes

        self._probe_mic: MicCaptureStream | None = None
        self._probe_lb: EndpointLoopbackStream | None = None
        self._probe_lock = threading.Lock()
        self._busy = False
        self._closing = False

        self._bridge = _DiagSignalBridge(self)
        self._bridge.mic_rms.connect(self._update_mic_vu, Qt.ConnectionType.QueuedConnection)
        self._bridge.loopback_rms.connect(self._update_lb_vu, Qt.ConnectionType.QueuedConnection)
        self._bridge.log_line.connect(self._append_log, Qt.ConnectionType.QueuedConnection)
        self._bridge.devices_refreshed.connect(self._on_devices_refreshed, Qt.ConnectionType.QueuedConnection)
        self._bridge.probe_busy.connect(self._set_busy_state, Qt.ConnectionType.QueuedConnection)
        self._bridge.loopback_probe_finished.connect(
            self._on_loopback_probe_finished, Qt.ConnectionType.QueuedConnection
        )

        self._session_poll_timer = QTimer(self)
        self._session_poll_timer.setInterval(100)
        self._session_poll_timer.timeout.connect(self._poll_session_meters)

        self._build_ui()
        self._populate_combos(self._inventory)
        self._validate_conflict()

        if self._session.is_running:
            self._append_log("状态", "通话翻译正在运行中，实时同步当前麦克风与对方声音音量。")
            self._session_poll_timer.start()
        elif self._auto_start_probes:
            QTimer.singleShot(80, self._start_idle_probes)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("🎚️ 声卡设置与实时音量检测（不懂直接点「一键自动配好」）", self)
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
        root.addWidget(title)

        # Device selectors
        grp_dev = QGroupBox("声卡通道选择（按设备名称自动记住，插拔耳机不乱）", self)
        dev_lay = QFormLayout(grp_dev)
        dev_lay.setSpacing(8)

        loc_zh = _diag_lang_zh(self._session.local_lang)
        rem_zh = _diag_lang_zh(self._session.remote_lang)
        self.combo_mic = QComboBox(grp_dev)
        self.combo_mic.setObjectName("combo_diag_mic")
        dev_lay.addRow(f"🎤 我说话的麦克风（收你的{loc_zh}）：", self.combo_mic)

        self.combo_loopback = QComboBox(grp_dev)
        self.combo_loopback.setObjectName("combo_diag_loopback")
        self.combo_loopback.currentIndexChanged.connect(lambda _i: self._validate_conflict())
        dev_lay.addRow(f"🎧 听对方的耳机（自动抓对方{rem_zh}）：", self.combo_loopback)

        self.combo_virtual_cable = QComboBox(grp_dev)
        self.combo_virtual_cable.setObjectName("combo_diag_virtual_cable")
        dev_lay.addRow("🔊 发给对方的虚拟声卡（Voicemod / VB-Cable）：", self.combo_virtual_cable)

        self.combo_monitor = QComboBox(grp_dev)
        self.combo_monitor.setObjectName("combo_diag_monitor")
        self.combo_monitor.currentIndexChanged.connect(lambda _i: self._validate_conflict())
        dev_lay.addRow("🔈 本地顺耳监听设备（可选，一般不用开）：", self.combo_monitor)

        self.lbl_conflict_warning = QLabel("", grp_dev)
        self.lbl_conflict_warning.setObjectName("lbl_diag_conflict_warning")
        self.lbl_conflict_warning.setWordWrap(True)
        dev_lay.addRow("🛡️ 防回声安全检查：", self.lbl_conflict_warning)

        apply_row = QHBoxLayout()
        self.btn_auto_recommend = QPushButton("✨ 一键自动配好推荐声卡", grp_dev)
        self.btn_auto_recommend.setObjectName("btn_diag_auto_recommend")
        self.btn_auto_recommend.setStyleSheet("background-color: #1D4ED8; border-color: #3B82F6; color: #FFFFFF;")
        self.btn_auto_recommend.clicked.connect(self._apply_recommended_defaults)
        apply_row.addWidget(self.btn_auto_recommend)

        self.btn_apply_devices = QPushButton("✅ 保存并应用以上选择", grp_dev)
        self.btn_apply_devices.setObjectName("btn_diag_apply_devices")
        self.btn_apply_devices.clicked.connect(self._apply_devices)
        apply_row.addWidget(self.btn_apply_devices)

        self.btn_refresh_devices = QPushButton("🔄 刷新设备（插拔耳机后点这里）", grp_dev)
        self.btn_refresh_devices.setObjectName("btn_diag_refresh_devices")
        self.btn_refresh_devices.clicked.connect(self._refresh_devices_async)
        apply_row.addWidget(self.btn_refresh_devices)
        apply_row.addStretch(1)
        dev_lay.addRow("", apply_row)

        root.addWidget(grp_dev)

        # Dual VU/RMS meters
        grp_vu = QGroupBox("实时声音跳动检测（说话或播放音频时，下方进度条会跟着跳动）", self)
        vu_lay = QFormLayout(grp_vu)
        vu_lay.setSpacing(8)

        self.vu_mic = QProgressBar(grp_vu)
        self.vu_mic.setObjectName("vu_mic")
        self.vu_mic.setRange(0, 100)
        self.vu_mic.setValue(0)
        self.vu_mic.setFormat("音量 0.0000")
        vu_lay.addRow("🎤 我的麦克风音量：", self.vu_mic)

        self.vu_loopback = QProgressBar(grp_vu)
        self.vu_loopback.setObjectName("vu_loopback")
        self.vu_loopback.setRange(0, 100)
        self.vu_loopback.setValue(0)
        self.vu_loopback.setFormat("音量 0.0000")
        vu_lay.addRow("🎧 对方耳机声音音量：", self.vu_loopback)

        root.addWidget(grp_vu)

        # 1-Click Probes
        grp_probe = QGroupBox("一键自测工具（确认声卡有没有接通）", self)
        probe_row = QHBoxLayout(grp_probe)
        probe_row.setSpacing(8)

        self.btn_test_tone = QPushButton("🔔 发一声“滴”测试虚拟声卡", grp_probe)
        self.btn_test_tone.setObjectName("btn_diag_test_tone")
        self.btn_test_tone.clicked.connect(self._run_test_tone)
        probe_row.addWidget(self.btn_test_tone)

        self.btn_test_loopback = QPushButton("🎧 测 2 秒抓取对方声音", grp_probe)
        self.btn_test_loopback.setObjectName("btn_diag_test_loopback")
        self.btn_test_loopback.clicked.connect(self._run_loopback_probe_2s)
        probe_row.addWidget(self.btn_test_loopback)

        self.btn_inject_sample = QPushButton("🧪 灌入一段示例语音测全流程", grp_probe)
        self.btn_inject_sample.setObjectName("btn_diag_inject_sample")
        self.btn_inject_sample.clicked.connect(self._run_inject_sample)
        probe_row.addWidget(self.btn_inject_sample)

        root.addWidget(grp_probe)

        # Diagnostic Log Viewer
        grp_log = QGroupBox("实时检测与热插拔日志", self)
        log_lay = QVBoxLayout(grp_log)
        self.txt_diag_log = QPlainTextEdit(grp_log)
        self.txt_diag_log.setObjectName("txt_diag_log")
        self.txt_diag_log.setReadOnly(True)
        self.txt_diag_log.setMaximumBlockCount(400)
        log_lay.addWidget(self.txt_diag_log)
        root.addWidget(grp_log, 1)

        # Close
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.btn_close = QPushButton("关闭窗口", self)
        self.btn_close.setObjectName("btn_diag_close")
        self.btn_close.clicked.connect(self.accept)
        bottom.addWidget(self.btn_close)
        root.addLayout(bottom)

    def _populate_combos(self, inv: DeviceInventory) -> None:
        cfg = self._session.config
        rec = inv.recommended_defaults()

        def _fill(combo: QComboBox, devs: list[AudioDeviceInfo], saved_name: str, fallback: AudioDeviceInfo | None) -> None:
            combo.blockSignals(True)
            combo.clear()
            for dev in devs:
                tag = []
                if dev.is_default:
                    tag.append("系统默认")
                if dev.is_virtual_cable:
                    tag.append("虚拟声卡")
                if dev.is_loopback:
                    tag.append("抓对方声音")
                suffix = f" [{'｜'.join(tag)}]" if tag else ""
                combo.addItem(f"{dev.name}{suffix}", dev.name)
            target_name = saved_name or (fallback.name if fallback else "")
            if target_name:
                idx = combo.findData(target_name)
                if idx >= 0:
                    combo.setCurrentIndex(idx)
            combo.blockSignals(False)

        _fill(self.combo_mic, inv.inputs, cfg.mic_device_name, rec.get("mic"))
        _fill(self.combo_loopback, inv.loopbacks, cfg.loopback_device_name, rec.get("loopback"))
        _fill(self.combo_virtual_cable, inv.outputs, cfg.virtual_cable_name, rec.get("virtual_cable"))
        _fill(self.combo_monitor, inv.outputs, cfg.monitor_device_name, rec.get("monitor"))

    def _selected_names(self) -> tuple[str, str, str, str]:
        return (
            str(self.combo_mic.currentData() or ""),
            str(self.combo_loopback.currentData() or ""),
            str(self.combo_virtual_cable.currentData() or ""),
            str(self.combo_monitor.currentData() or ""),
        )

    def _apply_recommended_defaults(self) -> None:
        rec = self._inventory.recommended_defaults()
        for combo, key in (
            (self.combo_mic, "mic"),
            (self.combo_loopback, "loopback"),
            (self.combo_virtual_cable, "virtual_cable"),
            (self.combo_monitor, "monitor"),
        ):
            dev = rec.get(key)
            if dev is not None:
                idx = combo.findData(dev.name)
                if idx >= 0:
                    combo.blockSignals(True)
                    combo.setCurrentIndex(idx)
                    combo.blockSignals(False)
        self._apply_devices()

    def _validate_conflict(self) -> bool:
        _, lb_name, _, mon_name = self._selected_names()
        if endpoints_conflict(mon_name, lb_name):
            self.lbl_conflict_warning.setText(
                f"⚠️ 已自动拦截冲突：本地监听「{mon_name}」与听对方的耳机「{lb_name}」是同一设备，为防止回声已禁用本地监听。"
            )
            self.lbl_conflict_warning.setStyleSheet("color: #F87171; font-weight: 700;")
            return True
        self.lbl_conflict_warning.setText("✅ 安全：本地监听与对方声音抓取处于不同声卡通道，不会产生回声。")
        self.lbl_conflict_warning.setStyleSheet("color: #34D399; font-weight: 600;")
        return False

    def _poll_session_meters(self) -> None:
        if self._closing:
            return
        if self._session.is_running:
            snap = self._session.get_telemetry_snapshot()
            self._update_mic_vu(snap.mic_rms)
            self._update_lb_vu(snap.loopback_rms)
        elif self._session_poll_timer.isActive():
            self._session_poll_timer.stop()

    def _update_mic_vu(self, rms: float) -> None:
        self.vu_mic.setValue(_rms_to_vu_pct(rms))
        self.vu_mic.setFormat(f"音量 {rms:.4f}")

    def _update_lb_vu(self, rms: float) -> None:
        self.vu_loopback.setValue(_rms_to_vu_pct(rms))
        self.vu_loopback.setFormat(f"音量 {rms:.4f}")

    def append_diagnostic(self, tag: str, msg: str) -> None:
        self._bridge.log_line.emit(tag, msg)

    def _append_log(self, tag: str, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.txt_diag_log.appendPlainText(f"[{ts}] [{tag}] {msg}")

    def _set_busy_state(self, busy: bool) -> None:
        self._busy = busy
        self.btn_test_tone.setEnabled(not busy)
        self.btn_test_loopback.setEnabled(not busy)
        self.btn_inject_sample.setEnabled(not busy)
        self.btn_refresh_devices.setEnabled(not busy)
        self.btn_apply_devices.setEnabled(not busy)
        self.btn_auto_recommend.setEnabled(not busy)

    def _start_idle_probes(self) -> None:
        if self._closing or self._session.is_running:
            return
        mic_name, lb_name, _, _ = self._selected_names()
        with self._probe_lock:
            self._stop_idle_probes_locked()
            mic_dev = self._inventory.find_input(mic_name) if mic_name else None
            if mic_dev is not None:
                try:
                    self._probe_mic = MicCaptureStream(
                        mic_dev,
                        on_audio=lambda _pcm: None,
                        on_rms=lambda r: self._bridge.mic_rms.emit(r),
                        on_error=lambda e: self._bridge.log_line.emit("麦克风探测异常", str(e)),
                    )
                    self._probe_mic.start()
                except Exception as exc:
                    self._probe_mic = None
                    self._bridge.log_line.emit("麦克风探测", f"待机探测暂不可用：{exc}")

            lb_dev = self._inventory.find_loopback(lb_name) if lb_name else None
            if lb_dev is not None:
                try:
                    self._probe_lb = EndpointLoopbackStream(
                        lb_dev,
                        on_audio=lambda _pcm: None,
                        on_rms=lambda r: self._bridge.loopback_rms.emit(r),
                        on_error=lambda e: self._bridge.log_line.emit("耳机环回探测异常", str(e)),
                    )
                    self._probe_lb.start()
                except Exception as exc:
                    self._probe_lb = None
                    self._bridge.log_line.emit("耳机环回探测", f"待机探测暂不可用：{exc}")

    def _stop_idle_probes(self) -> None:
        with self._probe_lock:
            self._stop_idle_probes_locked()

    def _stop_idle_probes_locked(self) -> None:
        if self._probe_mic is not None:
            try:
                self._probe_mic.stop()
            except Exception:
                pass
            self._probe_mic = None
        if self._probe_lb is not None:
            try:
                self._probe_lb.stop()
            except Exception:
                pass
            self._probe_lb = None

    def _apply_devices(self) -> None:
        mic_name, lb_name, vc_name, mon_name = self._selected_names()
        self._stop_idle_probes()
        ok, msg = self._session.select_devices(
            mic_name=mic_name,
            loopback_name=lb_name,
            virtual_cable_name=vc_name,
            monitor_name=mon_name,
        )
        self._validate_conflict()
        self._append_log("已保存声卡" if ok else "注意", msg)
        self.devices_applied.emit()
        if not self._session.is_running and self._auto_start_probes:
            self._start_idle_probes()

    def _refresh_devices_async(self) -> None:
        if self._busy:
            return
        self._bridge.probe_busy.emit(True)
        self._stop_idle_probes()

        def _worker() -> None:
            try:
                inv = self._session.refresh_audio_devices()
                self._bridge.devices_refreshed.emit(inv)
                self._bridge.log_line.emit(
                    "热插拔刷新",
                    f"已重新扫描本机声卡：{len(inv.inputs)} 个麦克风、{len(inv.outputs)} 个输出设备、{len(inv.loopbacks)} 个耳机抓取通道。",
                )
            except Exception as exc:
                self._bridge.log_line.emit("错误", f"刷新声卡失败：{exc}")
            finally:
                self._bridge.probe_busy.emit(False)

        threading.Thread(target=_worker, name="DiagRefreshWorker", daemon=True).start()

    def _on_devices_refreshed(self, inv: DeviceInventory) -> None:
        self._inventory = inv
        self._populate_combos(inv)
        self._validate_conflict()
        self.devices_applied.emit()
        if not self._closing and not self._session.is_running and self._auto_start_probes:
            self._start_idle_probes()

    def _run_test_tone(self) -> None:
        if self._busy:
            return
        _, _, vc_name, _ = self._selected_names()
        dev = self._inventory.find_output(vc_name, prefer_virtual_cable=True)
        if dev is None:
            self._append_log("提示", "尚未选择虚拟声卡或输出设备。")
            return
        self._bridge.probe_busy.emit(True)
        self._append_log("测试音", f"正在向「{dev.name}」发送 440Hz 测试“滴”声 (0.6秒)...")

        def _worker() -> None:
            try:
                play_test_tone(dev, freq=440.0, duration_s=0.6, amplitude=0.22)
                self._bridge.log_line.emit("测试音", f"✅ 测试音发送成功：「{dev.name}」。")
            except Exception as exc:
                self._bridge.log_line.emit("错误", f"发送测试音失败：{exc}")
            finally:
                self._bridge.probe_busy.emit(False)

        threading.Thread(target=_worker, name="DiagTestToneWorker", daemon=True).start()

    def _run_loopback_probe_2s(self) -> None:
        if self._busy:
            return
        _, lb_name, _, _ = self._selected_names()
        lb_dev = self._inventory.find_loopback(lb_name)
        if lb_dev is None:
            self._append_log("提示", "未找到可用的耳机声音抓取通道（WASAPI Loopback）。")
            return

        self._bridge.probe_busy.emit(True)
        self._stop_idle_probes()
        self._append_log("环回测试", f"正在测试从「{lb_dev.name}」抓取 2 秒声音...")

        def _worker() -> None:
            if self._session.is_running:
                t0 = time.monotonic()
                peak = 0.0
                while time.monotonic() - t0 < 2.0 and not self._closing:
                    snap = self._session.get_telemetry_snapshot()
                    peak = max(peak, snap.loopback_rms)
                    time.sleep(0.05)
                self._bridge.log_line.emit(
                    "环回测试",
                    f"✅ 环回抓取正常（2.0秒）：峰值音量={peak:.4f}（{lb_dev.name}）。",
                )
                self._bridge.probe_busy.emit(False)
                return

            frames = 0
            samples = 0
            peak_rms = 0.0
            lock = threading.Lock()

            def _on_audio(pcm: np.ndarray) -> None:
                nonlocal frames, samples, peak_rms
                rms = float(np.sqrt(np.mean(pcm * pcm))) if pcm.size else 0.0
                with lock:
                    frames += 1
                    samples += int(pcm.size)
                    if rms > peak_rms:
                        peak_rms = rms
                self._bridge.loopback_rms.emit(rms)

            stream = None
            try:
                stream = EndpointLoopbackStream(
                    lb_dev,
                    on_audio=_on_audio,
                    on_error=lambda e: self._bridge.log_line.emit("环回异常", str(e)),
                )
                stream.start()
                time.sleep(2.0)
                self._bridge.log_line.emit(
                    "环回测试",
                    f"✅ 环回抓取正常：共收到 {frames} 帧（{samples} 采样点），峰值音量={peak_rms:.4f}",
                )
            except Exception as exc:
                self._bridge.log_line.emit("错误", f"2 秒环回测试失败：{exc}")
            finally:
                if stream is not None:
                    try:
                        stream.stop()
                    except Exception:
                        pass
                self._bridge.loopback_rms.emit(0.0)
                self._bridge.probe_busy.emit(False)
                self._bridge.loopback_probe_finished.emit()

        threading.Thread(target=_worker, name="DiagLoopback2sWorker", daemon=True).start()

    def _on_loopback_probe_finished(self) -> None:
        if not self._closing and not self._session.is_running and self._auto_start_probes:
            QTimer.singleShot(50, self._start_idle_probes)

    def _load_sample_pcm_16k(self) -> tuple[np.ndarray, str]:
        root = get_app_root()
        for folder in (root / "bench" / "data" / "fleurs_my_dev", root / "bench" / "data" / "fleurs_zh_dev"):
            if folder.is_dir():
                wavs = sorted(folder.glob("*.wav"))
                if wavs:
                    data, sr = sf.read(str(wavs[0]), dtype="float32", always_2d=False)
                    if data.ndim > 1:
                        data = data.mean(axis=1)
                    if int(sr) != 16000:
                        data = soxr.resample(data, int(sr), 16000).astype(np.float32)
                    return np.ascontiguousarray(data, dtype=np.float32), wavs[0].name
        sr = 16000
        t = np.arange(int(sr * 1.2), dtype=np.float32) / float(sr)
        sig = (0.18 * np.sin(2.0 * np.pi * 210.0 * t) + 0.08 * np.sin(2.0 * np.pi * 630.0 * t)).astype(np.float32)
        return sig, "synthetic_16k_test.pcm"

    def _run_inject_sample(self) -> None:
        if self._busy:
            return
        if not self._session.is_running:
            self._append_log("提示", "请先回到主界面点击「开始通话翻译」，等模型加载完成后再点此测试。")
            return
        self._bridge.probe_busy.emit(True)

        def _worker() -> None:
            try:
                pcm_16k, label = self._load_sample_pcm_16k()
                loc_zh = _diag_lang_zh(self._session.local_lang)
                rem_zh = _diag_lang_zh(self._session.remote_lang)
                if self._session.usage_scenario == UsageScenario.SPEAK_ONLY:
                    segs = self._session.inject_mic_audio(pcm_16k, flush=True)
                    self._bridge.log_line.emit(
                        "全流程测试",
                        f"✅ 已灌入示例音频「{label}」({len(pcm_16k)/16000:.2f}秒)，切出 {len(segs)} 段送入{loc_zh}→{rem_zh}翻译。",
                    )
                else:
                    segs = self._session.inject_loopback_audio(pcm_16k, flush=True)
                    self._bridge.log_line.emit(
                        "全流程测试",
                        f"✅ 已灌入示例音频「{label}」({len(pcm_16k)/16000:.2f}秒)，切出 {len(segs)} 段送入{rem_zh}→{loc_zh}翻译。",
                    )
            except Exception as exc:
                self._bridge.log_line.emit("错误", f"示例音频测试失败：{exc}")
            finally:
                self._bridge.probe_busy.emit(False)

        threading.Thread(target=_worker, name="DiagInjectE2EWorker", daemon=True).start()

    def _cleanup_resources(self) -> None:
        self._closing = True
        self._session_poll_timer.stop()
        self._stop_idle_probes()

    def done(self, r: int) -> None:  # noqa: N802
        self._cleanup_resources()
        super().done(r)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cleanup_resources()
        super().closeEvent(event)
