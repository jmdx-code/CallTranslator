"""Sleek Chinese auto-download progress dialog with live MB/s speed, byte progress, ETA, and cancel."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Sequence

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core import model_paths as _model_paths
from ..core.model_paths import ALL_MODEL_SPECS, DownloadCancelledError, DownloadProgress
from ..core.types import ModelArtifactStatus
from .error_messages import format_bytes_zh, format_eta_zh, format_speed_zh, is_cancelled_error


class _AutoDownloadBridge(QObject):
    progress_received = Signal(object)
    finished_ok = Signal(list)
    cancelled_done = Signal()
    failed_err = Signal(object)


class AutoDownloadProgressDialog(QDialog):
    """Modal progress dialog that auto-downloads missing models before starting translation."""

    def __init__(
        self,
        missing_keys: Sequence[str],
        *,
        missing_names_zh: Sequence[str] = (),
        scenario_label: str = "",
        hf_model_repo: str | None = None,
        app_root: Path | None = None,
        auto_start: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("auto_download_dialog")
        self.setWindowTitle("自动下载所需离线模型")
        self.setModal(True)
        self.setMinimumWidth(540)
        self.resize(560, 270)

        self._missing_keys: tuple[str, ...] = tuple(missing_keys)
        self._missing_names_zh: tuple[str, ...] = tuple(missing_names_zh)
        self._scenario_label = (scenario_label or "").strip()
        self._hf_model_repo = hf_model_repo
        self._app_root = Path(app_root) if app_root is not None else None
        self._auto_start = bool(auto_start)

        self._cancel_event = threading.Event()
        self._started = False
        self._running = False
        self.was_cancelled: bool = False
        self.error_exc: BaseException | None = None
        self.results: list[ModelArtifactStatus] = []

        self._bridge = _AutoDownloadBridge(self)
        self._bridge.progress_received.connect(self.apply_progress, Qt.ConnectionType.QueuedConnection)
        self._bridge.finished_ok.connect(self._on_finished_ok, Qt.ConnectionType.QueuedConnection)
        self._bridge.cancelled_done.connect(self._on_cancelled_done, Qt.ConnectionType.QueuedConnection)
        self._bridge.failed_err.connect(self._on_failed_err, Qt.ConnectionType.QueuedConnection)

        self._build_ui()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    def _first_model_name_zh(self) -> str:
        if self._missing_names_zh:
            return self._missing_names_zh[0]
        if self._missing_keys:
            key = self._missing_keys[0]
            spec = ALL_MODEL_SPECS.get(key)
            if spec and spec.zh_name:
                return spec.zh_name
            return key
        return "离线模型"

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 18, 18, 16)
        root.setSpacing(12)

        # Header block
        header = QFrame(self)
        header.setObjectName("header_bar")
        hdr_lay = QVBoxLayout(header)
        hdr_lay.setContentsMargins(14, 12, 14, 12)
        hdr_lay.setSpacing(4)

        self.lbl_title = QLabel("⬇️ 正在自动准备所需离线模型", header)
        self.lbl_title.setObjectName("lbl_ad_title")
        self.lbl_title.setStyleSheet("font-size: 15px; font-weight: 700; color: #F8FAFC;")
        hdr_lay.addWidget(self.lbl_title)

        scen_part = f"「{self._scenario_label}」" if self._scenario_label else "实时翻译"
        self.lbl_subtitle = QLabel(
            f"启动{scen_part}需要下载缺失模型（共 {max(1, len(self._missing_keys))} 项），完成后将自动开始翻译。",
            header,
        )
        self.lbl_subtitle.setObjectName("lbl_ad_subtitle")
        self.lbl_subtitle.setStyleSheet("color: #93C5FD; font-size: 12px;")
        self.lbl_subtitle.setWordWrap(True)
        hdr_lay.addWidget(self.lbl_subtitle)
        root.addWidget(header)

        # Current item + file
        total = max(1, len(self._missing_keys))
        self.lbl_current_model = QLabel(
            f"正在自动下载所需模型 (1/{total})：{self._first_model_name_zh()}",
            self,
        )
        self.lbl_current_model.setObjectName("lbl_ad_current_model")
        self.lbl_current_model.setStyleSheet("color: #E2E8F0; font-size: 13px; font-weight: 700;")
        self.lbl_current_model.setWordWrap(True)
        root.addWidget(self.lbl_current_model)

        self.lbl_current_file = QLabel("正在连接模型服务器并校验文件...", self)
        self.lbl_current_file.setObjectName("lbl_ad_current_file")
        self.lbl_current_file.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.lbl_current_file.setWordWrap(True)
        root.addWidget(self.lbl_current_file)

        # Progress bar (0..1000 for smooth 0.1% increments)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setObjectName("progress_ad_bar")
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("准备中...")
        self.progress_bar.setMinimumHeight(22)
        root.addWidget(self.progress_bar)

        # Live telemetry metrics row: Size | Speed | ETA
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(10)

        pill_style = (
            "background-color: #111821; border: 1px solid #263140; border-radius: 6px; "
            "padding: 5px 9px; color: #CBD5E1; font-size: 12px; font-weight: 600;"
        )
        self.lbl_size = QLabel("📦 已下载：准备中...", self)
        self.lbl_size.setObjectName("lbl_ad_size")
        self.lbl_size.setStyleSheet(pill_style)
        metrics_row.addWidget(self.lbl_size, 1)

        self.lbl_speed = QLabel("⚡ 速度：计算中...", self)
        self.lbl_speed.setObjectName("lbl_ad_speed")
        self.lbl_speed.setStyleSheet(
            "background-color: #0F2235; border: 1px solid #1E4D7B; border-radius: 6px; "
            "padding: 5px 9px; color: #7DD3FC; font-size: 12px; font-weight: 700;"
        )
        metrics_row.addWidget(self.lbl_speed)

        self.lbl_eta = QLabel("⏱️ 估算中...", self)
        self.lbl_eta.setObjectName("lbl_ad_eta")
        self.lbl_eta.setStyleSheet(pill_style)
        metrics_row.addWidget(self.lbl_eta)

        root.addLayout(metrics_row)

        # Footer note + cancel button
        footer = QHBoxLayout()
        footer.setSpacing(10)

        self.lbl_status = QLabel("支持断点续传，取消后下次点击「开始」可继续下载。", self)
        self.lbl_status.setObjectName("lbl_ad_status")
        self.lbl_status.setStyleSheet("color: #94A3B8; font-size: 11px;")
        self.lbl_status.setWordWrap(True)
        footer.addWidget(self.lbl_status, 1)

        self.btn_cancel = QPushButton("取消下载", self)
        self.btn_cancel.setObjectName("btn_ad_cancel")
        self.btn_cancel.setMinimumWidth(96)
        self.btn_cancel.clicked.connect(self.request_cancel)
        footer.addWidget(self.btn_cancel)

        root.addLayout(footer)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._auto_start and not self._started:
            QTimer.singleShot(0, self.start_download)

    def start_download(self) -> None:
        """Start the background batch download worker."""
        if self._started:
            return
        self._started = True
        self._running = True
        self._cancel_event.clear()

        if not self._missing_keys:
            self._running = False
            self.accept()
            return

        def _worker() -> None:
            try:
                results = _model_paths.download_models_batch(
                    self._missing_keys,
                    hf_model_repo=self._hf_model_repo,
                    app_root=self._app_root,
                    cancel_event=self._cancel_event,
                    progress_cb=lambda prog: self._bridge.progress_received.emit(prog),
                )
                if self._cancel_event.is_set():
                    self._bridge.cancelled_done.emit()
                else:
                    self._bridge.finished_ok.emit(list(results))
            except DownloadCancelledError:
                self._bridge.cancelled_done.emit()
            except Exception as exc:
                if self._cancel_event.is_set() or is_cancelled_error(exc):
                    self._bridge.cancelled_done.emit()
                else:
                    self._bridge.failed_err.emit(exc)

        threading.Thread(target=_worker, name="AutoModelDownloadWorker", daemon=True).start()

    def apply_progress(self, prog: DownloadProgress) -> None:
        """Update UI labels and progress bar from a structured DownloadProgress event."""
        idx = max(1, int(getattr(prog, "item_index", 1) or 1))
        total = max(idx, int(getattr(prog, "item_total", len(self._missing_keys) or 1) or 1))
        model_name = str(getattr(prog, "model_name_zh", "") or getattr(prog, "model_key", "") or "离线模型")
        file_name = str(getattr(prog, "file_name", "") or "")
        downloaded = max(0, int(getattr(prog, "downloaded_bytes", 0) or 0))
        total_bytes = max(0, int(getattr(prog, "total_bytes", 0) or 0))
        speed_bps = max(0.0, float(getattr(prog, "speed_bps", 0.0) or 0.0))
        eta_s = getattr(prog, "eta_s", None)
        percent = max(0.0, min(100.0, float(getattr(prog, "percent", 0.0) or 0.0)))
        status_zh = str(getattr(prog, "status_zh", "") or "").strip()

        self.lbl_current_model.setText(f"正在自动下载所需模型 ({idx}/{total})：{model_name}")
        if file_name:
            self.lbl_current_file.setText(f"当前文件：{file_name}")
        elif status_zh:
            self.lbl_current_file.setText(status_zh)

        if total_bytes > 0 or percent > 0.0:
            self.progress_bar.setRange(0, 1000)
            self.progress_bar.setValue(int(round(percent * 10.0)))
            self.progress_bar.setFormat(f"{percent:.1f}%")
        else:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(status_zh or "连接中...")

        if total_bytes > 0:
            self.lbl_size.setText(f"📦 已下载：{format_bytes_zh(downloaded)} / {format_bytes_zh(total_bytes)}")
        elif downloaded > 0:
            self.lbl_size.setText(f"📦 已下载：{format_bytes_zh(downloaded)}")
        else:
            self.lbl_size.setText("📦 已下载：准备中...")

        self.lbl_speed.setText(f"⚡ 速度：{format_speed_zh(speed_bps)}")
        self.lbl_eta.setText(f"⏱️ {format_eta_zh(eta_s)}")
        if status_zh:
            self.lbl_status.setText(status_zh)

    def request_cancel(self) -> None:
        """Signal the download worker to abort cleanly and discard partial files."""
        self.was_cancelled = True
        self._cancel_event.set()
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("正在取消...")
        self.lbl_status.setText("正在安全中止下载并清理临时文件...")
        if not self._running:
            self.reject()

    def _on_finished_ok(self, results: list) -> None:
        self._running = False
        self.results = list(results)
        self.was_cancelled = False
        self.error_exc = None
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(1000)
        self.progress_bar.setFormat("100.0%")
        self.accept()

    def _on_cancelled_done(self) -> None:
        self._running = False
        self.was_cancelled = True
        self.error_exc = None
        self.reject()

    def _on_failed_err(self, exc: object) -> None:
        self._running = False
        self.was_cancelled = False
        self.error_exc = exc if isinstance(exc, BaseException) else RuntimeError(str(exc))
        self.reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._running and not self._cancel_event.is_set():
            self.request_cancel()
            event.ignore()
            return
        super().closeEvent(event)
