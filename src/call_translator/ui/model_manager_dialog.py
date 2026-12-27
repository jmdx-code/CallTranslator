"""100% Chinese Model Manager Center dialog: minimal per-pair models, HF resume, offline import, cleanup & update config."""

from __future__ import annotations

import importlib
import sys
import threading
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QStandardItemModel
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core import model_paths as _model_paths
from ..core.config import AppConfig, load_config, save_config
from ..core.model_paths import (
    ALL_MODEL_SPECS,
    DownloadCancelledError,
    DownloadProgress,
    cleanup_unused_models,
    download_model,
    estimate_reclaimable_bytes,
    import_local_model,
    resolve_model_status,
)
from .error_messages import (
    build_friendly_status_line,
    format_bytes_zh,
    format_eta_zh,
    format_speed_zh,
    is_cancelled_error,
    show_friendly_error_dialog,
)
from ..core.portable import get_models_dir
from ..core.types import (
    USAGE_SCENARIO_LABELS_ZH,
    ModelArtifactStatus,
    QualityTier,
    SessionMode,
    UsageScenario,
    normalize_usage_scenario,
)
from ..core.vram import probe_gpu_vram
from ..languages.base import ScenarioExecutionPlan
from ..languages.planner import plan_scenario
from ..languages.registry import compute_required_models, get_language_profile

_SOURCE_ZH_MAP: dict[str, str] = {
    "app_models": "便携包 models/",
    "bench_models": "本地 bench/models/",
    "dev_local": "本机已缓存目录",
    "hf_cache": "HF 本地缓存",
    "missing": "未下载",
}


class _ManagerSignalBridge(QObject):
    download_progress = Signal(object)
    download_finished = Signal(list)
    download_cancelled = Signal()
    download_failed = Signal(object)
    update_checked = Signal(bool, str)


class ModelManagerDialog(QDialog):
    """Built-in Model Manager Center displaying minimal models for the active language pair."""

    models_updated = Signal()
    config_updated = Signal(object)

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        local_lang: str | None = None,
        remote_lang: str | None = None,
        listen_only: bool | None = None,
        scenario: UsageScenario | SessionMode | str | None = None,
        quality_tier: QualityTier | str | None = None,
        available_vram_mib: int | None = None,
        app_root: Path | None = None,
        config_path: Path | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("model_manager_dialog")
        self.setWindowTitle("模型管理中心 — 按场景与显存档位最小化下载、本地导入与热更新")
        self.resize(960, 760)

        self._config: AppConfig = config if config is not None else load_config(config_path)
        self._config_path = config_path
        self._app_root = Path(app_root) if app_root is not None else None
        self._local_lang = (local_lang or self._config.local_lang or "zh").strip().lower()
        self._remote_lang = (remote_lang or self._config.remote_lang or "my").strip().lower()
        if scenario is not None:
            self._scenario = normalize_usage_scenario(scenario)
        elif listen_only is not None:
            self._scenario = UsageScenario.LISTEN_ONLY if listen_only else UsageScenario.BIDIRECTIONAL
        else:
            self._scenario = self._config.effective_scenario
        self._listen_only = self._scenario == UsageScenario.LISTEN_ONLY
        self._quality_tier: str = (
            quality_tier.value
            if isinstance(quality_tier, QualityTier)
            else str(quality_tier if quality_tier is not None else self._config.quality_tier or "auto").strip().lower()
        )
        if self._quality_tier == "balanced":
            self._quality_tier = "auto"
        self._available_vram_mib = available_vram_mib
        self._plan: ScenarioExecutionPlan | None = None

        self._downloading = False
        self._cancel_event = threading.Event()
        self._checking_update = False
        self._required_keys: tuple[str, ...] = ()
        self._statuses: list[ModelArtifactStatus] = []

        self._bridge = _ManagerSignalBridge(self)
        self._bridge.download_progress.connect(
            self._on_download_progress, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.download_finished.connect(
            self._on_download_finished, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.download_cancelled.connect(
            self._on_download_cancelled, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.download_failed.connect(
            self._on_download_failed, Qt.ConnectionType.QueuedConnection
        )
        self._bridge.update_checked.connect(
            self._on_update_checked, Qt.ConnectionType.QueuedConnection
        )

        self._build_ui()
        self.refresh_models()

    @property
    def required_keys(self) -> tuple[str, ...]:
        return self._required_keys

    @property
    def execution_plan(self) -> ScenarioExecutionPlan | None:
        return self._plan

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # Top header banner
        header = QFrame(self)
        header.setObjectName("header_bar")
        hdr_lay = QVBoxLayout(header)
        hdr_lay.setContentsMargins(14, 12, 14, 12)
        hdr_lay.setSpacing(6)

        title_row = QHBoxLayout()
        title = QLabel("📦 模型管理中心（按语言对最小化按需管理）", header)
        title.setObjectName("lbl_mm_title")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
        title_row.addWidget(title, 1)

        self.badge_mode = QLabel("", header)
        self.badge_mode.setObjectName("badge_pill")
        title_row.addWidget(self.badge_mode)
        hdr_lay.addLayout(title_row)

        self.lbl_pair_summary = QLabel("", header)
        self.lbl_pair_summary.setObjectName("lbl_mm_pair_summary")
        self.lbl_pair_summary.setStyleSheet("color: #93C5FD; font-size: 13px; font-weight: 600;")
        self.lbl_pair_summary.setWordWrap(True)
        hdr_lay.addWidget(self.lbl_pair_summary)

        models_dir = (self._app_root / "models") if self._app_root is not None else get_models_dir()
        self.lbl_models_dir = QLabel(f"本地模型存放目录：{models_dir}", header)
        self.lbl_models_dir.setObjectName("lbl_mm_models_dir")
        self.lbl_models_dir.setStyleSheet("color: #94A3B8; font-size: 11px;")
        self.lbl_models_dir.setWordWrap(True)
        hdr_lay.addWidget(self.lbl_models_dir)

        # Scenario + Tier interactive selector (inspect/download ONLY chosen recipe models)
        plan_row = QHBoxLayout()
        plan_row.setSpacing(8)

        lbl_scen = QLabel("使用场景：", header)
        lbl_scen.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: 600;")
        plan_row.addWidget(lbl_scen)

        self.combo_scenario = QComboBox(header)
        self.combo_scenario.setObjectName("combo_mm_scenario")
        for scen in (UsageScenario.BIDIRECTIONAL, UsageScenario.LISTEN_ONLY, UsageScenario.SPEAK_ONLY):
            lbl_zh, desc_zh = USAGE_SCENARIO_LABELS_ZH[scen]
            self.combo_scenario.addItem(lbl_zh, scen.value)
            idx_s = self.combo_scenario.count() - 1
            self.combo_scenario.setItemData(idx_s, desc_zh, Qt.ItemDataRole.ToolTipRole)
        self.combo_scenario.currentIndexChanged.connect(self._on_scenario_selector_changed)
        plan_row.addWidget(self.combo_scenario)

        lbl_tier = QLabel("质量档位：", header)
        lbl_tier.setStyleSheet("color: #CBD5E1; font-size: 12px; font-weight: 600;")
        plan_row.addWidget(lbl_tier)

        self.combo_tier = QComboBox(header)
        self.combo_tier.setObjectName("combo_mm_tier")
        self.combo_tier.setMinimumWidth(220)
        self.combo_tier.currentIndexChanged.connect(self._on_tier_selector_changed)
        plan_row.addWidget(self.combo_tier)

        self.lbl_recipe_summary = QLabel("", header)
        self.lbl_recipe_summary.setObjectName("lbl_mm_recipe_summary")
        self.lbl_recipe_summary.setStyleSheet("color: #34D399; font-size: 11px; font-weight: 600;")
        self.lbl_recipe_summary.setWordWrap(True)
        plan_row.addWidget(self.lbl_recipe_summary, 1)

        hdr_lay.addLayout(plan_row)
        root.addWidget(header)

        # Minimal required models table
        grp_models = QGroupBox("当前语言对所需最小模型清单（仅展示并下载必要模型）", self)
        mod_lay = QVBoxLayout(grp_models)
        mod_lay.setSpacing(8)

        summary_row = QHBoxLayout()
        self.lbl_model_summary = QLabel("", grp_models)
        self.lbl_model_summary.setObjectName("lbl_mm_model_summary")
        summary_row.addWidget(self.lbl_model_summary, 1)

        self.btn_refresh = QPushButton("🔄 刷新状态", grp_models)
        self.btn_refresh.setObjectName("btn_mm_refresh")
        self.btn_refresh.clicked.connect(self.refresh_models)
        summary_row.addWidget(self.btn_refresh)
        mod_lay.addLayout(summary_row)

        self.tbl_models = QTableWidget(0, 5, grp_models)
        self.tbl_models.setObjectName("tbl_mm_models")
        self.tbl_models.setHorizontalHeaderLabels(
            ["模型名称", "HuggingFace 仓库 / 标识", "估算大小", "本地来源", "状态"]
        )
        self.tbl_models.verticalHeader().setVisible(False)
        self.tbl_models.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_models.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_models.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.tbl_models.setAlternatingRowColors(True)
        hdr = self.tbl_models.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        mod_lay.addWidget(self.tbl_models, 1)

        # Action bar for download / offline import / cleanup
        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.btn_download_missing = QPushButton("⬇️ 一键下载缺失模型 (HuggingFace)", grp_models)
        self.btn_download_missing.setObjectName("btn_mm_download_missing")
        self.btn_download_missing.setStyleSheet(
            "background-color: #1D4ED8; border-color: #3B82F6; color: #FFFFFF;"
        )
        self.btn_download_missing.clicked.connect(self.start_download_missing)
        action_row.addWidget(self.btn_download_missing)

        self.btn_import_local = QPushButton("📂 本地离线导入...", grp_models)
        self.btn_import_local.setObjectName("btn_mm_import_local")
        self.btn_import_local.clicked.connect(self._on_import_folder_clicked)
        action_row.addWidget(self.btn_import_local)

        self.btn_import_file = QPushButton("📄 导入单文件...", grp_models)
        self.btn_import_file.setObjectName("btn_mm_import_file")
        self.btn_import_file.clicked.connect(self._on_import_file_clicked)
        action_row.addWidget(self.btn_import_file)

        self.btn_cleanup_unused = QPushButton("🧹 清理未用模型 (释放磁盘)", grp_models)
        self.btn_cleanup_unused.setObjectName("btn_mm_cleanup_unused")
        self.btn_cleanup_unused.clicked.connect(self.run_cleanup_unused)
        action_row.addWidget(self.btn_cleanup_unused)

        mod_lay.addLayout(action_row)

        dl_progress_row = QHBoxLayout()
        dl_progress_row.setSpacing(8)

        self.progress_download = QProgressBar(grp_models)
        self.progress_download.setObjectName("progress_mm_download")
        self.progress_download.setRange(0, 1000)
        self.progress_download.setVisible(False)
        dl_progress_row.addWidget(self.progress_download, 1)

        self.btn_cancel_download = QPushButton("取消下载", grp_models)
        self.btn_cancel_download.setObjectName("btn_mm_cancel_download")
        self.btn_cancel_download.setVisible(False)
        self.btn_cancel_download.clicked.connect(self.cancel_download)
        dl_progress_row.addWidget(self.btn_cancel_download)
        mod_lay.addLayout(dl_progress_row)

        self.lbl_download_metrics = QLabel("", grp_models)
        self.lbl_download_metrics.setObjectName("lbl_mm_download_metrics")
        self.lbl_download_metrics.setStyleSheet("color: #7DD3FC; font-size: 12px; font-weight: 600;")
        self.lbl_download_metrics.setVisible(False)
        self.lbl_download_metrics.setWordWrap(True)
        mod_lay.addWidget(self.lbl_download_metrics)

        self.lbl_cleanup_info = QLabel("", grp_models)
        self.lbl_cleanup_info.setObjectName("lbl_mm_cleanup_info")
        self.lbl_cleanup_info.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.lbl_cleanup_info.setWordWrap(True)
        mod_lay.addWidget(self.lbl_cleanup_info)

        self.lbl_status = QLabel("提示：选中表格中的任意模型后点「本地离线导入...」即可导入已下载的文件或文件夹。", grp_models)
        self.lbl_status.setObjectName("lbl_mm_status")
        self.lbl_status.setStyleSheet(
            "background-color: #111821; border: 1px solid #263140; border-radius: 6px; "
            "padding: 7px 10px; color: #CBD5E1; font-size: 12px;"
        )
        self.lbl_status.setWordWrap(True)
        mod_lay.addWidget(self.lbl_status)

        root.addWidget(grp_models, 1)

        # Hot-update & custom HF repo config
        grp_repo = QGroupBox("软件热更新与自定义模型仓库配置", self)
        repo_lay = QFormLayout(grp_repo)
        repo_lay.setSpacing(8)

        self.edit_update_repo = QLineEdit(self._config.update_repo, grp_repo)
        self.edit_update_repo.setObjectName("edit_mm_update_repo")
        self.edit_update_repo.setPlaceholderText("例如：owner/CallTranslator")
        repo_lay.addRow("GitHub 热更新仓库 (owner/repo)：", self.edit_update_repo)

        self.edit_hf_model_repo = QLineEdit(self._config.hf_model_repo, grp_repo)
        self.edit_hf_model_repo.setObjectName("edit_mm_hf_model_repo")
        self.edit_hf_model_repo.setPlaceholderText("例如：owner/CallTranslator-Models")
        repo_lay.addRow("自定义模型仓库 (HF Repo)：", self.edit_hf_model_repo)

        repo_btn_row = QHBoxLayout()
        self.btn_save_repos = QPushButton("💾 保存仓库配置", grp_repo)
        self.btn_save_repos.setObjectName("btn_mm_save_repos")
        self.btn_save_repos.clicked.connect(self.save_repo_settings)
        repo_btn_row.addWidget(self.btn_save_repos)

        self.btn_check_update = QPushButton("🔍 检查软件更新", grp_repo)
        self.btn_check_update.setObjectName("btn_mm_check_update")
        self.btn_check_update.clicked.connect(self.check_software_update)
        repo_btn_row.addWidget(self.btn_check_update)

        self.lbl_update_status = QLabel("未检查更新（默认纯离线运行，仅在点击检查时联网）", grp_repo)
        self.lbl_update_status.setObjectName("lbl_mm_update_status")
        self.lbl_update_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
        self.lbl_update_status.setWordWrap(True)
        repo_btn_row.addWidget(self.lbl_update_status, 1)
        repo_lay.addRow("", repo_btn_row)

        root.addWidget(grp_repo)

        # Bottom close button
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self.btn_close = QPushButton("关闭", self)
        self.btn_close.setObjectName("btn_mm_close")
        self.btn_close.clicked.connect(self.accept)
        bottom.addWidget(self.btn_close)
        root.addLayout(bottom)

    def set_language_pair(
        self,
        local_lang: str,
        remote_lang: str,
        *,
        listen_only: bool | None = None,
        scenario: UsageScenario | SessionMode | str | None = None,
        quality_tier: QualityTier | str | None = None,
    ) -> None:
        self._local_lang = (local_lang or "zh").strip().lower()
        self._remote_lang = (remote_lang or "my").strip().lower()
        if scenario is not None:
            self._scenario = normalize_usage_scenario(scenario)
        elif listen_only is not None:
            self._scenario = UsageScenario.LISTEN_ONLY if listen_only else UsageScenario.BIDIRECTIONAL
        self._listen_only = self._scenario == UsageScenario.LISTEN_ONLY
        if quality_tier is not None:
            self._quality_tier = (
                quality_tier.value
                if isinstance(quality_tier, QualityTier)
                else str(quality_tier or "auto").strip().lower()
            )
            if self._quality_tier == "balanced":
                self._quality_tier = "auto"
        self.refresh_models()

    def _on_scenario_selector_changed(self, _index: int) -> None:
        scen_val = str(self.combo_scenario.currentData() or UsageScenario.BIDIRECTIONAL.value)
        self._scenario = normalize_usage_scenario(scen_val)
        self._listen_only = self._scenario == UsageScenario.LISTEN_ONLY
        # Auto-pick highest safe tier when switching scenario
        self._quality_tier = "auto"
        self.refresh_models()

    def _on_tier_selector_changed(self, _index: int) -> None:
        tier_val = str(self.combo_tier.currentData() or "auto")
        self._quality_tier = tier_val
        self.refresh_models()

    def _lang_display_name(self, code: str) -> str:
        try:
            return get_language_profile(code).name_zh
        except KeyError:
            return code

    def refresh_models(self) -> None:
        vram_info = probe_gpu_vram()
        avail_mib = self._available_vram_mib if self._available_vram_mib is not None else vram_info.free_mib
        try:
            plan = plan_scenario(
                self._remote_lang,
                self._scenario,
                available_vram_mib=avail_mib,
                requested_tier=self._quality_tier,
                local_lang=self._local_lang,
            )
        except Exception:
            plan = None
        self._plan = plan

        # Sync scenario & tier combos without recursive signal loops
        self.combo_scenario.blockSignals(True)
        s_idx = self.combo_scenario.findData(self._scenario.value)
        if s_idx >= 0:
            self.combo_scenario.setCurrentIndex(s_idx)
        self.combo_scenario.blockSignals(False)

        if plan is not None:
            self.combo_tier.blockSignals(True)
            self.combo_tier.clear()
            model = self.combo_tier.model()
            for ev in plan.tiers:
                est_gib = ev.recipe.estimated_vram_gib
                vram_txt = "纯CPU" if est_gib <= 0 else f"约 {est_gib:.1f} GB"
                if ev.allowed:
                    label = f"{ev.tier_name_zh} ({vram_txt})"
                    if ev.tier == plan.selected_tier and self._quality_tier == "auto":
                        label = f"★ {label} [自动推荐]"
                else:
                    label = f"🔒 {ev.tier_name_zh} ({vram_txt} · 显存不足)"
                self.combo_tier.addItem(label, ev.tier)
                row_i = self.combo_tier.count() - 1
                tip = ev.block_reason if not ev.allowed else f"{ev.recipe.display_zh}\n{ev.recipe.description_zh}"
                if ev.note_zh:
                    tip = f"{tip}\n提示：{ev.note_zh}"
                self.combo_tier.setItemData(row_i, tip, Qt.ItemDataRole.ToolTipRole)
                if isinstance(model, QStandardItemModel):
                    item = model.item(row_i)
                    if item is not None:
                        item.setEnabled(ev.allowed)
            sel_idx = self.combo_tier.findData(plan.selected_tier)
            if sel_idx >= 0:
                self.combo_tier.setCurrentIndex(sel_idx)
            self.combo_tier.blockSignals(False)

            self._required_keys = plan.required_model_keys
            budget_gib = plan.safe_budget_mib / 1024.0
            self.lbl_recipe_summary.setText(f"⚡ {plan.recipe_display_zh}（安全预算 {budget_gib:.1f} GB）")
            self.lbl_recipe_summary.setToolTip(vram_info.summary_zh)
        else:
            fallback_plan = compute_required_models(
                self._local_lang,
                self._remote_lang,
                listen_only=self._listen_only,
            )
            self._required_keys = fallback_plan.required_model_keys
            self.lbl_recipe_summary.setText("")

        self._statuses = [
            resolve_model_status(k, app_root=self._app_root) for k in self._required_keys
        ]

        mode_zh = USAGE_SCENARIO_LABELS_ZH.get(self._scenario, ("双向通话", ""))[0]
        tier_zh = (
            next((ev.tier_name_zh for ev in plan.tiers if ev.tier == plan.selected_tier), plan.selected_tier)
            if plan is not None
            else ""
        )
        loc_zh = self._lang_display_name(self._local_lang)
        rem_zh = self._lang_display_name(self._remote_lang)
        self.badge_mode.setText(f"{mode_zh} · {tier_zh}" if tier_zh else mode_zh)
        self.lbl_pair_summary.setText(
            f"当前语言对：{loc_zh} ({self._local_lang}) ↔ {rem_zh} ({self._remote_lang}) ｜ 场景：{mode_zh}"
            + (f" ｜ 档位：{tier_zh}" if tier_zh else "")
        )

        self.tbl_models.setRowCount(len(self._statuses))
        ready_cnt = 0
        missing_mb = 0
        custom_repo = self.edit_hf_model_repo.text().strip() or self._config.hf_model_repo

        for row, st in enumerate(self._statuses):
            if st.is_ready:
                ready_cnt += 1
            spec = ALL_MODEL_SPECS.get(st.key)
            if not st.is_ready and spec is not None:
                missing_mb += spec.size_hint_mb

            zh_name = (spec.zh_name if spec and spec.zh_name else st.description) or st.key
            repo_display = custom_repo if (spec and spec.is_custom_repo and custom_repo) else st.repo_id
            if spec and spec.hf_subpath:
                repo_display = f"{repo_display} ({spec.hf_subpath})"
            size_text = f"约 {spec.size_hint_mb} MB" if (spec and spec.size_hint_mb > 0) else "—"
            src_zh = _SOURCE_ZH_MAP.get(st.source, st.source)

            name_item = QTableWidgetItem(zh_name)
            name_item.setData(Qt.ItemDataRole.UserRole, st.key)
            self.tbl_models.setItem(row, 0, name_item)
            self.tbl_models.setItem(row, 1, QTableWidgetItem(repo_display))
            self.tbl_models.setItem(row, 2, QTableWidgetItem(size_text))
            self.tbl_models.setItem(row, 3, QTableWidgetItem(src_zh))

            status_item = QTableWidgetItem(
                "✅ 已就绪" if st.is_ready else f"⚠️ 缺失 ({len(st.missing_files)} 项)"
            )
            status_item.setForeground(Qt.GlobalColor.green if st.is_ready else Qt.GlobalColor.yellow)
            self.tbl_models.setItem(row, 4, status_item)

        if self.tbl_models.rowCount() > 0 and self.tbl_models.currentRow() < 0:
            first_missing = next((i for i, st in enumerate(self._statuses) if not st.is_ready), 0)
            self.tbl_models.selectRow(first_missing)

        total = len(self._statuses)
        all_ok = ready_cnt == total
        if all_ok:
            self.lbl_model_summary.setText(f"当前所需最小模型：{ready_cnt}/{total} 已全部就绪")
            self.lbl_model_summary.setStyleSheet("color: #34D399; font-weight: 700;")
        else:
            size_note = f"，预计需下载约 {missing_mb} MB" if missing_mb > 0 else ""
            self.lbl_model_summary.setText(
                f"当前所需最小模型：{ready_cnt}/{total} 已就绪（缺失 {total - ready_cnt} 个{size_note}）"
            )
            self.lbl_model_summary.setStyleSheet("color: #FBBF24; font-weight: 700;")

        self.btn_download_missing.setEnabled((not all_ok) and (not self._downloading))
        self.btn_import_local.setEnabled((total > 0) and (not self._downloading))
        self.btn_import_file.setEnabled((total > 0) and (not self._downloading))
        self.btn_cleanup_unused.setEnabled(not self._downloading)

        reclaim_bytes = estimate_reclaimable_bytes(self._required_keys, app_root=self._app_root)
        reclaim_mb = reclaim_bytes / (1024 * 1024)
        self.lbl_cleanup_info.setText(
            f"可清理的未用模型空间：约 {reclaim_mb:.1f} MB（仅清理软件 models/ 与 cache/，绝不删除开发机 bench/models/）"
        )

    def _selected_model_key(self) -> str | None:
        row = self.tbl_models.currentRow()
        if 0 <= row < self.tbl_models.rowCount():
            item = self.tbl_models.item(row, 0)
            if item is not None:
                key = item.data(Qt.ItemDataRole.UserRole)
                if key:
                    return str(key)
        for st in self._statuses:
            if not st.is_ready:
                return st.key
        return self._required_keys[0] if self._required_keys else None

    def _set_status_banner(self, text: str, level: str = "info") -> None:
        colors = {
            "info": ("#CBD5E1", "#111821", "#263140"),
            "success": ("#34D399", "#0F241D", "#1E5240"),
            "warning": ("#FBBF24", "#241E11", "#6B4E16"),
            "error": ("#F87171", "#271316", "#7F1D1D"),
        }
        fg, bg, border = colors.get(level, colors["info"])
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet(
            f"background-color: {bg}; border: 1px solid {border}; border-radius: 6px; "
            f"padding: 7px 10px; color: {fg}; font-size: 12px; font-weight: 600;"
        )

    def start_download_missing(self) -> None:
        if self._downloading:
            return
        missing_keys = [st.key for st in self._statuses if not st.is_ready]
        if not missing_keys:
            self._set_status_banner("✅ 当前语言对所需模型已全部就绪，无需下载。", "success")
            self.refresh_models()
            return

        hf_repo = self.edit_hf_model_repo.text().strip() or self._config.hf_model_repo
        self._downloading = True
        self._cancel_event.clear()
        self.btn_download_missing.setEnabled(False)
        self.btn_import_local.setEnabled(False)
        self.btn_import_file.setEnabled(False)
        self.btn_cleanup_unused.setEnabled(False)
        self.btn_refresh.setEnabled(False)

        self.progress_download.setVisible(True)
        self.progress_download.setRange(0, 1000)
        self.progress_download.setValue(0)
        self.progress_download.setFormat(f"准备下载 {len(missing_keys)} 个缺失模型...")
        self.btn_cancel_download.setEnabled(True)
        self.btn_cancel_download.setText("取消下载")
        self.btn_cancel_download.setVisible(True)
        self.lbl_download_metrics.setText("⚡ 速度：计算中...  |  📦 已下载：准备中...  |  ⏱️ 估算中...")
        self.lbl_download_metrics.setVisible(True)
        self._set_status_banner(f"⏳ 正在通过断点续传下载 {len(missing_keys)} 个模型...", "info")

        def _worker() -> None:
            try:
                results = _model_paths.download_models_batch(
                    missing_keys,
                    hf_model_repo=hf_repo,
                    app_root=self._app_root,
                    cancel_event=self._cancel_event,
                    progress_cb=lambda prog: self._bridge.download_progress.emit(prog),
                )
                if self._cancel_event.is_set():
                    self._bridge.download_cancelled.emit()
                else:
                    self._bridge.download_finished.emit(list(results))
            except DownloadCancelledError:
                self._bridge.download_cancelled.emit()
            except Exception as exc:
                if self._cancel_event.is_set() or is_cancelled_error(exc):
                    self._bridge.download_cancelled.emit()
                else:
                    self._bridge.download_failed.emit(exc)

        threading.Thread(target=_worker, name="ModelManagerDownloadWorker", daemon=True).start()

    def cancel_download(self) -> None:
        if not self._downloading:
            return
        self._cancel_event.set()
        self.btn_cancel_download.setEnabled(False)
        self.btn_cancel_download.setText("正在取消...")
        self._set_status_banner("⏳ 正在安全中止下载并清理临时文件...", "warning")

    def _on_download_progress(self, prog: object) -> None:
        if isinstance(prog, DownloadProgress) or hasattr(prog, "speed_bps"):
            idx = max(1, int(getattr(prog, "item_index", 1) or 1))
            total = max(idx, int(getattr(prog, "item_total", 1) or 1))
            model_name = str(getattr(prog, "model_name_zh", "") or getattr(prog, "model_key", "") or "模型")
            file_name = str(getattr(prog, "file_name", "") or "")
            downloaded = max(0, int(getattr(prog, "downloaded_bytes", 0) or 0))
            total_bytes = max(0, int(getattr(prog, "total_bytes", 0) or 0))
            speed_bps = max(0.0, float(getattr(prog, "speed_bps", 0.0) or 0.0))
            eta_s = getattr(prog, "eta_s", None)
            percent = max(0.0, min(100.0, float(getattr(prog, "percent", 0.0) or 0.0)))
            status_zh = str(getattr(prog, "status_zh", "") or "").strip()

            if total_bytes > 0 or percent > 0.0:
                self.progress_download.setRange(0, 1000)
                self.progress_download.setValue(int(round(percent * 10.0)))
                self.progress_download.setFormat(f"({idx}/{total}) {model_name} · {percent:.1f}%")
            else:
                self.progress_download.setRange(0, 0)
                self.progress_download.setFormat(f"({idx}/{total}) {model_name} · {status_zh or '连接中...'}")

            size_txt = (
                f"{format_bytes_zh(downloaded)} / {format_bytes_zh(total_bytes)}"
                if total_bytes > 0
                else (format_bytes_zh(downloaded) if downloaded > 0 else "准备中...")
            )
            file_part = f" · {file_name}" if file_name else ""
            self.lbl_download_metrics.setText(
                f"⚡ {format_speed_zh(speed_bps)}  |  📦 {size_txt}  |  ⏱️ {format_eta_zh(eta_s)}{file_part}"
            )
        else:
            self.progress_download.setFormat(str(prog))

    def _finish_download_ui_reset(self) -> None:
        self._downloading = False
        self.progress_download.setVisible(False)
        self.btn_cancel_download.setVisible(False)
        self.lbl_download_metrics.setVisible(False)
        self.btn_refresh.setEnabled(True)
        self.refresh_models()

    def _on_download_finished(self, results: list) -> None:
        self._finish_download_ui_reset()
        self._set_status_banner(f"✅ 模型下载与校验完成（共处理 {len(results)} 个模型）。", "success")
        self.models_updated.emit()

    def _on_download_cancelled(self) -> None:
        self._finish_download_ui_reset()
        self._set_status_banner("ℹ️ 已取消模型下载（已下载部分已保留，下次点击可继续下载）。", "warning")

    def _on_download_failed(self, exc: object) -> None:
        self._finish_download_ui_reset()
        err_src: BaseException | str = exc if isinstance(exc, BaseException) else str(exc)
        friendly_line = build_friendly_status_line(err_src, action_zh="download")
        self._set_status_banner(f"❌ {friendly_line}", "error")
        if self.isVisible():
            show_friendly_error_dialog(self, "模型下载未完成", err_src, action_zh="download")

    def _on_import_folder_clicked(self) -> None:
        key = self._selected_model_key()
        if not key:
            return
        spec = ALL_MODEL_SPECS[key]
        chosen = QFileDialog.getExistingDirectory(
            self,
            f"选择「{spec.zh_name or key}」所在文件夹",
        )
        if not chosen:
            return
        self.import_model_from_path(key, chosen)

    def _on_import_file_clicked(self) -> None:
        key = self._selected_model_key()
        if not key:
            return
        spec = ALL_MODEL_SPECS[key]
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            f"选择「{spec.zh_name or key}」模型文件",
            "",
            "模型文件 (*.onnx *.gguf *.safetensors *.bin *.json *.txt *.wav *.yaml *.py *.model *.npy);;所有文件 (*)",
        )
        if not chosen:
            return
        self.import_model_from_path(key, chosen)

    def import_model_from_path(self, key: str, source_path: Path | str) -> bool:
        try:
            st = import_local_model(key, source_path, app_root=self._app_root)
            self.refresh_models()
            if st.is_ready:
                self._set_status_banner(
                    f"✅ 本地离线导入成功：{key} -> {st.resolved_path}",
                    "success",
                )
                self.models_updated.emit()
                return True
            self._set_status_banner(f"⚠️ 导入未完成，仍缺少文件：{st.missing_files}", "warning")
            return False
        except Exception as exc:
            self._set_status_banner(f"❌ 离线导入校验失败：{exc}", "error")
            return False

    def run_cleanup_unused(self) -> dict[str, Any]:
        summary = cleanup_unused_models(self._required_keys, app_root=self._app_root)
        self.refresh_models()
        removed = summary["removed_keys"]
        mb_freed = summary["mb_freed"]
        if removed:
            self._set_status_banner(
                f"🧹 已清理 {len(removed)} 个未用模型，释放磁盘空间 {mb_freed:.2f} MB。",
                "success",
            )
            self.models_updated.emit()
        else:
            self._set_status_banner("🧹 当前没有可清理的未用模型缓存。", "info")
        return summary

    def save_repo_settings(self) -> AppConfig:
        update_repo = self.edit_update_repo.text().strip() or "jmdx-code/CallTranslator"
        hf_repo = self.edit_hf_model_repo.text().strip() or "dagiaelgag/CallTranslator-Models"
        self._config.update_repo = update_repo
        self._config.hf_model_repo = hf_repo
        self.edit_update_repo.setText(update_repo)
        self.edit_hf_model_repo.setText(hf_repo)
        save_config(self._config, self._config_path)
        self.refresh_models()
        self._set_status_banner("✅ 已保存 GitHub 热更新源与自定义模型仓库配置。", "success")
        self.config_updated.emit(self._config)
        return self._config

    def check_software_update(self) -> None:
        if self._checking_update:
            return
        self.save_repo_settings()
        updater_mod = sys.modules.get("call_translator.core.updater")
        if updater_mod is None:
            try:
                updater_mod = importlib.import_module("call_translator.core.updater")
            except ImportError:
                updater_mod = None
        if updater_mod is None:
            self.lbl_update_status.setText("ℹ️ 增量热更新模块尚未启用，仓库配置已保存。")
            self.lbl_update_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
            return

        if not hasattr(updater_mod, "check_for_updates"):
            self.lbl_update_status.setText("ℹ️ 热更新检查接口暂不可用。")
            return

        self._checking_update = True
        self.btn_check_update.setEnabled(False)
        self.lbl_update_status.setText(f"⏳ 正在从 {self._config.update_repo} 检查更新...")
        self.lbl_update_status.setStyleSheet("color: #93C5FD; font-size: 12px;")

        def _worker() -> None:
            try:
                res = updater_mod.check_for_updates(self._config)
                update_available = bool(res.update_available)
                manifest = res.manifest
                latest = str(
                    res.latest_version or (manifest.version if manifest is not None else "") or ""
                ).strip()
                reason = str(res.reason or "").strip()
                requires_full = bool(res.requires_full_download)
                notes = (
                    str(manifest.release_notes).strip()
                    if manifest is not None and manifest.release_notes
                    else ""
                )

                if update_available:
                    if requires_full:
                        text = f"⚠️ 发现新版本 v{latest}（需完整包更新）：{reason or '请下载完整便携包'}"
                    else:
                        detail = (
                            f" — {notes}"
                            if notes
                            else (f"（{reason}）" if reason and f"v{latest}" not in reason else "")
                        )
                        text = f"🎉 发现新版本 v{latest}{detail}".strip()
                else:
                    ver_suffix = f" v{res.current_version}" if getattr(res, "current_version", "") else ""
                    text = reason or f"✅ 当前已是最新版本{ver_suffix}。"
                self._bridge.update_checked.emit(True, text)
            except Exception as exc:
                self._bridge.update_checked.emit(False, f"❌ 检查更新失败：{exc}")

        threading.Thread(target=_worker, name="ModelManagerUpdateCheckWorker", daemon=True).start()

    def _on_update_checked(self, ok: bool, message: str) -> None:
        self._checking_update = False
        self.btn_check_update.setEnabled(True)
        self.lbl_update_status.setText(message)
        color = "#34D399" if ok and "最新" in message else ("#FBBF24" if ok else "#F87171")
        self.lbl_update_status.setStyleSheet(f"color: {color}; font-size: 12px; font-weight: 600;")

    def closeEvent(self, event) -> None:  # type: ignore[override]
        if self._downloading:
            self.cancel_download()
        super().closeEvent(event)
