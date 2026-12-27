"""Beginner-friendly 4-step Setup & Soundcard Guide dialog (Chinese UI)."""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..audio.devices import DeviceInventory, enumerate_devices, refresh_devices
from ..core.config import AppConfig, load_config
from ..core.model_paths import (
    ALL_MODEL_SPECS,
    download_missing_models,
    inspect_required_models,
    resolve_model_status,
)
from ..core.types import USAGE_SCENARIO_LABELS_ZH, SessionMode, UsageScenario, normalize_usage_scenario
from ..languages.planner import plan_scenario
from ..languages.registry import get_language_profile
from .model_manager_dialog import ModelManagerDialog

_TIER_ZH_MAP: dict[str, str] = {
    "flagship": "旗舰档",
    "low_vram": "省显存档",
    "cpu_fallback": "CPU 备用",
    "ultra": "旗舰极准",
    "lite": "省显存轻快",
}

_SOURCE_ZH_MAP: dict[str, str] = {
    "app_models": "随包内置",
    "bundled": "随包内置",
    "bench_models": "本地目录",
    "dev_local": "本机已缓存",
    "hf_cache": "本机缓存",
    "missing": "未下载",
}


def _lang_zh_short(code: str) -> str:
    norm = (code or "").strip().lower()
    if norm == "zh":
        return "中文"
    if norm == "my":
        return "缅语"
    try:
        return get_language_profile(norm).name_zh
    except KeyError:
        return norm or "对方语言"


class _ModelDownloadBridge(QObject):
    progress = Signal(str, str)
    finished_all = Signal(list)
    failed = Signal(str)


class SetupWizardDialog(QDialog):
    """Interactive 4-step beginner setup checklist + active-pair local model cache inspector."""

    devices_refreshed = Signal(object)

    def __init__(
        self,
        inventory: DeviceInventory | None = None,
        *,
        config: AppConfig | None = None,
        local_lang: str | None = None,
        remote_lang: str | None = None,
        listen_only: bool | None = None,
        scenario: UsageScenario | SessionMode | str | None = None,
        can_reinit_audio: bool = True,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("setup_wizard_dialog")
        self._config = config or load_config()
        self._local_lang = (local_lang or self._config.local_lang or "zh").strip().lower() or "zh"
        self._remote_lang = (remote_lang or self._config.remote_lang or "my").strip().lower() or "my"
        if scenario is not None:
            self._scenario = normalize_usage_scenario(scenario)
        elif listen_only is not None:
            self._scenario = UsageScenario.LISTEN_ONLY if listen_only else UsageScenario.BIDIRECTIONAL
        else:
            self._scenario = self._config.effective_scenario
        self._listen_only = self._scenario == UsageScenario.LISTEN_ONLY
        loc_zh = _lang_zh_short(self._local_lang)
        rem_zh = _lang_zh_short(self._remote_lang)
        self.setWindowTitle(f"通话翻译助手 ({loc_zh} ↔ {rem_zh}) — 新手声卡与环境 4 步向导")
        self.resize(880, 760)
        self._inventory = inventory
        self._can_reinit_audio = can_reinit_audio
        self._downloading = False
        self._dl_bridge = _ModelDownloadBridge(self)
        self._dl_bridge.progress.connect(self._on_download_progress, Qt.ConnectionType.QueuedConnection)
        self._dl_bridge.finished_all.connect(self._on_download_finished, Qt.ConnectionType.QueuedConnection)
        self._dl_bridge.failed.connect(self._on_download_failed, Qt.ConnectionType.QueuedConnection)

        self._build_ui()
        self.refresh_status(force_audio_reinit=False)

    def _inspect_active_models(self):
        try:
            plan = plan_scenario(
                self._remote_lang,
                self._scenario,
                requested_tier=(
                    "auto"
                    if str(self._config.quality_tier or "").strip().lower() == "balanced"
                    else self._config.quality_tier
                ),
                local_lang=self._local_lang,
            )
            return [resolve_model_status(k) for k in plan.required_model_keys]
        except Exception:
            return inspect_required_models(
                self._local_lang,
                self._remote_lang,
                listen_only=self._listen_only,
                tier=self._config.model_tier,
            )

    def _build_ui(self) -> None:
        loc_zh = _lang_zh_short(self._local_lang)
        rem_zh = _lang_zh_short(self._remote_lang)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("📘 第一次用？跟着这 4 步就能开始通话翻译", self)
        title.setObjectName("lbl_setup_title")
        title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
        root.addWidget(title)

        subtitle = QLabel(
            f"原理很简单：你对着耳机说{loc_zh} → 本软件翻成{rem_zh}通过「虚拟麦」播给对方；"
            f"对方说{rem_zh} → 本软件从你的耳机里抓声音翻成{loc_zh}字幕给你看。",
            self,
        )
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #93C5FD; font-size: 12px;")
        root.addWidget(subtitle)

        # 1. Headphone isolation
        grp_hp = QGroupBox("第 1 步：戴上耳机（最重要，别开电脑外放！）", self)
        hp_lay = QVBoxLayout(grp_hp)
        self.chk_headphones = QCheckBox(
            "我已经戴好有线耳机 / 头戴式耳机（没有开电脑外放音箱，防止对方的声音串进我的麦克风产生回声）。",
            grp_hp,
        )
        self.chk_headphones.setObjectName("chk_setup_headphones")
        hp_lay.addWidget(self.chk_headphones)
        hp_note = QLabel(
            f"小提示：平时不需要勾选「本地监听」；如果确实想自己听一下软件发出的{rem_zh}，监听设备不能选和听对方同一个耳机。",
            grp_hp,
        )
        hp_note.setStyleSheet("color: #94A3B8; font-size: 11px;")
        hp_note.setWordWrap(True)
        hp_lay.addWidget(hp_note)
        root.addWidget(grp_hp)

        # 2. Virtual audio cable detection
        grp_vc = QGroupBox(f"第 2 步：检查电脑有没有虚拟声卡（用来把翻译好的{rem_zh}传给对方听）", self)
        vc_lay = QVBoxLayout(grp_vc)
        vc_row = QHBoxLayout()
        self.lbl_cable_status = QLabel("正在自动扫描本机虚拟声卡...", grp_vc)
        self.lbl_cable_status.setObjectName("lbl_setup_cable_status")
        self.lbl_cable_status.setWordWrap(True)
        vc_row.addWidget(self.lbl_cable_status, 1)

        self.btn_refresh_cable = QPushButton("🔄 重新扫描声卡", grp_vc)
        self.btn_refresh_cable.setObjectName("btn_setup_refresh_devices")
        self.btn_refresh_cable.clicked.connect(lambda: self.refresh_status(force_audio_reinit=self._can_reinit_audio))
        vc_row.addWidget(self.btn_refresh_cable)
        vc_lay.addLayout(vc_row)
        root.addWidget(grp_vc)

        # 3. Call app routing guide (dynamically filled with exact local device names!)
        grp_app = QGroupBox("第 3 步：打开你的通话软件（微信 / Teams / Zoom / Telegram），只需照抄改这 2 个地方", self)
        app_lay = QVBoxLayout(grp_app)
        self.lbl_call_app_steps = QLabel("", grp_app)
        self.lbl_call_app_steps.setObjectName("lbl_setup_call_app_steps")
        self.lbl_call_app_steps.setStyleSheet(
            "background: #0B1522; border: 1px solid #2A4563; border-radius: 7px; "
            "padding: 10px 12px; color: #E2E8F0; font-size: 12px; line-height: 1.6;"
        )
        self.lbl_call_app_steps.setWordWrap(True)
        app_lay.addWidget(self.lbl_call_app_steps)

        self.chk_call_app_configured = QCheckBox(
            "我已经在通话软件（微信 / Teams / Zoom 等）里把「麦克风」和「扬声器」按上面选好了。",
            grp_app,
        )
        self.chk_call_app_configured.setObjectName("chk_setup_call_app")
        app_lay.addWidget(self.chk_call_app_configured)
        root.addWidget(grp_app)

        # 4. Model Cache Inspection (minimal required models for active language pair)
        grp_models = QGroupBox(f"第 4 步：检查当前语言对 ({loc_zh} ↔ {rem_zh}) 所需离线模型", self)
        mod_lay = QVBoxLayout(grp_models)

        mod_top = QHBoxLayout()
        self.lbl_model_summary = QLabel("正在检查本机模型缓存...", grp_models)
        self.lbl_model_summary.setObjectName("lbl_setup_model_summary")
        mod_top.addWidget(self.lbl_model_summary, 1)

        self.btn_refresh_models = QPushButton("🔄 重新检查模型", grp_models)
        self.btn_refresh_models.setObjectName("btn_setup_refresh_models")
        self.btn_refresh_models.clicked.connect(self.refresh_model_table)
        mod_top.addWidget(self.btn_refresh_models)

        self.btn_download_models = QPushButton("⬇️ 下载缺失模型 (HF)", grp_models)
        self.btn_download_models.setObjectName("btn_setup_download_models")
        self.btn_download_models.clicked.connect(self._start_download_missing)
        mod_top.addWidget(self.btn_download_models)

        self.btn_open_model_manager = QPushButton("📦 模型管理中心...", grp_models)
        self.btn_open_model_manager.setObjectName("btn_setup_open_model_manager")
        self.btn_open_model_manager.setToolTip("打开模型管理中心进行按需下载、离线本地导入或清理未用模型")
        self.btn_open_model_manager.clicked.connect(self._open_model_manager)
        mod_top.addWidget(self.btn_open_model_manager)
        mod_lay.addLayout(mod_top)

        self.tbl_models = QTableWidget(0, 5, grp_models)
        self.tbl_models.setObjectName("tbl_setup_models")
        self.tbl_models.setHorizontalHeaderLabels(["功能模块", "模型来源 (HuggingFace)", "适用档位", "本地位置", "状态"])
        self.tbl_models.verticalHeader().setVisible(False)
        self.tbl_models.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.tbl_models.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.tbl_models.setAlternatingRowColors(True)
        hdr = self.tbl_models.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        mod_lay.addWidget(self.tbl_models, 1)

        self.progress_download = QProgressBar(grp_models)
        self.progress_download.setObjectName("progress_setup_download")
        self.progress_download.setVisible(False)
        mod_lay.addWidget(self.progress_download)

        root.addWidget(grp_models, 1)

        # Bottom buttons
        btn_row = QHBoxLayout()
        self.lbl_overall_ready = QLabel("", self)
        self.lbl_overall_ready.setObjectName("lbl_setup_overall")
        btn_row.addWidget(self.lbl_overall_ready, 1)

        self.btn_close = QPushButton("我知道了，关闭向导", self)
        self.btn_close.setObjectName("btn_setup_close")
        self.btn_close.clicked.connect(self.accept)
        btn_row.addWidget(self.btn_close)
        root.addLayout(btn_row)

        self.chk_headphones.toggled.connect(lambda _: self._update_overall_banner())
        self.chk_call_app_configured.toggled.connect(lambda _: self._update_overall_banner())

    def refresh_status(self, *, force_audio_reinit: bool = False) -> None:
        if force_audio_reinit and self._can_reinit_audio:
            self._inventory = refresh_devices()
        elif self._inventory is None:
            self._inventory = enumerate_devices(force_refresh=False)

        inv = self._inventory
        rec = inv.recommended_defaults()
        virt_out = [d for d in inv.outputs if d.is_virtual_cable]
        virt_in = [d for d in inv.inputs if d.is_virtual_cable]
        if virt_out:
            names = "、".join(d.name for d in virt_out)
            in_names = "、".join(d.name for d in virt_in) if virt_in else "（请在通话软件中选对应的虚拟麦克风）"
            self.lbl_cable_status.setText(
                f"✅ 已就绪 — 检测到虚拟声卡输出：{names}\n"
                f"通话软件中对应的虚拟麦克风：{in_names}"
            )
            self.lbl_cable_status.setStyleSheet("color: #34D399; font-weight: 600;")
        else:
            self.lbl_cable_status.setText(
                "⚠️ 暂未检测到虚拟声卡（VB-Cable 或 Voicemod）。\n"
                "请先安装免费版 VB-Cable（官网 https://vb-audio.com/Cable/）或 Voicemod，装完重启电脑再点「重新扫描声卡」。"
            )
            self.lbl_cable_status.setStyleSheet("color: #FBBF24; font-weight: 600;")

        # Dynamically fill exact copy-paste instructions for the user's call app
        call_mic_hint = (
            virt_in[0].name
            if virt_in
            else ("麦克风 (Voicemod Virtual Audio Device)" if any("voicemod" in d.name.lower() for d in virt_out) else "CABLE Output (VB-Audio Virtual Cable)")
        )
        lb_dev = rec.get("loopback")
        headphone_hint = lb_dev.name.replace(" [Loopback]", "") if lb_dev else "你当前戴着的耳机"
        mic_dev = rec.get("mic")
        phys_mic_hint = mic_dev.name if mic_dev else "你的物理麦克风"
        vc_dev = rec.get("virtual_cable")
        vc_out_hint = vc_dev.name if vc_dev else "线路 (Voicemod) / CABLE Input"

        rem_zh = _lang_zh_short(self._remote_lang)
        self.lbl_call_app_steps.setText(
            f"① 通话软件里的【麦克风】 ➔ 选成：【{call_mic_hint}】（这样对方听到的是翻译好的{rem_zh}）\n"
            f"② 通话软件里的【扬声器】 ➔ 选成：【{headphone_hint}】（你用耳机听对方原声，本软件自动抓取并翻译）\n"
            f"③ 本软件主界面声卡条（点“一键自动配好”即可）：我说话的麦 = {phys_mic_hint} ｜ 虚拟声卡输出 = {vc_out_hint}"
        )

        self.refresh_model_table()
        self._update_overall_banner()
        if force_audio_reinit:
            self.devices_refreshed.emit(inv)

    def refresh_model_table(self) -> None:
        statuses = self._inspect_active_models()
        self.tbl_models.setRowCount(len(statuses))
        ready_cnt = 0
        for row, st in enumerate(statuses):
            if st.is_ready:
                ready_cnt += 1
            spec = ALL_MODEL_SPECS.get(st.key)
            zh_name = (spec.zh_name if spec and spec.zh_name else st.description) or st.key
            tiers_zh = "、".join(_TIER_ZH_MAP.get(t, t) for t in st.required_tiers)
            src_zh = _SOURCE_ZH_MAP.get(st.source, st.source)
            self.tbl_models.setItem(row, 0, QTableWidgetItem(zh_name))
            self.tbl_models.setItem(row, 1, QTableWidgetItem(st.repo_id))
            self.tbl_models.setItem(row, 2, QTableWidgetItem(tiers_zh))
            self.tbl_models.setItem(row, 3, QTableWidgetItem(src_zh))
            status_item = QTableWidgetItem("✅ 已就绪" if st.is_ready else f"⚠️ 缺失 ({len(st.missing_files)})")
            status_item.setForeground(Qt.GlobalColor.green if st.is_ready else Qt.GlobalColor.yellow)
            self.tbl_models.setItem(row, 4, status_item)

        total = len(statuses)
        all_ok = ready_cnt == total
        loc_zh = _lang_zh_short(self._local_lang)
        rem_zh = _lang_zh_short(self._remote_lang)
        self.lbl_model_summary.setText(f"当前所需最小模型 ({loc_zh}↔{rem_zh})：{ready_cnt}/{total} 已就绪")
        self.lbl_model_summary.setStyleSheet(
            "color: #34D399; font-weight: 700;" if all_ok else "color: #FBBF24; font-weight: 700;"
        )
        self.btn_download_models.setEnabled((not all_ok) and (not self._downloading))

    def _open_model_manager(self) -> None:
        dlg = ModelManagerDialog(
            config=self._config,
            local_lang=self._local_lang,
            remote_lang=self._remote_lang,
            scenario=self._scenario,
            quality_tier=(
                "auto"
                if str(self._config.quality_tier or "").strip().lower() == "balanced"
                else self._config.quality_tier
            ),
            parent=self,
        )
        dlg.models_updated.connect(self.refresh_model_table)
        dlg.models_updated.connect(self._update_overall_banner)
        dlg.exec()
        self.refresh_model_table()
        self._update_overall_banner()

    def _update_overall_banner(self) -> None:
        inv = self._inventory
        has_cable = bool(inv and any(d.is_virtual_cable for d in inv.outputs))
        models_ok = all(st.is_ready for st in self._inspect_active_models())
        hp_ok = self.chk_headphones.isChecked()
        app_ok = self.chk_call_app_configured.isChecked()
        if has_cable and models_ok and hp_ok and app_ok:
            self.lbl_overall_ready.setText("🎉 全部 4 步准备就绪 — 可以回到主界面点「开始通话翻译」啦！")
            self.lbl_overall_ready.setStyleSheet("color: #34D399; font-weight: 700;")
        else:
            missing: list[str] = []
            if not hp_ok:
                missing.append("①戴耳机确认")
            if not has_cable:
                missing.append("②虚拟声卡")
            if not app_ok:
                missing.append("③通话软件2项设置")
            if not models_ok:
                missing.append("④本地模型")
            self.lbl_overall_ready.setText(f"还差这几项确认：{'、'.join(missing)}")
            self.lbl_overall_ready.setStyleSheet("color: #94A3B8;")

    def _start_download_missing(self) -> None:
        if self._downloading:
            return
        missing_keys = [st.key for st in self._inspect_active_models() if not st.is_ready]
        if not missing_keys:
            self.refresh_model_table()
            return

        self._downloading = True
        self.btn_download_models.setEnabled(False)
        self.btn_refresh_models.setEnabled(False)
        self.progress_download.setVisible(True)
        self.progress_download.setRange(0, len(missing_keys))
        self.progress_download.setValue(0)
        self.progress_download.setFormat(f"正在下载 {len(missing_keys)} 个缺失模型...")

        def _worker() -> None:
            try:
                res = download_missing_models(
                    keys_or_repos=missing_keys,
                    progress_callback=lambda repo, status: self._dl_bridge.progress.emit(repo, status),
                )
                self._dl_bridge.finished_all.emit(res)
            except Exception as exc:
                self._dl_bridge.failed.emit(str(exc))

        threading.Thread(target=_worker, name="ModelDownloadWorker", daemon=True).start()

    def _on_download_progress(self, repo_id: str, status: str) -> None:
        val = min(self.progress_download.maximum(), self.progress_download.value() + 1)
        self.progress_download.setValue(val)
        self.progress_download.setFormat(f"{status}: {repo_id}")

    def _on_download_finished(self, _results: list) -> None:
        self._downloading = False
        self.progress_download.setVisible(False)
        self.btn_refresh_models.setEnabled(True)
        self.refresh_model_table()
        self._update_overall_banner()

    def _on_download_failed(self, err: str) -> None:
        self._downloading = False
        self.progress_download.setVisible(False)
        self.btn_refresh_models.setEnabled(True)
        self.btn_download_models.setEnabled(True)
        self.lbl_model_summary.setText(f"下载失败：{err}")
        self.lbl_model_summary.setStyleSheet("color: #F87171; font-weight: 700;")
