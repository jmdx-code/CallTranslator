"""Dynamic directional glossary editor with live match preview and JSON import/export (Chinese UI)."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..core.types import GlossaryDirection, make_glossary_direction, normalize_glossary_direction
from ..languages.registry import get_language_profile
from ..text.glossary import GlossaryEntry, GlossaryStore, get_glossary_path_for_pair
from .theme import make_bilingual_font


def _lang_short_zh(code: str) -> str:
    norm = (code or "").strip().lower()
    if norm == "zh":
        return "中文"
    if norm == "my":
        return "缅语"
    try:
        return get_language_profile(norm).name_zh
    except KeyError:
        return norm or "未知语言"


class GlossaryEditorDialog(QDialog):
    """Editable directional terminology table for any language pair with live preview."""

    glossary_applied = Signal()

    _DIRECTION_ITEMS: tuple[tuple[str, str], ...] = (
        (GlossaryDirection.ZH_TO_MY.value, "中文 → 缅语"),
        (GlossaryDirection.EN_TO_MY.value, "英文 → 缅语"),
        (GlossaryDirection.MY_TO_ZH.value, "缅语 → 中文"),
        (GlossaryDirection.MY_ASR_FIX.value, "缅语听错纠正（缅→缅）"),
    )

    def __init__(
        self,
        glossary: GlossaryStore,
        glossary_path: Path | None = None,
        *,
        local_lang: str = "zh",
        remote_lang: str = "my",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("glossary_editor_dialog")
        self._local_lang = (local_lang or "zh").strip().lower() or "zh"
        self._remote_lang = (remote_lang or "my").strip().lower() or "my"
        self._glossary = glossary
        self._glossary_path = glossary_path or get_glossary_path_for_pair(
            self._local_lang, self._remote_lang
        )
        self._populating = False
        self._direction_items: list[tuple[str, str]] = []

        self._build_ui()
        self._refresh_pair_chrome()
        self._load_from_store(self._glossary)
        self._update_test_preview()

    def _build_direction_items(self, extra_entries: list[GlossaryEntry] | None = None) -> list[tuple[str, str]]:
        loc = self._local_lang
        rem = self._remote_lang
        loc_zh = _lang_short_zh(loc)
        rem_zh = _lang_short_zh(rem)

        items: list[tuple[str, str]] = [
            (make_glossary_direction(loc, rem), f"{loc_zh} → {rem_zh}"),
            (make_glossary_direction(rem, loc), f"{rem_zh} → {loc_zh}"),
        ]
        seen = {k for k, _ in items}

        if "en" not in (loc, rem):
            en_rem = make_glossary_direction("en", rem)
            if en_rem not in seen:
                items.insert(1, (en_rem, f"英文 → {rem_zh}"))
                seen.add(en_rem)
        if "my" in (loc, rem):
            my_fix = GlossaryDirection.MY_ASR_FIX.value
            if my_fix not in seen:
                items.append((my_fix, "缅语听错纠正（缅→缅）"))
                seen.add(my_fix)

        for entry in extra_entries or ():
            d = entry.normalized_direction()
            if d and d not in seen:
                if "->" in d:
                    s_code, t_code = d.split("->", 1)
                    label = f"{_lang_short_zh(s_code)} → {_lang_short_zh(t_code)}"
                else:
                    label = d
                items.append((d, label))
                seen.add(d)
        return items

    def _refresh_pair_chrome(self) -> None:
        loc_zh = _lang_short_zh(self._local_lang)
        rem_zh = _lang_short_zh(self._remote_lang)
        self.setWindowTitle(f"通话翻译助手 — 专有名词与术语表 ({loc_zh} ↔ {rem_zh})")
        self._direction_items = self._build_direction_items(self._glossary.list_entries())
        self.lbl_path.setText(f"当前语言对：{loc_zh} ↔ {rem_zh} ｜ 保存路径：{self._glossary_path}")
        if {self._local_lang, self._remote_lang} == {"zh", "my"}:
            self.lbl_desc.setText(
                "可固定地名/专词译法；若对方快速口语常把某缅语专词听错，可新增「缅语听错纠正（缅→缅）」词条，在翻译前自动纠回正确缅文。"
            )
            self.edit_test_input.setPlaceholderText("输入一句中文、英文或缅文试试术语命中效果...")
            if not self.edit_test_input.text().strip():
                self.edit_test_input.setText("请把仰光的型号A200确认单和清关费发过来")
        else:
            self.lbl_desc.setText(
                f"当前正在编辑「{loc_zh} ↔ {rem_zh}」独立术语表（与其他语种完全隔离）。"
                "添加专属名词或行业词汇后，翻译时会自动按指定译法锁定输出。"
            )
            self.edit_test_input.setPlaceholderText(f"输入一句{loc_zh}或{rem_zh}试试术语命中效果...")
            if self.edit_test_input.text().strip() == "请把仰光的型号A200确认单和清关费发过来":
                self.edit_test_input.clear()

        cur_dir = str(self.combo_test_dir.currentData() or "")
        self.combo_test_dir.blockSignals(True)
        self.combo_test_dir.clear()
        for val, label in self._direction_items:
            self.combo_test_dir.addItem(label, val)
        idx = self.combo_test_dir.findData(cur_dir)
        self.combo_test_dir.setCurrentIndex(idx if idx >= 0 else 0)
        self.combo_test_dir.blockSignals(False)

    def set_language_pair(
        self,
        local_lang: str,
        remote_lang: str,
        *,
        glossary: GlossaryStore | None = None,
        glossary_path: Path | None = None,
    ) -> None:
        """Switch active language pair and reload pair-isolated glossary rules."""
        self._local_lang = (local_lang or "zh").strip().lower() or "zh"
        self._remote_lang = (remote_lang or "my").strip().lower() or "my"
        self._glossary_path = glossary_path or get_glossary_path_for_pair(
            self._local_lang, self._remote_lang
        )
        self._glossary = glossary if glossary is not None else GlossaryStore.for_pair(
            self._local_lang, self._remote_lang
        )
        self._refresh_pair_chrome()
        self._load_from_store(self._glossary)
        self._update_test_preview()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        header = QLabel("📖 专有名词与行业术语表（按语言对独立管理，不让 AI 乱翻）", self)
        header.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
        root.addWidget(header)

        self.lbl_desc = QLabel("", self)
        self.lbl_desc.setWordWrap(True)
        self.lbl_desc.setStyleSheet("color: #94A3B8; font-size: 12px;")
        root.addWidget(self.lbl_desc)

        # Toolbar
        tool_row = QHBoxLayout()
        self.btn_add = QPushButton("➕ 添加新词条", self)
        self.btn_add.setObjectName("btn_glossary_add")
        self.btn_add.clicked.connect(self._add_rule_row)
        tool_row.addWidget(self.btn_add)

        self.btn_delete = QPushButton("🗑️ 删除选中", self)
        self.btn_delete.setObjectName("btn_glossary_delete")
        self.btn_delete.clicked.connect(self._delete_selected_rows)
        tool_row.addWidget(self.btn_delete)

        self.btn_reset = QPushButton("↩️ 恢复默认词表", self)
        self.btn_reset.setObjectName("btn_glossary_reset")
        self.btn_reset.clicked.connect(self._reset_defaults)
        tool_row.addWidget(self.btn_reset)

        tool_row.addStretch(1)

        self.btn_import = QPushButton("📂 导入词表...", self)
        self.btn_import.setObjectName("btn_glossary_import")
        self.btn_import.clicked.connect(self._import_json)
        tool_row.addWidget(self.btn_import)

        self.btn_export = QPushButton("💾 导出词表...", self)
        self.btn_export.setObjectName("btn_glossary_export")
        self.btn_export.clicked.connect(self._export_json)
        tool_row.addWidget(self.btn_export)
        root.addLayout(tool_row)

        # Rules table
        self.table = QTableWidget(0, 5, self)
        self.table.setObjectName("tbl_glossary_rules")
        self.table.setHorizontalHeaderLabels(["启用", "翻译方向", "原词（说出口的词）", "指定译法（必须翻成的词）", "备注说明"])
        self.table.verticalHeader().setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setFont(make_bilingual_font(10))
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.table.itemChanged.connect(lambda _item: self._on_table_changed())
        root.addWidget(self.table, 1)

        # Live test matcher preview
        grp_test = QGroupBox("🔍 实时试测效果（输入一句话，马上看哪些词命中了规则）", self)
        test_lay = QVBoxLayout(grp_test)

        in_row = QHBoxLayout()
        self.combo_test_dir = QComboBox(grp_test)
        self.combo_test_dir.setObjectName("combo_glossary_test_dir")
        self.combo_test_dir.currentIndexChanged.connect(lambda _i: self._update_test_preview())
        in_row.addWidget(self.combo_test_dir)

        self.edit_test_input = QLineEdit(grp_test)
        self.edit_test_input.setObjectName("edit_glossary_test_input")
        self.edit_test_input.setFont(make_bilingual_font(10))
        self.edit_test_input.setText("请把仰光的型号A200确认单和清关费发过来")
        self.edit_test_input.textChanged.connect(lambda _t: self._update_test_preview())
        in_row.addWidget(self.edit_test_input, 1)
        test_lay.addLayout(in_row)

        self.lbl_test_output = QLabel("", grp_test)
        self.lbl_test_output.setObjectName("lbl_glossary_test_output")
        self.lbl_test_output.setWordWrap(True)
        self.lbl_test_output.setFont(make_bilingual_font(10))
        self.lbl_test_output.setStyleSheet("color: #34D399; padding: 4px 2px;")
        test_lay.addWidget(self.lbl_test_output)
        root.addWidget(grp_test)

        # Bottom action buttons
        bottom = QHBoxLayout()
        self.lbl_path = QLabel("", self)
        self.lbl_path.setObjectName("lbl_glossary_path")
        self.lbl_path.setStyleSheet("color: #64748B; font-size: 11px;")
        bottom.addWidget(self.lbl_path, 1)

        self.btn_cancel = QPushButton("取消", self)
        self.btn_cancel.setObjectName("btn_glossary_cancel")
        self.btn_cancel.clicked.connect(self.reject)
        bottom.addWidget(self.btn_cancel)

        self.btn_apply_save = QPushButton("✅ 保存并生效", self)
        self.btn_apply_save.setObjectName("btn_glossary_save")
        self.btn_apply_save.setStyleSheet("background-color: #059669; border-color: #10B981; color: #FFFFFF;")
        self.btn_apply_save.clicked.connect(self._apply_and_save)
        bottom.addWidget(self.btn_apply_save)
        root.addLayout(bottom)

    def _load_from_store(self, store: GlossaryStore) -> None:
        self._populating = True
        try:
            entries = store.list_entries()
            self._direction_items = self._build_direction_items(entries)
            self.table.setRowCount(0)
            for entry in entries:
                self._insert_entry_row(entry)
        finally:
            self._populating = False

    def _insert_entry_row(self, entry: GlossaryEntry) -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)

        chk_wrap = QWidget(self.table)
        chk_lay = QHBoxLayout(chk_wrap)
        chk_lay.setContentsMargins(0, 0, 0, 0)
        chk_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk = QCheckBox(chk_wrap)
        chk.setChecked(bool(entry.enabled))
        chk.toggled.connect(lambda _v: self._on_table_changed())
        chk_lay.addWidget(chk)
        self.table.setCellWidget(row, 0, chk_wrap)

        combo = QComboBox(self.table)
        for val, label in self._direction_items:
            combo.addItem(label, val)
        norm_dir = entry.normalized_direction()
        idx = combo.findData(norm_dir)
        if idx < 0 and norm_dir:
            combo.addItem(norm_dir, norm_dir)
            idx = combo.findData(norm_dir)
        combo.setCurrentIndex(idx if idx >= 0 else 0)
        combo.currentIndexChanged.connect(lambda _i: self._on_table_changed())
        self.table.setCellWidget(row, 1, combo)

        src_item = QTableWidgetItem(entry.src_term)
        src_item.setFont(make_bilingual_font(10))
        self.table.setItem(row, 2, src_item)

        tgt_item = QTableWidgetItem(entry.tgt_term)
        tgt_item.setFont(make_bilingual_font(10))
        self.table.setItem(row, 3, tgt_item)

        note_item = QTableWidgetItem(entry.note)
        self.table.setItem(row, 4, note_item)
        return row

    def _collect_entries(self) -> list[GlossaryEntry]:
        default_dir = make_glossary_direction(self._local_lang, self._remote_lang)
        entries: list[GlossaryEntry] = []
        for row in range(self.table.rowCount()):
            chk_wrap = self.table.cellWidget(row, 0)
            enabled = True
            if chk_wrap is not None:
                chk = chk_wrap.findChild(QCheckBox)
                if chk is not None:
                    enabled = chk.isChecked()
            combo = self.table.cellWidget(row, 1)
            direction = combo.currentData() if isinstance(combo, QComboBox) else default_dir

            src_item = self.table.item(row, 2)
            tgt_item = self.table.item(row, 3)
            note_item = self.table.item(row, 4)
            src = src_item.text().strip() if src_item else ""
            tgt = tgt_item.text().strip() if tgt_item else ""
            note = note_item.text().strip() if note_item else ""
            if src and tgt:
                entries.append(
                    GlossaryEntry(
                        src_term=src,
                        tgt_term=tgt,
                        direction=str(direction),
                        enabled=enabled,
                        note=note,
                    )
                )
        return entries

    def _on_table_changed(self) -> None:
        if not self._populating:
            self._update_test_preview()

    def _add_rule_row(self) -> None:
        self._populating = True
        try:
            default_dir = make_glossary_direction(self._local_lang, self._remote_lang)
            row = self._insert_entry_row(
                GlossaryEntry(src_term="", tgt_term="", direction=default_dir, enabled=True, note="")
            )
        finally:
            self._populating = False
        self.table.selectRow(row)
        item = self.table.item(row, 2)
        if item is not None:
            self.table.editItem(item)

    def _delete_selected_rows(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()}, reverse=True)
        for row in rows:
            self.table.removeRow(row)
        self._update_test_preview()

    def _reset_defaults(self) -> None:
        if {self._local_lang, self._remote_lang} == {"zh", "my"}:
            temp_store = GlossaryStore()
            temp_store.reset_defaults()
        else:
            temp_store = GlossaryStore(entries=[])
        self._load_from_store(temp_store)
        self._update_test_preview()

    def _import_json(self) -> None:
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "导入术语表 JSON",
            str(self._glossary_path.parent),
            "JSON 词表 (*.json);;所有文件 (*.*)",
        )
        if not path_str:
            return
        loaded = GlossaryStore.load_json(Path(path_str))
        self._load_from_store(loaded)
        self._update_test_preview()

    def _export_json(self) -> None:
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "导出术语表 JSON",
            str(self._glossary_path),
            "JSON 词表 (*.json);;所有文件 (*.*)",
        )
        if not path_str:
            return
        temp = GlossaryStore(self._collect_entries())
        temp.save_json(Path(path_str))
        QMessageBox.information(self, "导出成功", f"术语表已保存到：\n{path_str}")

    def _update_test_preview(self) -> None:
        text = self.edit_test_input.text().strip()
        if not text:
            self.lbl_test_output.setText("试测结果：（请在上方输入一句话）")
            return
        temp = GlossaryStore(self._collect_entries())
        default_dir = make_glossary_direction(self._local_lang, self._remote_lang)
        direction = normalize_glossary_direction(
            str(self.combo_test_dir.currentData() or default_dir)
        )
        dir_label = self.combo_test_dir.currentText() or direction

        if direction == GlossaryDirection.MY_ASR_FIX.value:
            fixed, hits = temp.apply_myanmar_asr_corrections(text)
            if not hits:
                self.lbl_test_output.setText("未命中「缅语听错纠正（缅→缅）」规则。")
                return
            self.lbl_test_output.setText(
                f"纠错后缅文预览：{fixed}\n✅ 命中 ({len(hits)} 条)：{', '.join(hits)}"
            )
            return

        if direction == default_dir or direction == GlossaryDirection.ZH_TO_MY.value:
            masked, anchor_map = temp.protect_terms(text, direction)
            if anchor_map:
                restored, hits, _ = temp.apply_protected_terms(masked, anchor_map)
                self.lbl_test_output.setText(
                    f"保护后预览：{restored}\n✅ 命中 ({len(hits)} 条)：{', '.join(hits)}"
                )
                return

        replaced, hits = temp.apply_boundary_replacements(text, direction)
        if not hits:
            self.lbl_test_output.setText(f"未命中「{dir_label}」术语规则。")
            return
        self.lbl_test_output.setText(
            f"替换后预览：{replaced}\n✅ 命中 ({len(hits)} 条)：{', '.join(hits)}"
        )

    def _apply_and_save(self) -> None:
        entries = self._collect_entries()
        self._glossary.set_entries(entries)
        self._glossary.save_json(self._glossary_path)
        self.glossary_applied.emit()
        self.accept()
