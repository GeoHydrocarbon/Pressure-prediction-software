"""Interactive dialog for batch-exporting selected wells and well curves."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from .preferences import load_preferences, save_preferences
from .ui_style import WindowBoundsGuard
from .well_export import (
    ALIGN_MODE_CHOICES,
    EXPORT_FORMAT_CHOICES,
    export_well_curves,
    list_exportable_curves,
    sanitize_filename,
)


class WellCurveExportDialog(QDialog):
    """Batch-export selected wells and curves to CSV, Excel, or LAS 2.0."""

    def __init__(
        self,
        project: Any,
        wells: Sequence[Mapping[str, Any]],
        parent: QWidget | None = None,
        *,
        preselect_wells: Sequence[str] | None = None,
        preselect_curves: Sequence[str] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("批量导出井测井曲线")
        self.resize(860, 620)
        self.project = project
        self.wells = list(wells)
        self._preselect_curves = set(preselect_curves) if preselect_curves is not None else None
        self._curve_checked_state: dict[str, bool] = {}
        self.last_result: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        banner = QLabel(
            "自由勾选需要导出的井与曲线（支持原始测井曲线、机器学习预测压力/压力系数、Eaton 曲线、岩石物理及盆模曲线）。"
            "默认按精确深度并集对齐，不做隐式插值，也不覆盖任何原始数据文件。"
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; "
            "padding: 6px 10px; color: #334155;"
        )
        root.addWidget(banner)

        # ---- Top Splitter: Wells (left) & Curves (right) ----
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left pane: Wells
        well_box = QGroupBox("1. 选择要导出的井")
        well_lay = QVBoxLayout(well_box)
        well_lay.setSpacing(6)
        w_top = QHBoxLayout()
        self.well_search = QLineEdit()
        self.well_search.setPlaceholderText("筛选井名…")
        self.well_search.setClearButtonEnabled(True)
        self.well_count_lbl = QLabel("")
        self.well_count_lbl.setStyleSheet("color: #2563EB; font-weight: 600;")
        w_top.addWidget(self.well_search, 1)
        w_top.addWidget(self.well_count_lbl)
        well_lay.addLayout(w_top)

        w_btns = QHBoxLayout()
        for text, cb in (
            ("全选", lambda: self._set_all_wells(True)),
            ("全不选", lambda: self._set_all_wells(False)),
            ("反选", self._invert_wells),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(cb)
            w_btns.addWidget(btn)
        w_btns.addStretch()
        well_lay.addLayout(w_btns)

        self.well_list = QListWidget()
        well_lay.addWidget(self.well_list, 1)
        splitter.addWidget(well_box)

        # Right pane: Curves
        curve_box = QGroupBox("2. 选择要导出的曲线（深度自动包含）")
        curve_lay = QVBoxLayout(curve_box)
        curve_lay.setSpacing(6)
        c_top = QHBoxLayout()
        self.curve_search = QLineEdit()
        self.curve_search.setPlaceholderText("筛选曲线名…")
        self.curve_search.setClearButtonEnabled(True)
        self.curve_count_lbl = QLabel("")
        self.curve_count_lbl.setStyleSheet("color: #2563EB; font-weight: 600;")
        c_top.addWidget(self.curve_search, 1)
        c_top.addWidget(self.curve_count_lbl)
        curve_lay.addLayout(c_top)

        c_btns = QHBoxLayout()
        for text, cb in (
            ("全选", lambda: self._set_curves_by_filter("all")),
            ("仅常规测井", lambda: self._set_curves_by_filter("logs")),
            ("仅压力/预测", lambda: self._set_curves_by_filter("pressure")),
            ("全不选", lambda: self._set_curves_by_filter("none")),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(cb)
            c_btns.addWidget(btn)
        c_btns.addStretch()
        curve_lay.addLayout(c_btns)

        self.curve_list = QListWidget()
        curve_lay.addWidget(self.curve_list, 1)
        splitter.addWidget(curve_box)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 5)
        root.addWidget(splitter, 1)

        # ---- Export Options ----
        opt_box = QGroupBox("3. 导出格式与对齐设置")
        opt_form = QFormLayout(opt_box)
        opt_form.setSpacing(6)

        self.format_combo = QComboBox()
        for key, label in EXPORT_FORMAT_CHOICES:
            self.format_combo.addItem(label, key)
        opt_form.addRow("导出方式", self.format_combo)

        self.align_combo = QComboBox()
        for key, label in ALIGN_MODE_CHOICES:
            self.align_combo.addItem(label, key)
        opt_form.addRow("深度对齐方式", self.align_combo)

        row_misc = QHBoxLayout()
        self.null_combo = QComboBox()
        self.null_combo.setEditable(True)
        self.null_combo.addItems(["", "-999.25", "-9999"])
        self.null_combo.setItemText(0, "")
        self.null_combo.lineEdit().setPlaceholderText("留空（默认空值）")
        self.null_combo.setMinimumWidth(130)
        row_misc.addWidget(QLabel("空值标记："))
        row_misc.addWidget(self.null_combo)
        row_misc.addSpacing(12)

        self.depth_filter_cb = QCheckBox("限定深度段 (m)：")
        self.depth_min_spin = QDoubleSpinBox()
        self.depth_min_spin.setRange(0.0, 20000.0)
        self.depth_min_spin.setDecimals(2)
        self.depth_min_spin.setValue(0.0)
        self.depth_max_spin = QDoubleSpinBox()
        self.depth_max_spin.setRange(0.0, 20000.0)
        self.depth_max_spin.setDecimals(2)
        self.depth_max_spin.setValue(5000.0)
        self.depth_min_spin.setEnabled(False)
        self.depth_max_spin.setEnabled(False)
        row_misc.addWidget(self.depth_filter_cb)
        row_misc.addWidget(self.depth_min_spin)
        row_misc.addWidget(QLabel("~"))
        row_misc.addWidget(self.depth_max_spin)
        row_misc.addStretch()
        opt_form.addRow("空值与井段", row_misc)

        cb_row = QHBoxLayout()
        self.canonical_units_cb = QCheckBox("统一已知物理单位（m / us/ft / g/cc / MPa）")
        self.canonical_units_cb.setChecked(True)
        self.unit_row_cb = QCheckBox("第 2 行输出单位行")
        self.unit_row_cb.setChecked(False)
        self.well_col_cb = QCheckBox("包含井名列 (Well)")
        self.well_col_cb.setChecked(True)
        cb_row.addWidget(self.canonical_units_cb)
        cb_row.addWidget(self.unit_row_cb)
        cb_row.addWidget(self.well_col_cb)
        cb_row.addStretch()
        opt_form.addRow("附加选项", cb_row)

        path_row = QHBoxLayout()
        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText("请选择导出目录或目标文件路径…")
        self.browse_btn = QPushButton("选择目录…")
        path_row.addWidget(self.target_edit, 1)
        path_row.addWidget(self.browse_btn)
        opt_form.addRow("输出位置", path_row)

        root.addWidget(opt_box)

        # ---- Footer Buttons ----
        footer = QHBoxLayout()
        self.summary_lbl = QLabel("")
        self.summary_lbl.setStyleSheet("color: #475569; font-size: 11px;")
        footer.addWidget(self.summary_lbl, 1)
        self.export_btn = QPushButton("开始导出")
        self.export_btn.setDefault(True)
        self.cancel_btn = QPushButton("取消")
        footer.addWidget(self.export_btn)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

        # Populate initial wells
        pre_w = set(preselect_wells) if preselect_wells else None
        self.well_list.blockSignals(True)
        for well in self.wells:
            wname = str(well.get("name", ""))
            n_curves = len(list_exportable_curves([well]))
            item = QListWidgetItem(f"{wname}  ({n_curves} 条深度曲线)")
            item.setData(Qt.ItemDataRole.UserRole, wname)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = (pre_w is None and n_curves > 0) or (pre_w is not None and wname in pre_w)
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.well_list.addItem(item)
        self.well_list.blockSignals(False)

        # Default export path from preferences
        prefs = load_preferences()
        init_dir = prefs.get("last_export_dir", "")
        if init_dir and Path(init_dir).is_dir():
            self.target_edit.setText(str(Path(init_dir)))
        elif self.project is not None and hasattr(self.project, "resolve"):
            default_dir = Path(self.project.resolve(self.project.settings.get("output_dir", "outputs"))) / "exported_wells"
            self.target_edit.setText(str(default_dir))

        # Wire signals
        self.well_search.textChanged.connect(self._filter_well_list)
        self.curve_search.textChanged.connect(self._filter_curve_list)
        self.well_list.itemChanged.connect(self._on_wells_changed)
        self.curve_list.itemChanged.connect(self._on_curves_changed)
        self.format_combo.currentIndexChanged.connect(self._sync_format_controls)
        self.depth_filter_cb.toggled.connect(self._sync_depth_controls)
        self.browse_btn.clicked.connect(self._browse_target)
        self.export_btn.clicked.connect(self._run_export)
        self.cancel_btn.clicked.connect(self.reject)

        self._rebuild_curve_list(initial=True)
        self._sync_format_controls()
        self._update_counts()
        self.screen_guard = WindowBoundsGuard(self)

    # ---- Selection helpers ----
    def selected_wells(self) -> list[str]:
        out = []
        for i in range(self.well_list.count()):
            it = self.well_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(str(it.data(Qt.ItemDataRole.UserRole)))
        return out

    def selected_curves(self) -> list[str]:
        out = []
        for i in range(self.curve_list.count()):
            it = self.curve_list.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(str(it.data(Qt.ItemDataRole.UserRole)))
        return out

    def _set_all_wells(self, state: bool) -> None:
        self.well_list.blockSignals(True)
        chk = Qt.CheckState.Checked if state else Qt.CheckState.Unchecked
        for i in range(self.well_list.count()):
            it = self.well_list.item(i)
            if not it.isHidden():
                it.setCheckState(chk)
        self.well_list.blockSignals(False)
        self._on_wells_changed()

    def _invert_wells(self) -> None:
        self.well_list.blockSignals(True)
        for i in range(self.well_list.count()):
            it = self.well_list.item(i)
            if not it.isHidden():
                it.setCheckState(
                    Qt.CheckState.Unchecked if it.checkState() == Qt.CheckState.Checked else Qt.CheckState.Checked
                )
        self.well_list.blockSignals(False)
        self._on_wells_changed()

    def _set_curves_by_filter(self, mode: str) -> None:
        self.curve_list.blockSignals(True)
        for i in range(self.curve_list.count()):
            it = self.curve_list.item(i)
            if it.isHidden():
                continue
            meta = it.data(Qt.ItemDataRole.UserRole + 1) or {}
            cname = str(meta.get("name", ""))
            role = str(meta.get("role", "curve"))
            if mode == "all":
                val = True
            elif mode == "none":
                val = False
            elif mode == "logs":
                val = role not in ("prediction", "derived", "measurement")
            else:
                low = cname.lower()
                val = (
                    role in ("prediction", "derived", "measurement")
                    or "压力" in cname
                    or low.startswith("pp")
                    or "eaton" in low
                )
            it.setCheckState(Qt.CheckState.Checked if val else Qt.CheckState.Unchecked)
            self._curve_checked_state[cname] = val
        self.curve_list.blockSignals(False)
        self._update_counts()

    def _filter_well_list(self, text: str) -> None:
        q = text.strip().lower()
        for i in range(self.well_list.count()):
            it = self.well_list.item(i)
            wname = str(it.data(Qt.ItemDataRole.UserRole) or "")
            it.setHidden(bool(q) and q not in wname.lower())

    def _filter_curve_list(self, text: str) -> None:
        q = text.strip().lower()
        for i in range(self.curve_list.count()):
            it = self.curve_list.item(i)
            cname = str(it.data(Qt.ItemDataRole.UserRole) or "")
            it.setHidden(bool(q) and q not in cname.lower())

    def _on_wells_changed(self, *_) -> None:
        self._rebuild_curve_list(initial=False)
        self._update_counts()

    def _on_curves_changed(self, item: QListWidgetItem) -> None:
        cname = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if cname:
            self._curve_checked_state[cname] = item.checkState() == Qt.CheckState.Checked
        self._update_counts()

    def _rebuild_curve_list(self, *, initial: bool) -> None:
        sel_w = self.selected_wells()
        curves = list_exportable_curves(self.wells, sel_w if sel_w else None)
        n_sel = len(sel_w) if sel_w else len(self.wells)
        self.curve_list.blockSignals(True)
        self.curve_list.clear()
        for rec in curves:
            cname = rec["name"]
            unit_txt = f" [{rec['unit']}]" if rec["unit"] else ""
            role_tag = {
                "prediction": " · 预测",
                "derived": " · 派生",
                "measurement": " · 实测点",
            }.get(rec["role"], "")
            label = f"{cname}{unit_txt}{role_tag}  ({rec['well_count']}/{n_sel} 井)"
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, cname)
            it.setData(Qt.ItemDataRole.UserRole + 1, rec)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            if initial and self._preselect_curves is not None:
                checked = cname in self._preselect_curves
            elif cname in self._curve_checked_state:
                checked = self._curve_checked_state[cname]
            else:
                checked = True
            self._curve_checked_state[cname] = checked
            it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.curve_list.addItem(it)
        self.curve_list.blockSignals(False)
        self._filter_curve_list(self.curve_search.text())

    def _update_counts(self) -> None:
        w_sel = len(self.selected_wells())
        c_sel = len(self.selected_curves())
        self.well_count_lbl.setText(f"已选 {w_sel} / {self.well_list.count()} 口井")
        self.curve_count_lbl.setText(f"已选 {c_sel} / {self.curve_list.count()} 条曲线")
        self.export_btn.setEnabled(w_sel > 0 and c_sel > 0)
        fmt = self.format_combo.currentData() or "per_well_csv"
        fmt_desc = {
            "per_well_csv": f"将生成最多 {w_sel} 个 CSV 文件（每井 1 个）",
            "per_well_xlsx": f"将生成最多 {w_sel} 个 Excel 文件（每井 1 个）",
            "merged_csv": f"将合并 {w_sel} 口井至 1 个多井 CSV 文件",
            "merged_xlsx_sheets": f"将合并 {w_sel} 口井至 1 个 Excel 文件（每井 1 个工作表）",
            "per_well_las": f"将生成最多 {w_sel} 个标准 LAS 2.0 文件（每井 1 个）",
        }.get(fmt, "")
        self.summary_lbl.setText(fmt_desc)

    def _is_folder_mode(self) -> bool:
        return (self.format_combo.currentData() or "per_well_csv") in (
            "per_well_csv",
            "per_well_xlsx",
            "per_well_las",
        )

    def _sync_format_controls(self, *_) -> None:
        fmt = self.format_combo.currentData() or "per_well_csv"
        is_folder = self._is_folder_mode()
        is_las = fmt == "per_well_las"
        is_merged_csv = fmt == "merged_csv"
        self.browse_btn.setText("选择目录…" if is_folder else "选择文件…")
        self.unit_row_cb.setEnabled(not is_las)
        self.well_col_cb.setEnabled(not is_las and not is_merged_csv)
        if is_merged_csv:
            self.well_col_cb.setChecked(True)
        if is_las and not self.null_combo.currentText().strip():
            self.null_combo.setCurrentText("-999.25")
        # Adapt default target path cleanly between folder and file
        cur = self.target_edit.text().strip()
        if cur:
            p = Path(cur)
            if is_folder and p.suffix.lower() in (".csv", ".xlsx", ".las"):
                self.target_edit.setText(str(p.parent))
            elif not is_folder:
                want_ext = ".csv" if fmt == "merged_csv" else ".xlsx"
                if p.suffix.lower() != want_ext:
                    base_dir = p.parent if p.suffix else p
                    sel_w = self.selected_wells()
                    stem = sanitize_filename(sel_w[0]) + "_curves" if len(sel_w) == 1 else "exported_well_curves"
                    self.target_edit.setText(str(base_dir / f"{stem}{want_ext}"))
        self._update_counts()

    def _sync_depth_controls(self, checked: bool) -> None:
        self.depth_min_spin.setEnabled(checked)
        self.depth_max_spin.setEnabled(checked)

    def _browse_target(self) -> None:
        fmt = self.format_combo.currentData() or "per_well_csv"
        cur = self.target_edit.text().strip()
        start_dir = str(Path(cur).parent if (cur and Path(cur).suffix) else (cur or Path.cwd()))
        if self._is_folder_mode():
            chosen = QFileDialog.getExistingDirectory(self, "选择导出目录", start_dir)
            if chosen:
                self.target_edit.setText(chosen)
        elif fmt == "merged_csv":
            chosen, _ = QFileDialog.getSaveFileName(self, "保存合并 CSV 文件", cur or start_dir, "CSV 表格 (*.csv)")
            if chosen:
                self.target_edit.setText(chosen)
        else:
            chosen, _ = QFileDialog.getSaveFileName(self, "保存合并 Excel 文件", cur or start_dir, "Excel 工作簿 (*.xlsx)")
            if chosen:
                self.target_edit.setText(chosen)

    def collect_options(self) -> dict[str, Any]:
        return {
            "wells": self.selected_wells(),
            "curves": self.selected_curves(),
            "target": self.target_edit.text().strip(),
            "export_format": self.format_combo.currentData() or "per_well_csv",
            "align_mode": self.align_combo.currentData() or "union",
            "canonical_units": self.canonical_units_cb.isChecked(),
            "include_well_column": self.well_col_cb.isChecked(),
            "include_unit_row": self.unit_row_cb.isChecked(),
            "null_value": self.null_combo.currentText().strip(),
            "depth_min": self.depth_min_spin.value() if self.depth_filter_cb.isChecked() else None,
            "depth_max": self.depth_max_spin.value() if self.depth_filter_cb.isChecked() else None,
        }

    def _run_export(self) -> None:
        opts = self.collect_options()
        if not opts["target"]:
            QMessageBox.warning(self, "请选择输出位置", "请先选择导出目录或目标文件路径。")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            result = export_well_curves(
                self.project,
                self.wells,
                opts["wells"],
                opts["curves"],
                opts["target"],
                export_format=opts["export_format"],
                align_mode=opts["align_mode"],
                canonical_units=opts["canonical_units"],
                include_well_column=opts["include_well_column"],
                include_unit_row=opts["include_unit_row"],
                null_value=opts["null_value"],
                depth_min=opts["depth_min"],
                depth_max=opts["depth_max"],
            )
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "导出失败", str(exc))
            return
        QApplication.restoreOverrideCursor()

        self.last_result = result
        out_dir = Path(opts["target"]) if self._is_folder_mode() else Path(opts["target"]).parent
        prefs = load_preferences()
        prefs["last_export_dir"] = str(out_dir)
        save_preferences(prefs)

        msg_lines = [
            f"导出完成！共导出 {len(result['exported_wells'])} 口井、{len(result['files'])} 个文件、{result['total_rows']} 行数据。",
            f"输出位置：{out_dir}",
        ]
        if result["skipped_wells"]:
            skipped_txt = "；".join(f"{w}（{r}）" for w, r in result["skipped_wells"][:5])
            msg_lines.append(f"跳过 {len(result['skipped_wells'])} 口井：{skipped_txt}")
        if result["warnings"]:
            msg_lines.append("提示：" + "；".join(result["warnings"][:3]))

        box = QMessageBox(self)
        box.setWindowTitle("测井曲线导出完成")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("\n".join(msg_lines))
        open_btn = box.addButton("打开输出目录", QMessageBox.ButtonRole.ActionRole)
        box.addButton("确定", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() == open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(out_dir)))
        self.accept()
