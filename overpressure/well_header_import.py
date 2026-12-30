"""Petrel-style 2-tab (File + List) batch well header & coordinate importer."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .ui_style import Card, WindowBoundsGuard
from .universal_table import is_excel_file, read_universal_table


_LENGTH_UNITS: tuple[tuple[str, float], ...] = (
    ("m", 1.0),
    ("km", 1000.0),
    ("ft", 0.3048),
)
_LENGTH_FACTORS = dict(_LENGTH_UNITS)

_WELL_TYPES: tuple[str, ...] = ("", "直井", "斜井", "水平井", "探井", "评价井", "开发井", "设计井")

_FILE_ATTR_CHOICES: tuple[tuple[str, str], ...] = (
    ("skip", "skip"),
    ("name", "Name (井名)"),
    ("x", "X (东坐标)"),
    ("y", "Y (北坐标)"),
    ("max_md", "Max MD (完钻深度)"),
    ("kb", "KB (补心海拔)"),
    ("well_type", "Well Type (井型)"),
    ("notes", "Notes (备注)"),
)
_FILE_ATTR_LABEL_TO_KEY = {label: key for key, label in _FILE_ATTR_CHOICES}
_FILE_ATTR_KEY_TO_LABEL = {key: label for key, label in _FILE_ATTR_CHOICES}

_HEADER_ALIASES: dict[str, set[str]] = {
    "name": {"name", "well", "wellname", "wellid", "uwi", "井", "井名", "井号"},
    "x": {"x", "xcoord", "east", "easting", "utm_x", "utmx", "东坐标", "x坐标", "横坐标"},
    "y": {"y", "ycoord", "north", "northing", "utm_y", "utmy", "北坐标", "y坐标", "纵坐标"},
    "max_md": {"maxmd", "td", "md", "totaldepth", "maxdepth", "完钻井深", "完钻深度", "最大井深", "井深"},
    "kb": {"kb", "kbm", "kellybushing", "elevation", "elev", "补心", "补心海拔", "海拔"},
    "well_type": {"welltype", "type", "井型", "井别"},
    "notes": {"notes", "note", "remark", "remarks", "comment", "备注", "说明"},
}


def _norm_key(text: str) -> str:
    return "".join(ch for ch in str(text or "").strip().lower() if ch not in " _-()（）")


def infer_well_header_attr(header: str, sample_values: pd.Series | None = None) -> str:
    nk = _norm_key(header)
    for attr_key, aliases in _HEADER_ALIASES.items():
        if nk in aliases:
            return attr_key
    return "skip"


class _PasteableWellListTable(QTableWidget):
    """Spreadsheet-like table supporting Ctrl+V multi-cell paste starting at row 1 (below Unit row)."""

    pasted = None

    def keyPressEvent(self, event):
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste_from_clipboard()
            return
        super().keyPressEvent(event)

    def paste_from_clipboard(self) -> int:
        text = QApplication.clipboard().text()
        if not text:
            return 0
        lines = [ln for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n") if ln.strip()]
        if not lines:
            return 0
        start_row = max(self.currentRow(), 1)
        start_col = max(self.currentColumn(), 0)
        needed_rows = start_row + len(lines)
        if needed_rows > self.rowCount():
            self.setRowCount(needed_rows)
            self._refresh_row_headers()
        self.blockSignals(True)
        for r_off, line in enumerate(lines):
            cells = line.split("\t") if "\t" in line else line.split(",")
            for c_off, val in enumerate(cells):
                col = start_col + c_off
                if col >= self.columnCount():
                    break
                self.setItem(start_row + r_off, col, QTableWidgetItem(val.strip()))
        self.blockSignals(False)
        if callable(self.pasted):
            self.pasted()
        return len(lines)

    def _refresh_row_headers(self) -> None:
        self.setVerticalHeaderLabels(["Unit", *[str(i) for i in range(1, self.rowCount())]])


class WellHeaderImportDialog(QDialog):
    """Batch create/update wells and wellhead coordinates via File (Attr/Unit preview) or List paste."""

    def __init__(self, parent: QWidget | None = None, existing_wells: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("批量建井与井头信息导入 (Well Import)")
        self.resize(940, 680)
        self._existing_wells = set(existing_wells or [])
        self._file_df: pd.DataFrame = pd.DataFrame()
        self._file_headers: list[str] = []
        self._file_attr_combos: list[QComboBox] = []
        self._file_unit_combos: list[QComboBox] = []
        self._syncing = False
        self._result_wells: list[dict[str, Any]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_file_tab()
        self._build_list_tab()

        # Bottom live diagnostic log (matches reference screenshot)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(92)
        self.log_box.setStyleSheet(
            "QPlainTextEdit { background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; "
            "font-size: 11px; color: #334155; padding: 4px 6px; }"
        )
        root.addWidget(self.log_box)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.load_btn = QPushButton("导入 / 建井 (Load)")
        self.load_btn.setDefault(True)
        self.load_btn.setMinimumWidth(140)
        self.close_btn = QPushButton("关闭 (Close)")
        self.close_btn.setMinimumWidth(110)
        btn_row.addWidget(self.load_btn)
        btn_row.addSpacing(12)
        btn_row.addWidget(self.close_btn)
        btn_row.addStretch()
        root.addLayout(btn_row)

        self.tabs.currentChanged.connect(lambda *_: self._refresh_diagnostics())
        self.load_btn.clicked.connect(self._on_load_clicked)
        self.close_btn.clicked.connect(self.reject)

        self._refresh_diagnostics()
        self.screen_guard = WindowBoundsGuard(self)

    # ---- Tab 1: File ----
    def _build_file_tab(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        card = Card()
        grid = QGridLayout(card)
        grid.setSpacing(6)

        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("选择井头/井口坐标表（支持 .txt / .csv / .dat / .xlsx / .xls）…")
        self.browse_btn = QPushButton("浏览 (Browse)…")
        grid.addWidget(QLabel("井头文件 (Well File):"), 0, 0)
        grid.addWidget(self.file_path_edit, 0, 1, 1, 3)
        grid.addWidget(self.browse_btn, 0, 4)

        self.sep_combo = QComboBox()
        for label, val in (
            ("自动识别 (Auto)", "auto"),
            ("空格 / 空白 (Space)", "whitespace"),
            ("制表符 (Tab)", "\t"),
            ("逗号 (,)", ","),
            ("分号 (;)", ";"),
            ("竖线 (|)", "|"),
        ):
            self.sep_combo.addItem(label, val)

        self.skip_row_spin = QSpinBox()
        self.skip_row_spin.setRange(0, 100000)
        self.skip_row_spin.setValue(0)
        self.skip_row_spin.setKeyboardTracking(False)
        self.skip_row_spin.setToolTip("跳过文件前 N 行注释或冗余表头（0 = 从第 1 行开始作为表头/数据）")

        grid.addWidget(QLabel("分隔符 (Separator):"), 1, 0)
        grid.addWidget(self.sep_combo, 1, 1)
        grid.addWidget(QLabel("跳过行数 (Skip Row):"), 1, 2)
        grid.addWidget(self.skip_row_spin, 1, 3, 1, 2)

        self.x_shift_spin = QDoubleSpinBox()
        self.x_shift_spin.setRange(-1e9, 1e9)
        self.x_shift_spin.setDecimals(2)
        self.x_shift_spin.setValue(0.0)
        self.x_shift_spin.setSuffix(" m")

        self.y_shift_spin = QDoubleSpinBox()
        self.y_shift_spin.setRange(-1e9, 1e9)
        self.y_shift_spin.setDecimals(2)
        self.y_shift_spin.setValue(0.0)
        self.y_shift_spin.setSuffix(" m")

        grid.addWidget(QLabel("X 平移 (X Shift):"), 2, 0)
        grid.addWidget(self.x_shift_spin, 2, 1)
        grid.addWidget(QLabel("Y 平移 (Y Shift):"), 2, 2)
        grid.addWidget(self.y_shift_spin, 2, 3, 1, 2)

        self.encoding_combo = QComboBox()
        for label, val in (
            ("自动 (UTF-8 / GBK)", "auto"),
            ("UTF-8", "utf-8-sig"),
            ("GB18030 / GBK", "gb18030"),
            ("Latin-1", "latin-1"),
        ):
            self.encoding_combo.addItem(label, val)

        self.has_header_combo = QComboBox()
        self.has_header_combo.addItem("首行为列名（跳过 Skip Row 后的第 1 行）", True)
        self.has_header_combo.addItem("无表头（跳过 Skip Row 后全部为数据）", False)

        grid.addWidget(QLabel("编码 (Coding):"), 3, 0)
        grid.addWidget(self.encoding_combo, 3, 1)
        grid.addWidget(QLabel("表头模式:"), 3, 2)
        grid.addWidget(self.has_header_combo, 3, 3, 1, 2)
        lay.addWidget(card)

        self.file_table = QTableWidget(12, 8)
        self.file_table.setAlternatingRowColors(True)
        self.file_table.setHorizontalHeaderLabels([str(i) for i in range(1, 9)])
        self.file_table.setVerticalHeaderLabels(["Attr", "Unit", *[str(i) for i in range(1, 11)]])
        self.file_table.horizontalHeader().setDefaultSectionSize(128)
        self._init_empty_file_table()
        lay.addWidget(self.file_table, 1)

        self.browse_btn.clicked.connect(self._browse_file)
        self.file_path_edit.editingFinished.connect(self._reload_file_preview)
        self.sep_combo.currentIndexChanged.connect(self._reload_file_preview)
        self.skip_row_spin.valueChanged.connect(self._reload_file_preview)
        self.encoding_combo.currentIndexChanged.connect(self._reload_file_preview)
        self.has_header_combo.currentIndexChanged.connect(self._reload_file_preview)
        self.x_shift_spin.valueChanged.connect(lambda *_: self._refresh_diagnostics())
        self.y_shift_spin.valueChanged.connect(lambda *_: self._refresh_diagnostics())

        self.tabs.addTab(page, "文件导入 (File)")

    def _init_empty_file_table(self) -> None:
        self._file_attr_combos = []
        self._file_unit_combos = []
        for c in range(self.file_table.columnCount()):
            acb = self._make_file_attr_combo(c, "skip")
            ucb = self._make_file_unit_combo("skip")
            self._file_attr_combos.append(acb)
            self._file_unit_combos.append(ucb)
            self.file_table.setCellWidget(0, c, acb)
            self.file_table.setCellWidget(1, c, ucb)
        self.file_table.setRowHeight(0, 30)
        self.file_table.setRowHeight(1, 28)

    def _make_file_attr_combo(self, col_idx: int, attr_key: str) -> QComboBox:
        cb = QComboBox()
        for key, label in _FILE_ATTR_CHOICES:
            cb.addItem(label, key)
        cb.setCurrentIndex(max(0, cb.findData(attr_key)))
        cb.currentIndexChanged.connect(lambda _, idx=col_idx: self._on_file_attr_changed(idx))
        return cb

    def _make_file_unit_combo(self, attr_key: str) -> QComboBox:
        cb = QComboBox()
        self._populate_file_unit_combo(cb, attr_key)
        cb.currentIndexChanged.connect(lambda *_: self._refresh_diagnostics())
        return cb

    @staticmethod
    def _populate_file_unit_combo(cb: QComboBox, attr_key: str) -> None:
        cb.blockSignals(True)
        cb.clear()
        if attr_key in ("x", "y", "max_md", "kb"):
            for u, _ in _LENGTH_UNITS:
                cb.addItem(u, u)
            cb.setEnabled(True)
        else:
            cb.addItem("", "")
            cb.setEnabled(False)
        cb.blockSignals(False)

    def _on_file_attr_changed(self, col_idx: int) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            key = self._file_attr_combos[col_idx].currentData() or "skip"
            if key != "skip":
                for j, cb in enumerate(self._file_attr_combos):
                    if j != col_idx and cb.currentData() == key:
                        cb.blockSignals(True)
                        cb.setCurrentIndex(0)
                        cb.blockSignals(False)
                        self._populate_file_unit_combo(self._file_unit_combos[j], "skip")
            self._populate_file_unit_combo(self._file_unit_combos[col_idx], key)
            self._style_file_table()
        finally:
            self._syncing = False
        self._refresh_diagnostics()

    def _style_file_table(self) -> None:
        for c_idx, cb in enumerate(self._file_attr_combos):
            key = cb.currentData() or "skip"
            if key == "skip":
                cb.setStyleSheet("color: #64748B;")
                fg = QColor("#94A3B8")
            else:
                cb.setStyleSheet("color: #1D4ED8; font-weight: 600; background: #EFF6FF;")
                fg = QColor("#0F172A")
            for r in range(2, self.file_table.rowCount()):
                it = self.file_table.item(r, c_idx)
                if it is not None:
                    it.setForeground(fg)

    def _browse_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择井头文件",
            "",
            "井头表格 (*.csv *.txt *.dat *.xlsx *.xls);;所有文件 (*)",
        )
        if path:
            self.load_file(path)

    def load_file(self, path: str | Path) -> None:
        self.file_path_edit.setText(str(Path(path).resolve()))
        self._reload_file_preview()

    def _file_read_options(self) -> dict[str, Any]:
        skip = int(self.skip_row_spin.value())
        has_hdr = bool(self.has_header_combo.currentData())
        header_row = (skip + 1) if has_hdr else 0
        data_row = (skip + 2) if has_hdr else (skip + 1)
        return {
            "sheet_name": "",
            "header_row": header_row,
            "unit_row": 0,
            "data_row": data_row,
            "delimiter": self.sep_combo.currentData() or "auto",
            "encoding": self.encoding_combo.currentData() or "auto",
            "null_values": "-999.25, -9999",
        }

    def _reload_file_preview(self, *_) -> None:
        raw_path = self.file_path_edit.text().strip()
        if not raw_path:
            self._file_df = pd.DataFrame()
            self._file_headers = []
            self._refresh_diagnostics()
            return
        p = Path(raw_path)
        if not p.is_file():
            self.log_box.setPlainText(f"✗ 文件不存在：{p}")
            return
        opts = self._file_read_options()
        try:
            df, _ = read_universal_table(p, opts, nrows=None)
        except Exception as exc:
            self._file_df = pd.DataFrame()
            self.log_box.setPlainText(f"✗ 解析失败：{exc}（请尝试调整分隔符、跳过行数或编码）")
            return

        self._file_df = df.copy()
        self._file_headers = [str(c) for c in df.columns]
        preview_rows = min(len(df), 30)
        n_cols = len(self._file_headers)

        self._syncing = True
        try:
            self.file_table.clear()
            self.file_table.setColumnCount(n_cols)
            self.file_table.setRowCount(2 + preview_rows)
            self.file_table.setHorizontalHeaderLabels(
                [f"{i + 1}: {h}" for i, h in enumerate(self._file_headers)]
            )
            self.file_table.setVerticalHeaderLabels(["Attr", "Unit", *[str(i + 1) for i in range(preview_rows)]])
            self._file_attr_combos = []
            self._file_unit_combos = []

            used_attrs: set[str] = set()
            for c_idx, h in enumerate(self._file_headers):
                inferred = infer_well_header_attr(h, df[h] if not df.empty else None)
                if inferred in used_attrs:
                    inferred = "skip"
                elif inferred != "skip":
                    used_attrs.add(inferred)
                acb = self._make_file_attr_combo(c_idx, inferred)
                ucb = self._make_file_unit_combo(inferred)
                self._file_attr_combos.append(acb)
                self._file_unit_combos.append(ucb)
                self.file_table.setCellWidget(0, c_idx, acb)
                self.file_table.setCellWidget(1, c_idx, ucb)
                for r_idx in range(preview_rows):
                    v = df.iloc[r_idx, c_idx]
                    self.file_table.setItem(2 + r_idx, c_idx, QTableWidgetItem("" if pd.isna(v) else str(v)))
            self.file_table.setRowHeight(0, 30)
            self.file_table.setRowHeight(1, 28)
            for c_idx in range(n_cols):
                self.file_table.setColumnWidth(c_idx, max(125, min(175, len(self._file_headers[c_idx]) * 11 + 52)))
            self._style_file_table()
        finally:
            self._syncing = False
        self._refresh_diagnostics()

    # ---- Tab 2: List (Direct Paste / Manual Batch Table) ----
    def _build_list_tab(self) -> None:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(6)

        bar = QHBoxLayout()
        hint = QLabel("可直接从 Excel / WPS 复制多行井头数据，在下方表格按 Ctrl+V 粘贴（首行为单位与默认井型设置）。")
        hint.setWordWrap(True)
        bar.addWidget(hint, 1)
        for text, cb in (
            ("从剪贴板粘贴", self._paste_to_list),
            ("新增 5 行", lambda: self._append_list_rows(5)),
            ("删除选中行", self._delete_list_rows),
            ("清空数据", self._clear_list_rows),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(cb)
            bar.addWidget(btn)
        lay.addLayout(bar)

        self.list_table = _PasteableWellListTable(17, 7)
        self.list_table.setHorizontalHeaderLabels(["Name (井名)", "X", "Y", "Max MD", "KB", "Well Type (井型)", "Notes (备注)"])
        self.list_table.setVerticalHeaderLabels(["Unit", *[str(i) for i in range(1, 17)]])
        self.list_table.setAlternatingRowColors(True)
        self.list_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.list_table.pasted = self._refresh_diagnostics

        self._list_unit_combos: dict[int, QComboBox] = {}
        for col in (1, 2, 3, 4):
            ucb = QComboBox()
            for u, _ in _LENGTH_UNITS:
                ucb.addItem(u, u)
            ucb.currentIndexChanged.connect(lambda *_: self._refresh_diagnostics())
            self._list_unit_combos[col] = ucb
            self.list_table.setCellWidget(0, col, ucb)

        self.default_well_type_combo = QComboBox()
        for wt in _WELL_TYPES:
            self.default_well_type_combo.addItem(wt or "（默认不指定）", wt)
        self.default_well_type_combo.currentIndexChanged.connect(lambda *_: self._refresh_diagnostics())
        self.list_table.setCellWidget(0, 5, self.default_well_type_combo)

        for col in (0, 6):
            it = QTableWidgetItem("")
            it.setFlags(Qt.ItemFlag.ItemIsEnabled)
            self.list_table.setItem(0, col, it)

        self.list_table.setRowHeight(0, 30)
        self.list_table.itemChanged.connect(lambda *_: self._refresh_diagnostics())
        lay.addWidget(self.list_table, 1)

        self.tabs.addTab(page, "表格录入 / 粘贴 (List)")

    def _paste_to_list(self) -> None:
        if self.list_table.currentRow() < 1:
            self.list_table.setCurrentCell(1, 0)
        n = self.list_table.paste_from_clipboard()
        if n == 0:
            QMessageBox.information(self, "剪贴板为空", "请先在 Excel 或文本中复制井头数据行，再点击粘贴。")

    def _append_list_rows(self, count: int) -> None:
        self.list_table.setRowCount(self.list_table.rowCount() + count)
        self.list_table._refresh_row_headers()

    def _delete_list_rows(self) -> None:
        rows = sorted({idx.row() for idx in self.list_table.selectedIndexes() if idx.row() >= 1}, reverse=True)
        for r in rows:
            self.list_table.removeRow(r)
        if self.list_table.rowCount() < 2:
            self.list_table.setRowCount(2)
        self.list_table._refresh_row_headers()
        self._refresh_diagnostics()

    def _clear_list_rows(self) -> None:
        self.list_table.blockSignals(True)
        for r in range(1, self.list_table.rowCount()):
            for c in range(self.list_table.columnCount()):
                self.list_table.setItem(r, c, QTableWidgetItem(""))
        self.list_table.blockSignals(False)
        self._refresh_diagnostics()

    # ---- Parsing & Validation ----
    @staticmethod
    def _parse_float(val: Any) -> float | None:
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            return None
        s = str(val).strip()
        if not s:
            return None
        try:
            v = float(s)
            return v if np.isfinite(v) else None
        except ValueError:
            return None

    def collect_wells(self) -> tuple[list[dict[str, Any]], list[str]]:
        """Extract normalized well header records from the currently active tab."""
        warnings: list[str] = []
        records: list[dict[str, Any]] = []
        seen_names: set[str] = set()

        if self.tabs.currentIndex() == 0:
            if self._file_df.empty:
                return [], ["请先浏览选择一个井头数据文件（或切换到「表格录入 / 粘贴 (List)」页签直接粘贴）。"]
            col_map: dict[str, tuple[int, str]] = {}
            for idx, cb in enumerate(self._file_attr_combos):
                key = cb.currentData() or "skip"
                if key != "skip":
                    u = self._file_unit_combos[idx].currentData() or "m"
                    col_map[key] = (idx, str(u))
            if "name" not in col_map:
                return [], ["请在表格第 1 行 (Attr) 中为某一列指定「Name (井名)」。"]

            x_shift = float(self.x_shift_spin.value())
            y_shift = float(self.y_shift_spin.value())
            name_idx = col_map["name"][0]
            for r_idx in range(len(self._file_df)):
                raw_name = self._file_df.iloc[r_idx, name_idx]
                wname = "" if pd.isna(raw_name) else str(raw_name).strip()
                if not wname:
                    continue
                if wname in seen_names:
                    warnings.append(f"第 {r_idx + 1} 行井名 {wname} 重复，已保留首条。")
                    continue
                seen_names.add(wname)
                wh: dict[str, Any] = {}
                for field_key, target_key, shift in (
                    ("x", "x", x_shift),
                    ("y", "y", y_shift),
                    ("max_md", "max_md_m", 0.0),
                    ("kb", "kb_m", 0.0),
                ):
                    if field_key in col_map:
                        c_i, unit = col_map[field_key]
                        val = self._parse_float(self._file_df.iloc[r_idx, c_i])
                        if val is not None:
                            wh[target_key] = val * _LENGTH_FACTORS.get(unit, 1.0) + shift
                if "well_type" in col_map:
                    wt_raw = self._file_df.iloc[r_idx, col_map["well_type"][0]]
                    wt = "" if pd.isna(wt_raw) else str(wt_raw).strip()
                    if wt:
                        wh["well_type"] = wt
                notes = ""
                if "notes" in col_map:
                    n_raw = self._file_df.iloc[r_idx, col_map["notes"][0]]
                    notes = "" if pd.isna(n_raw) else str(n_raw).strip()
                records.append({"name": wname, "wellhead": wh, "notes": notes})
        else:
            fx = _LENGTH_FACTORS.get(str(self._list_unit_combos[1].currentData() or "m"), 1.0)
            fy = _LENGTH_FACTORS.get(str(self._list_unit_combos[2].currentData() or "m"), 1.0)
            fmd = _LENGTH_FACTORS.get(str(self._list_unit_combos[3].currentData() or "m"), 1.0)
            fkb = _LENGTH_FACTORS.get(str(self._list_unit_combos[4].currentData() or "m"), 1.0)
            default_wt = str(self.default_well_type_combo.currentData() or "").strip()

            for r in range(1, self.list_table.rowCount()):
                cells = [
                    (self.list_table.item(r, c).text().strip() if self.list_table.item(r, c) else "")
                    for c in range(7)
                ]
                if not any(cells):
                    continue
                wname = cells[0]
                if not wname:
                    warnings.append(f"第 {r} 行缺少井名，已忽略。")
                    continue
                if wname in seen_names:
                    warnings.append(f"第 {r} 行井名 {wname} 重复，已保留首条。")
                    continue
                seen_names.add(wname)
                wh = {}
                for raw_s, factor, key in ((cells[1], fx, "x"), (cells[2], fy, "y"), (cells[3], fmd, "max_md_m"), (cells[4], fkb, "kb_m")):
                    val = self._parse_float(raw_s)
                    if val is not None:
                        wh[key] = val * factor
                wt = cells[5] or default_wt
                if wt:
                    wh["well_type"] = wt
                records.append({"name": wname, "wellhead": wh, "notes": cells[6]})
        return records, warnings

    def _refresh_diagnostics(self) -> None:
        records, warnings = self.collect_wells()
        lines: list[str] = []
        if records:
            with_xy = sum(1 for r in records if r["wellhead"].get("x") is not None and r["wellhead"].get("y") is not None)
            new_cnt = sum(1 for r in records if r["name"] not in self._existing_wells)
            upd_cnt = len(records) - new_cnt
            lines.append(
                f"✓ 已解析 {len(records)} 口井（新建 {new_cnt} 口、更新已有 {upd_cnt} 口；含 XY 坐标 {with_xy} 口）。"
            )
            if self.tabs.currentIndex() == 0 and (self.x_shift_spin.value() != 0.0 or self.y_shift_spin.value() != 0.0):
                lines.append(f"  坐标平移已生效：X {self.x_shift_spin.value():+.2f} m，Y {self.y_shift_spin.value():+.2f} m。")
        else:
            lines.append("等待数据：请选择文件或切至「表格录入 / 粘贴 (List)」粘贴井头信息。")
        for w in warnings[:5]:
            lines.append(f"⚠ {w}")
        self.log_box.setPlainText("\n".join(lines))

    def _on_load_clicked(self) -> None:
        records, warnings = self.collect_wells()
        if not records:
            msg = "\n".join(warnings) if warnings else "未解析到有效的井记录。"
            QMessageBox.warning(self, "无法导入井头信息", msg)
            return
        self._result_wells = records
        self.accept()

    def imported_wells(self) -> list[dict[str, Any]]:
        return list(self._result_wells)
