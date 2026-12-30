"""UI dialogs for creating wells, manually editing well metadata/pressure/formations,
and universally importing well formation tops (Tops / Stratigraphy).
"""

from __future__ import annotations

from copy import deepcopy
import csv
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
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

from .basin_modeling.editors import SpreadsheetTable
from .config import UNITS, unit_factor
from .ui_style import Card, WindowBoundsGuard
from .universal_table import (
    DEFAULT_UNIVERSAL_OPTIONS,
    is_excel_file,
    preview_raw_file,
    read_universal_table,
)

FORMATION_PALETTE: tuple[str, ...] = (
    "#DCEEFB",
    "#D9F2E6",
    "#FEF3C7",
    "#FCE7F3",
    "#E0E7FF",
    "#FFE4D6",
    "#E2F0CB",
    "#F3E8FF",
    "#CCFBF1",
    "#FDE68A",
)

FORMATION_FILE_FILTER = (
    "地层分层表 (*.xlsx *.xls *.csv *.txt *.dat);;"
    "Excel (*.xlsx *.xls);;"
    "CSV / TXT (*.csv *.txt *.dat);;"
    "所有文件 (*)"
)


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    text = str(val).strip()
    if not text:
        return None
    try:
        v = float(text)
        return v if np.isfinite(v) else None
    except ValueError:
        return None


def normalize_formations(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort and normalize well formation intervals, inferring missing base_m or thickness_m."""
    cleaned: list[dict[str, Any]] = []
    for idx, row in enumerate(rows or []):
        name = str(row.get("name", "") or "").strip()
        if not name:
            continue
        top = _safe_float(row.get("top_m"))
        base = _safe_float(row.get("base_m"))
        thick = _safe_float(row.get("thickness_m"))
        if top is None and base is not None and thick is not None:
            top = max(0.0, base - thick)
        if top is None:
            continue
        if base is None and thick is not None and thick > 0:
            base = top + thick
        age = _safe_float(row.get("age_ma"))
        lith = str(row.get("lithology", "") or "").strip()
        color = str(row.get("color", "") or "").strip()
        cleaned.append(
            {
                "name": name,
                "top_m": round(float(top), 3),
                "base_m": round(float(base), 3) if base is not None else None,
                "thickness_m": round(float(thick), 3) if thick is not None else None,
                "age_ma": round(float(age), 3) if age is not None else None,
                "lithology": lith,
                "color": color,
            }
        )

    cleaned.sort(key=lambda item: (item["top_m"], item["base_m"] if item["base_m"] is not None else float("inf")))
    for i, fm in enumerate(cleaned):
        if fm["base_m"] is None:
            if i + 1 < len(cleaned) and cleaned[i + 1]["top_m"] > fm["top_m"]:
                fm["base_m"] = cleaned[i + 1]["top_m"]
            else:
                fm["base_m"] = round(fm["top_m"] + max(fm["thickness_m"] or 100.0, 1.0), 3)
        if fm["base_m"] < fm["top_m"]:
            fm["top_m"], fm["base_m"] = fm["base_m"], fm["top_m"]
        fm["thickness_m"] = round(max(fm["base_m"] - fm["top_m"], 0.0), 3)
        if not fm["color"] or not re.match(r"^#[0-9a-fA-F]{6}$", fm["color"]):
            fm["color"] = FORMATION_PALETTE[i % len(FORMATION_PALETTE)]
    return cleaned


class NewWellDialog(QDialog):
    """Create a new well object in the project tree starting from just a well name."""

    def __init__(self, parent: QWidget | None, existing_names: list[str] | set[str]):
        super().__init__(parent)
        self._existing = {str(n).strip() for n in existing_names}
        self.setWindowTitle("新建井")
        self.resize(420, 290)

        root = QVBoxLayout(self)
        root.setSpacing(8)
        tip = QLabel("只需填写井名即可创建空井；测井曲线、地层分层、实测压力和坐标轨迹都可以在建井后随时补充或导入。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #475569; font-size: 11px;")
        root.addWidget(tip)

        form = QFormLayout()
        self.name_edit = QLineEdit()
        self.name_edit.setPlaceholderText("例如：Well-A1 / 东营1井")
        self.x_edit = QLineEdit()
        self.x_edit.setPlaceholderText("可选，单位 m（平面东向坐标 X）")
        self.y_edit = QLineEdit()
        self.y_edit.setPlaceholderText("可选，单位 m（平面北向坐标 Y）")
        self.kb_edit = QLineEdit()
        self.kb_edit.setPlaceholderText("可选，单位 m（补心海拔 KB）")
        self.notes_edit = QLineEdit()
        self.notes_edit.setPlaceholderText("可选，构造区/工区/井别备注")

        form.addRow("井名（必填）*", self.name_edit)
        form.addRow("井口 X (m)", self.x_edit)
        form.addRow("井口 Y (m)", self.y_edit)
        form.addRow("补心海拔 KB (m)", self.kb_edit)
        form.addRow("备注", self.notes_edit)
        root.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("创建井")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.name_edit.setFocus()
        self.screen_guard = WindowBoundsGuard(self)

    def _validate_and_accept(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "请输入井名", "井名不能为空。")
            return
        if name in self._existing:
            QMessageBox.warning(self, "井名重复", f"项目中已存在名为“{name}”的井，请更换名称。")
            return
        for label, edit in (("井口 X", self.x_edit), ("井口 Y", self.y_edit), ("补心海拔 KB", self.kb_edit)):
            txt = edit.text().strip()
            if txt and _safe_float(txt) is None:
                QMessageBox.warning(self, "数值格式错误", f"{label} 必须是有效数字或留空。")
                return
        if bool(self.x_edit.text().strip()) != bool(self.y_edit.text().strip()):
            QMessageBox.warning(self, "井口坐标不完整", "若填写井口坐标，请同时填写 X 和 Y（或两者均留空）。")
            return
        self.accept()

    def values(self) -> dict[str, Any]:
        wellhead: dict[str, float] = {}
        x_val = _safe_float(self.x_edit.text())
        y_val = _safe_float(self.y_edit.text())
        kb_val = _safe_float(self.kb_edit.text())
        if x_val is not None and y_val is not None:
            wellhead["x"] = x_val
            wellhead["y"] = y_val
        if kb_val is not None:
            wellhead["kb_m"] = kb_val
        return {
            "name": self.name_edit.text().strip(),
            "wellhead": wellhead,
            "notes": self.notes_edit.text().strip(),
        }


class FormationImportDialog(QDialog):
    """Universal importer for well formation tops (Excel/CSV/TXT) with preview & target-well routing."""

    def __init__(
        self,
        parent: QWidget | None,
        path: str | Path | None = None,
        *,
        forced_well: str = "",
        existing_wells: list[str] | None = None,
        start_dir: str = "",
    ):
        super().__init__(parent)
        self.path = str(Path(path).resolve()) if path else ""
        self._start_dir = str(start_dir or "")
        self.forced_well = str(forced_well or "").strip()
        self._existing_wells = list(dict.fromkeys([*(existing_wells or []), *([self.forced_well] if self.forced_well else [])]))
        self._excel_mode = bool(self.path) and is_excel_file(self.path)
        self._refreshing = False
        self._preview_df = pd.DataFrame()

        self.setWindowTitle(f"导入地层分层 — {Path(self.path).name}" if self.path else "导入地层分层 (Tops)")
        self.resize(920, 740)

        root = QVBoxLayout(self)
        root.setSpacing(6)

        file_row = QHBoxLayout()
        file_row.setContentsMargins(0, 0, 0, 0)
        file_row.addWidget(QLabel("分层文件:"))
        self.file_edit = QLineEdit(self.path)
        self.file_edit.setReadOnly(True)
        self.file_edit.setPlaceholderText("请点击右侧“浏览…”选择地层分层文件（Excel / CSV / TXT）")
        self.browse_btn = QPushButton("浏览…")
        self.browse_btn.clicked.connect(self._browse_file)
        file_row.addWidget(self.file_edit, 1)
        file_row.addWidget(self.browse_btn)
        root.addLayout(file_row)

        tip = QLabel(
            "支持导入单井或多井地层分层表（Excel / CSV / TXT）。只需具备“地层名称 + 顶深”即可导入；"
            "若无底深列，自动按厚度或下一层顶深衔接计算。"
        )
        tip.setWordWrap(True)
        root.addWidget(tip)

        card = Card()
        grid = QGridLayout(card)
        grid.setSpacing(6)

        self.target_mode = QComboBox()
        self.target_mode.addItem("按井名列自动分井（无井名列用文件名）", "auto")
        self.target_mode.addItem("归入指定井（已有井或输入新井名）", "target")
        self.target_well_combo = QComboBox()
        self.target_well_combo.setEditable(True)
        self.target_well_combo.addItems(self._existing_wells)
        if self.forced_well:
            self.target_mode.setCurrentIndex(1)
            self.target_well_combo.setCurrentText(self.forced_well)
        self.filter_well_cb = QCheckBox("多井文件仅提取该井行")
        self.filter_well_cb.setChecked(True)

        grid.addWidget(QLabel("归属方式"), 0, 0)
        grid.addWidget(self.target_mode, 0, 1, 1, 2)
        grid.addWidget(QLabel("目标井名"), 0, 3)
        grid.addWidget(self.target_well_combo, 0, 4)
        grid.addWidget(self.filter_well_cb, 0, 5)

        self.sheet_combo = QComboBox()
        self.sheet_combo.setEnabled(self._excel_mode)
        self.delimiter = QComboBox()
        for title, val in [("自动识别", "auto"), ("空格/连续空白", "whitespace"), ("Tab", "\t"), ("逗号 ,", ","), ("分号 ;", ";"), ("竖线 |", "|")]:
            self.delimiter.addItem(title, val)
        self.delimiter.setEnabled(not self._excel_mode)
        self.encoding = QComboBox()
        for title, val in [("自动 (UTF-8/GBK)", "auto"), ("UTF-8", "utf-8-sig"), ("GB18030 / GBK", "gb18030")]:
            self.encoding.addItem(title, val)
        self.encoding.setEnabled(not self._excel_mode)

        grid.addWidget(QLabel("工作表"), 1, 0)
        grid.addWidget(self.sheet_combo, 1, 1)
        grid.addWidget(QLabel("分隔符"), 1, 2)
        grid.addWidget(self.delimiter, 1, 3)
        grid.addWidget(QLabel("编码"), 1, 4)
        grid.addWidget(self.encoding, 1, 5)

        self.header_row = QSpinBox()
        self.header_row.setRange(0, 100000)
        self.header_row.setValue(1)
        self.header_row.setKeyboardTracking(False)
        self.data_row = QSpinBox()
        self.data_row.setRange(1, 100000)
        self.data_row.setValue(2)
        self.data_row.setKeyboardTracking(False)
        self.depth_unit = QComboBox()
        self.depth_unit.addItems(list(UNITS["Depth"]))

        grid.addWidget(QLabel("表头行"), 2, 0)
        grid.addWidget(self.header_row, 2, 1)
        grid.addWidget(QLabel("数据起始行"), 2, 2)
        grid.addWidget(self.data_row, 2, 3)
        grid.addWidget(QLabel("深度单位"), 2, 4)
        grid.addWidget(self.depth_unit, 2, 5)

        # Column mappings
        self.well_col = QComboBox()
        self.name_col = QComboBox()
        self.top_col = QComboBox()
        self.base_col = QComboBox()
        self.thick_col = QComboBox()
        self.age_col = QComboBox()
        self.lith_col = QComboBox()

        grid.addWidget(QLabel("井名列（可留空）"), 3, 0)
        grid.addWidget(self.well_col, 3, 1)
        grid.addWidget(QLabel("地层名称列*"), 3, 2)
        grid.addWidget(self.name_col, 3, 3)
        grid.addWidget(QLabel("顶深 Top 列*"), 3, 4)
        grid.addWidget(self.top_col, 3, 5)

        grid.addWidget(QLabel("底深 Base（可选）"), 4, 0)
        grid.addWidget(self.base_col, 4, 1)
        grid.addWidget(QLabel("厚度（可选）"), 4, 2)
        grid.addWidget(self.thick_col, 4, 3)
        grid.addWidget(QLabel("年龄 Ma / 岩性"), 4, 4)
        opt_row = QHBoxLayout()
        opt_row.setContentsMargins(0, 0, 0, 0)
        opt_row.addWidget(self.age_col, 1)
        opt_row.addWidget(self.lith_col, 1)
        grid.addLayout(opt_row, 4, 5)
        root.addWidget(card)

        tabs = QTabWidget()
        self.parsed_preview = QTableWidget(0, 0)
        self.parsed_preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tabs.addTab(self.parsed_preview, "解析后数据预览（前 25 行）")
        self.raw_preview = QTableWidget(0, 2)
        self.raw_preview.setHorizontalHeaderLabels(["行号", "原始文件内容"])
        self.raw_preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.raw_preview.horizontalHeader().setStretchLastSection(True)
        tabs.addTab(self.raw_preview, "原始文件预览（前 40 行）")
        root.addWidget(tabs, 1)

        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("color: #475569; font-size: 11px;")
        root.addWidget(self.status_lbl)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok_btn = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_btn.setText("确认导入地层")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.target_mode.currentIndexChanged.connect(self._update_target_controls)
        self.well_col.currentIndexChanged.connect(self._update_target_controls)
        self.sheet_combo.currentIndexChanged.connect(self._refresh)
        self.delimiter.currentIndexChanged.connect(self._refresh)
        self.encoding.currentIndexChanged.connect(self._refresh)
        self.header_row.valueChanged.connect(self._on_header_changed)
        self.data_row.valueChanged.connect(self._refresh)

        self._update_target_controls()
        if self.path:
            self._refresh()
        else:
            self.ok_btn.setEnabled(False)
            self.status_lbl.setText("请先点击上方“浏览…”选择地层分层文件（Excel / CSV / TXT）。")
        self.screen_guard = WindowBoundsGuard(self)

    def _browse_file(self) -> None:
        start = str(Path(self.path).parent) if self.path else self._start_dir
        chosen, _ = QFileDialog.getOpenFileName(self, "选择地层分层文件", start, FORMATION_FILE_FILTER)
        if chosen:
            self.load_file(chosen)

    def load_file(self, path: str | Path) -> None:
        self.path = str(Path(path).resolve())
        self._start_dir = str(Path(self.path).parent)
        self.file_edit.setText(self.path)
        self._excel_mode = is_excel_file(self.path)
        self.setWindowTitle(f"导入地层分层 — {Path(self.path).name}")
        self.sheet_combo.blockSignals(True)
        self.sheet_combo.clear()
        self.sheet_combo.setEnabled(self._excel_mode)
        self.sheet_combo.blockSignals(False)
        self.delimiter.setEnabled(not self._excel_mode)
        self.encoding.setEnabled(not self._excel_mode)
        self._refresh()

    def _update_target_controls(self, *_):
        use_target = self.target_mode.currentData() == "target"
        self.target_well_combo.setEnabled(use_target)
        self.filter_well_cb.setEnabled(use_target and bool(self.well_col.currentText().strip()))

    def _on_header_changed(self, *_):
        if self.data_row.value() <= self.header_row.value():
            self.data_row.blockSignals(True)
            self.data_row.setValue(self.header_row.value() + 1)
            self.data_row.blockSignals(False)
        self._refresh()

    def import_options(self) -> dict[str, Any]:
        return {
            "sheet_name": self.sheet_combo.currentText().strip() if self._excel_mode else "",
            "header_row": int(self.header_row.value()),
            "unit_row": 0,
            "data_row": int(self.data_row.value()),
            "delimiter": self.delimiter.currentData() or "auto",
            "encoding": self.encoding.currentData() or "auto",
            "null_values": DEFAULT_UNIVERSAL_OPTIONS["null_values"],
        }

    def _refresh(self, *_):
        if self._refreshing:
            return
        if not self.path:
            self.ok_btn.setEnabled(False)
            self.status_lbl.setText("请先点击上方“浏览…”选择地层分层文件（Excel / CSV / TXT）。")
            return
        self._refreshing = True
        try:
            opts = self.import_options()
            raw_rows, sheets = preview_raw_file(
                self.path,
                encoding=opts["encoding"],
                sheet_name=opts["sheet_name"],
                max_rows=40,
            )
            if self._excel_mode and sheets and self.sheet_combo.count() == 0:
                self.sheet_combo.blockSignals(True)
                self.sheet_combo.addItems(sheets)
                self.sheet_combo.blockSignals(False)
                opts["sheet_name"] = self.sheet_combo.currentText()

            self.raw_preview.setRowCount(len(raw_rows))
            for i, (rnum, text) in enumerate(raw_rows):
                self.raw_preview.setItem(i, 0, QTableWidgetItem(str(rnum)))
                self.raw_preview.setItem(i, 1, QTableWidgetItem(text))
            self.raw_preview.setColumnWidth(0, 65)

            df, _ = read_universal_table(self.path, opts, nrows=25)
            self._preview_df = df
            headers = [str(c) for c in df.columns]
            self.parsed_preview.setColumnCount(len(headers))
            self.parsed_preview.setHorizontalHeaderLabels(headers)
            self.parsed_preview.setRowCount(len(df))
            for r in range(len(df)):
                for c in range(len(headers)):
                    v = df.iloc[r, c]
                    self.parsed_preview.setItem(r, c, QTableWidgetItem("" if pd.isna(v) else str(v)))

            def match_col(aliases: list[str], allow_blank: bool = True) -> str:
                norm = lambda s: re.sub(r"[\s_\-()（）]+", "", str(s)).lower()
                alias_set = {norm(a) for a in aliases}
                for h in headers:
                    if norm(h) in alias_set:
                        return h
                for h in headers:
                    nh = norm(h)
                    if any(a in nh for a in alias_set if len(a) >= 2):
                        return h
                return "" if allow_blank else (headers[0] if headers else "")

            combos = [
                (self.well_col, ["well", "井", "井名", "井号", "wellname"], True),
                (self.name_col, ["formation", "layer", "horizon", "strat", "eventname", "地层", "层位", "层名", "地层名称", "层段", "组段"], False),
                (self.top_col, ["top", "topdepth", "topm", "mdtop", "tvdtop", "顶深", "顶界", "顶界深度", "顶深m", "depth", "深度"], False),
                (self.base_col, ["base", "bottom", "bot", "basedepth", "basem", "底深", "底界", "底界深度", "底深m"], True),
                (self.thick_col, ["thickness", "thick", "thicknessm", "厚度", "地层厚度", "真厚", "视厚"], True),
                (self.age_col, ["age", "agema", "baseage", "beginage", "年龄", "底界年龄", "地质年代"], True),
                (self.lith_col, ["lithology", "lith", "rock", "岩性", "主岩性"], True),
            ]
            for combo, aliases, allow_blank in combos:
                prev = combo.currentText()
                combo.blockSignals(True)
                combo.clear()
                combo.addItems((([""] if allow_blank else []) + headers))
                if prev in headers:
                    combo.setCurrentText(prev)
                else:
                    combo.setCurrentText(match_col(aliases, allow_blank=allow_blank))
                combo.blockSignals(False)

            self.status_lbl.setText(f"预览成功：识别到 {len(headers)} 列、预览 {len(df)} 行。")
            self.ok_btn.setEnabled(True)
            self._update_target_controls()
        except Exception as exc:
            self.ok_btn.setEnabled(False)
            self.status_lbl.setText(f"预览提示：{exc}")
        finally:
            self._refreshing = False

    def extract_formations_by_well(self) -> dict[str, list[dict[str, Any]]]:
        if not self.path:
            raise ValueError("请先点击上方“浏览…”选择地层分层文件。")
        well_col = self.well_col.currentText().strip()
        name_col = self.name_col.currentText().strip()
        top_col = self.top_col.currentText().strip()
        base_col = self.base_col.currentText().strip()
        thick_col = self.thick_col.currentText().strip()
        age_col = self.age_col.currentText().strip()
        lith_col = self.lith_col.currentText().strip()
        if not name_col or not top_col:
            raise ValueError("必须选择“地层名称列”和“顶深 Top 列”。")

        df, _ = read_universal_table(
            self.path,
            self.import_options(),
            dtype={c: "string" for c in (well_col, name_col, lith_col) if c},
        )
        if df.empty:
            raise ValueError("文件中没有可导入的地层数据行。")
        for req in (name_col, top_col):
            if req not in df.columns:
                raise ValueError(f"文件中缺少列：{req}")

        factor = unit_factor("Depth", self.depth_unit.currentText())
        use_target = self.target_mode.currentData() == "target"
        target_well = self.target_well_combo.currentText().strip()
        if use_target and not target_well:
            raise ValueError("已选择归入指定井，请选择或输入目标井名。")

        if well_col and well_col in df.columns:
            wseries = df[well_col].astype("string").str.strip()
            if use_target:
                if self.filter_well_cb.isChecked():
                    mask = wseries.eq(target_well).fillna(False)
                    if not mask.any():
                        avail = ", ".join(sorted(set(wseries.dropna().astype(str)))[:8])
                        raise ValueError(f"文件中未找到井“{target_well}”（包含：{avail or '无'}）")
                    df = df.loc[mask].reset_index(drop=True)
                wseries = pd.Series(target_well, index=df.index, dtype="string")
        else:
            fallback_well = target_well if use_target else Path(self.path).stem
            wseries = pd.Series(fallback_well, index=df.index, dtype="string")

        grouped: dict[str, list[dict[str, Any]]] = {}
        for wname, grp in df.groupby(wseries, sort=False):
            wstr = str(wname or "").strip()
            if not wstr:
                continue
            rows: list[dict[str, Any]] = []
            for _, row in grp.iterrows():
                fname = str(row[name_col]).strip() if pd.notna(row[name_col]) else ""
                if not fname:
                    continue
                top = _safe_float(row[top_col])
                if top is None:
                    continue
                base = _safe_float(row[base_col]) if (base_col and base_col in grp.columns) else None
                thick = _safe_float(row[thick_col]) if (thick_col and thick_col in grp.columns) else None
                age = _safe_float(row[age_col]) if (age_col and age_col in grp.columns) else None
                lith = str(row[lith_col]).strip() if (lith_col and lith_col in grp.columns and pd.notna(row[lith_col])) else ""
                rows.append(
                    {
                        "name": fname,
                        "top_m": top * factor,
                        "base_m": base * factor if base is not None else None,
                        "thickness_m": thick * factor if thick is not None else None,
                        "age_ma": age,
                        "lithology": lith,
                    }
                )
            norm = normalize_formations(rows)
            if norm:
                grouped[wstr] = norm

        if not grouped:
            raise ValueError("未解析到任何有效“地层名称 + 顶深”记录，请检查列映射和数据起始行。")
        return grouped

    def _validate_and_accept(self) -> None:
        try:
            self.result_formations = self.extract_formations_by_well()
        except Exception as exc:
            QMessageBox.warning(self, "无法导入地层分层", str(exc))
            return
        self.accept()


class WellInfoEditorDialog(QDialog):
    """Manual well editor: basic info/wellhead, measured pressure points, and formation tops."""

    def __init__(
        self,
        parent: QWidget | None,
        well: dict[str, Any],
        *,
        existing_names: list[str] | set[str],
        initial_tab: int = 0,
        measured_points: list[tuple[float, float]] | None = None,
        on_sync_to_basin=None,
        on_pull_from_basin=None,
    ):
        super().__init__(parent)
        self._orig_well = deepcopy(well)
        self._orig_name = str(well["name"])
        self._existing = {str(n).strip() for n in existing_names if str(n).strip() != self._orig_name}
        self._on_sync_to_basin = on_sync_to_basin
        self._on_pull_from_basin = on_pull_from_basin
        self.setWindowTitle(f"编辑井信息与手动录入 — {self._orig_name}")
        self.resize(840, 620)

        root = QVBoxLayout(self)
        root.setSpacing(8)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        # ---- Tab 1: Basic Info & Wellhead ----
        basic_tab = QWidget()
        basic_form = QFormLayout(basic_tab)
        wh = well.get("wellhead") or {}
        self.name_edit = QLineEdit(self._orig_name)
        self.x_edit = QLineEdit("" if wh.get("x") is None else f"{float(wh['x']):g}")
        self.y_edit = QLineEdit("" if wh.get("y") is None else f"{float(wh['y']):g}")
        self.kb_edit = QLineEdit("" if wh.get("kb_m") is None else f"{float(wh['kb_m']):g}")
        self.gl_edit = QLineEdit("" if wh.get("gl_m") is None else f"{float(wh['gl_m']):g}")
        self.sync_map_cb = QCheckBox("保存井口 X/Y 时同步到项目底图 Map 显示井位")
        self.sync_map_cb.setChecked(True)
        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setPlainText(str(well.get("notes") or ""))
        self.notes_edit.setMaximumHeight(110)

        basic_form.addRow("井名*", self.name_edit)
        basic_form.addRow("井口 X (m)", self.x_edit)
        basic_form.addRow("井口 Y (m)", self.y_edit)
        basic_form.addRow("补心海拔 KB (m)", self.kb_edit)
        basic_form.addRow("地面海拔 GL (m)", self.gl_edit)
        basic_form.addRow("", self.sync_map_cb)
        basic_form.addRow("备注说明", self.notes_edit)
        self.tabs.addTab(basic_tab, "基本信息与井口坐标")

        # ---- Tab 2: Manual Measured Pressure Points ----
        press_tab = QWidget()
        press_lay = QVBoxLayout(press_tab)
        p_tip = QLabel("可直接在此手动录入或从 Excel 框选两列（深度 m、实测压力 MPa）后 Ctrl+V 粘贴；保存后自动注册为该井实测压力点。")
        p_tip.setWordWrap(True)
        p_tip.setStyleSheet("color: #475569; font-size: 11px;")
        press_lay.addWidget(p_tip)

        p_btns = QHBoxLayout()
        p_add = QPushButton("+ 追加行")
        p_del = QPushButton("删除选中行")
        p_undo = QPushButton("撤销 (Ctrl+Z)")
        p_btns.addWidget(p_add)
        p_btns.addWidget(p_del)
        p_btns.addWidget(p_undo)
        p_btns.addStretch()
        press_lay.addLayout(p_btns)

        self.pressure_table = SpreadsheetTable(0, 2, highlight_cols={0, 1}, parent=self)
        self.pressure_table.setHorizontalHeaderLabels(["深度 Depth (m)", "实测压力 Pp (MPa)"])
        self.pressure_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for z_val, p_val in measured_points or []:
            r = self.pressure_table.rowCount()
            self.pressure_table.insertRow(r)
            self.pressure_table.setItem(r, 0, self.pressure_table.make_item(f"{float(z_val):g}", 0, align_right=True))
            self.pressure_table.setItem(r, 1, self.pressure_table.make_item(f"{float(p_val):g}", 1, align_right=True))
        if self.pressure_table.rowCount() == 0:
            self.pressure_table.insert_blank_row(0)
        self.pressure_table.reset_undo_history()
        press_lay.addWidget(self.pressure_table, 1)

        p_add.clicked.connect(lambda: self.pressure_table.insert_blank_row(self.pressure_table.rowCount()))
        p_del.clicked.connect(self.pressure_table.delete_selected_rows)
        p_undo.clicked.connect(self.pressure_table.undo)
        self.tabs.addTab(press_tab, "手动录入实测压力点")

        # ---- Tab 3: Well Formation Tops (Stratigraphy) ----
        fm_tab = QWidget()
        fm_lay = QVBoxLayout(fm_tab)
        f_tip = QLabel(
            "录入或导入该井的地层分层（支持从 Excel 直接 Ctrl+V 块粘贴）。"
            "保存后可在测井曲线窗口勾选“显示地层分层”同图绘制，也可一键与 1D 盆地模拟双向同步。"
        )
        f_tip.setWordWrap(True)
        f_tip.setStyleSheet("color: #475569; font-size: 11px;")
        fm_lay.addWidget(f_tip)

        f_btns = QHBoxLayout()
        f_add = QPushButton("+ 追加地层")
        f_del = QPushButton("删除选中行")
        f_auto = QPushButton("自动衔接底深/厚度")
        f_imp = QPushButton("从文件导入地层…")
        f_btns.addWidget(f_add)
        f_btns.addWidget(f_del)
        f_btns.addWidget(f_auto)
        f_btns.addWidget(f_imp)
        f_btns.addStretch()
        if on_pull_from_basin is not None:
            f_pull = QPushButton("从 1D 盆模拉取")
            f_pull.setToolTip("读取该井 1D 盆地模拟地层表的 0 Ma 顶底深与岩性")
            f_pull.clicked.connect(self._pull_from_basin)
            f_btns.addWidget(f_pull)
        if on_sync_to_basin is not None:
            f_push = QPushButton("同步到 1D 盆模")
            f_push.setToolTip("将当前地层分层同步为 1D 盆地模拟的地层厚度/顶底深")
            f_push.clicked.connect(self._push_to_basin)
            f_btns.addWidget(f_push)
        fm_lay.addLayout(f_btns)

        self.fm_table = SpreadsheetTable(0, 7, highlight_cols={0, 1, 2}, parent=self)
        self.fm_table.setHorizontalHeaderLabels([
            "地层名称*",
            "顶深 Top (m)*",
            "底深 Base (m)",
            "厚度 (m)",
            "底界年龄 (Ma)",
            "主岩性",
            "显示色号",
        ])
        self.fm_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._load_formations_into_table(well.get("formations") or [])
        fm_lay.addWidget(self.fm_table, 1)

        f_add.clicked.connect(self._append_formation_row)
        f_del.clicked.connect(self.fm_table.delete_selected_rows)
        f_auto.clicked.connect(self._auto_fill_formations)
        f_imp.clicked.connect(self._import_formations_file)
        self.tabs.addTab(fm_tab, "地层分层 (Tops)")

        self.tabs.setCurrentIndex(max(0, min(int(initial_tab), 2)))

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("保存修改")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self._validate_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.screen_guard = WindowBoundsGuard(self)

    def _load_formations_into_table(self, formations: list[dict[str, Any]]) -> None:
        self.fm_table.blockSignals(True)
        try:
            self.fm_table.setRowCount(0)
            for idx, fm in enumerate(normalize_formations(formations)):
                r = self.fm_table.rowCount()
                self.fm_table.insertRow(r)
                vals = [
                    str(fm["name"]),
                    f"{fm['top_m']:g}",
                    f"{fm['base_m']:g}" if fm.get("base_m") is not None else "",
                    f"{fm['thickness_m']:g}" if fm.get("thickness_m") is not None else "",
                    f"{fm['age_ma']:g}" if fm.get("age_ma") is not None else "",
                    str(fm.get("lithology") or ""),
                    str(fm.get("color") or FORMATION_PALETTE[idx % len(FORMATION_PALETTE)]),
                ]
                for c, txt in enumerate(vals):
                    item = self.fm_table.make_item(txt, c, align_right=c in (1, 2, 3, 4))
                    if c == 6 and re.match(r"^#[0-9a-fA-F]{6}$", txt):
                        item.setBackground(QBrush(QColor(txt)))
                    self.fm_table.setItem(r, c, item)
        finally:
            self.fm_table.blockSignals(False)
        self.fm_table.reset_undo_history()

    def _append_formation_row(self) -> None:
        r = self.fm_table.rowCount()
        next_top = 0.0
        if r > 0:
            prev_base = _safe_float(self.fm_table.item(r - 1, 2).text() if self.fm_table.item(r - 1, 2) else "")
            if prev_base is not None:
                next_top = prev_base
        self.fm_table.insert_blank_row(r)
        color = FORMATION_PALETTE[r % len(FORMATION_PALETTE)]
        self.fm_table.setItem(r, 0, self.fm_table.make_item(f"层_{r + 1}", 0))
        self.fm_table.setItem(r, 1, self.fm_table.make_item(f"{next_top:g}", 1, align_right=True))
        self.fm_table.setItem(r, 2, self.fm_table.make_item(f"{next_top + 200:g}", 2, align_right=True))
        self.fm_table.setItem(r, 3, self.fm_table.make_item("200", 3, align_right=True))
        c_item = self.fm_table.make_item(color, 6)
        c_item.setBackground(QBrush(QColor(color)))
        self.fm_table.setItem(r, 6, c_item)

    def collect_formations(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for r in range(self.fm_table.rowCount()):
            txt = lambda c: (self.fm_table.item(r, c).text().strip() if self.fm_table.item(r, c) else "")
            name = txt(0)
            if not name:
                continue
            rows.append(
                {
                    "name": name,
                    "top_m": _safe_float(txt(1)),
                    "base_m": _safe_float(txt(2)),
                    "thickness_m": _safe_float(txt(3)),
                    "age_ma": _safe_float(txt(4)),
                    "lithology": txt(5),
                    "color": txt(6),
                }
            )
        return normalize_formations(rows)

    def _auto_fill_formations(self) -> None:
        fms = self.collect_formations()
        self._load_formations_into_table(fms)

    def _import_formations_file(self) -> None:
        dlg = None
        try:
            wname = self.name_edit.text().strip() or self._orig_name
            dlg = FormationImportDialog(self, None, forced_well=wname, existing_wells=[wname])
            if dlg.exec() == QDialog.DialogCode.Accepted:
                imported = getattr(dlg, "result_formations", {})
                rows = imported.get(wname) or next(iter(imported.values()), [])
                if rows:
                    self._load_formations_into_table(rows)
        except Exception as exc:
            QMessageBox.warning(self, "导入地层失败", str(exc))
        finally:
            if dlg is not None:
                if hasattr(dlg, "screen_guard"):
                    dlg.screen_guard.detach()
                dlg.deleteLater()

    def _pull_from_basin(self) -> None:
        if self._on_pull_from_basin is None:
            return
        rows = self._on_pull_from_basin(self.name_edit.text().strip() or self._orig_name)
        if not rows:
            QMessageBox.information(self, "未找到盆模地层", "当前井尚未在 1D 盆地模拟中建立地层表。")
            return
        self._load_formations_into_table(rows)

    def _push_to_basin(self) -> None:
        if self._on_sync_to_basin is None:
            return
        fms = self.collect_formations()
        if not fms:
            QMessageBox.information(self, "地层表为空", "请先录入或导入至少一个地层再同步到 1D 盆地模拟。")
            return
        wname = self.name_edit.text().strip() or self._orig_name
        self._on_sync_to_basin(wname, fms)
        QMessageBox.information(self, "已同步到 1D 盆地模拟", f"已将 {len(fms)} 个地层同步到井 {wname} 的 1D 盆地模拟地层表。")

    def collect_measured_points(self) -> list[tuple[float, float]]:
        pts: list[tuple[float, float]] = []
        for r in range(self.pressure_table.rowCount()):
            z_txt = self.pressure_table.item(r, 0).text().strip() if self.pressure_table.item(r, 0) else ""
            p_txt = self.pressure_table.item(r, 1).text().strip() if self.pressure_table.item(r, 1) else ""
            if not z_txt and not p_txt:
                continue
            z_val = _safe_float(z_txt)
            p_val = _safe_float(p_txt)
            if z_val is None or p_val is None or z_val < 0 or p_val < 0:
                raise ValueError(f"实测压力表第 {r + 1} 行包含无效深度或压力值，请修正后再保存。")
            pts.append((z_val, p_val))
        pts.sort(key=lambda item: item[0])
        return pts

    def _validate_and_accept(self) -> None:
        name = self.name_edit.text().strip()
        if not name:
            QMessageBox.warning(self, "检查井名", "井名不能为空。")
            return
        if name in self._existing:
            QMessageBox.warning(self, "井名重复", f"项目中已存在名为“{name}”的井，请使用其他井名。")
            return
        for label, edit in (("井口 X", self.x_edit), ("井口 Y", self.y_edit), ("补心海拔 KB", self.kb_edit), ("地面海拔 GL", self.gl_edit)):
            txt = edit.text().strip()
            if txt and _safe_float(txt) is None:
                QMessageBox.warning(self, "数值格式错误", f"{label} 必须是有效数字或留空。")
                return
        if bool(self.x_edit.text().strip()) != bool(self.y_edit.text().strip()):
            QMessageBox.warning(self, "井口坐标不完整", "若填写井口坐标，请同时填写 X 和 Y。")
            return
        try:
            self._collected_pressure = self.collect_measured_points()
        except ValueError as exc:
            QMessageBox.warning(self, "实测压力表需要修改", str(exc))
            return
        self._collected_formations = self.collect_formations()
        self.accept()

    def result_payload(self) -> dict[str, Any]:
        wh: dict[str, float] = {}
        x_val = _safe_float(self.x_edit.text())
        y_val = _safe_float(self.y_edit.text())
        kb_val = _safe_float(self.kb_edit.text())
        gl_val = _safe_float(self.gl_edit.text())
        if x_val is not None and y_val is not None:
            wh["x"] = x_val
            wh["y"] = y_val
        if kb_val is not None:
            wh["kb_m"] = kb_val
        if gl_val is not None:
            wh["gl_m"] = gl_val
        return {
            "old_name": self._orig_name,
            "name": self.name_edit.text().strip(),
            "wellhead": wh,
            "sync_map": self.sync_map_cb.isChecked(),
            "notes": self.notes_edit.toPlainText().strip(),
            "measured_points": getattr(self, "_collected_pressure", []),
            "formations": getattr(self, "_collected_formations", []),
        }
