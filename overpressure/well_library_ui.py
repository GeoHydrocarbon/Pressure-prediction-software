"""Well object import, universal curve inspection and explicit training selection widgets."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices
from PySide6.QtWidgets import (
    QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QComboBox,
    QLineEdit, QPushButton, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QDialogButtonBox, QListWidget, QListWidgetItem, QCheckBox, QScrollArea,
    QAbstractItemView, QHeaderView, QSpinBox, QDoubleSpinBox, QTabWidget, QGridLayout,
    QPlainTextEdit, QApplication,
)
from .config import FEATURES, UNITS, CANONICAL_UNITS, selected_features, unit_factor
from .data import read_table
from .universal_table import (
    DEFAULT_UNIVERSAL_OPTIONS,
    convert_log_file_to_las,
    is_excel_file,
    is_las_file,
    preview_raw_file,
    read_universal_table,
)
from .well_io import infer_columns
from .well_library import inspect_curve_file, merge_wells, curve_key
from .ui_style import Card, WindowBoundsGuard, polish_layouts

WELL_FILE_FILTER = (
    "井数据 (*.xlsx *.xls *.csv *.txt *.las *.dat);;"
    "Excel (*.xlsx *.xls);;"
    "CSV / TXT (*.csv *.txt *.dat);;"
    "LAS 测井 (*.las);;"
    "所有文件 (*)"
)


_ATTR_SKIP = 'skip'
_ATTR_WELL = '井名'
_ATTR_DEPTH = '深度'
_STANDARD_CURVE_CHOICES = (
    'AC', 'DEN', 'Ip', 'Pp', 'GR', 'CN', 'SP', 'CAL', 'LLD', 'LLS',
    'RT', 'POR', 'VSH', 'SW', 'PERM', 'VP', 'VS',
)
_COMMON_LOG_KEYS = {'AC', 'DEN', 'Ip', 'GR', 'CN', 'SP', 'CAL', 'LLD', 'LLS', 'RT', 'POR', 'VSH', 'SW', 'VP', 'VS'}
_DEPTH_PRIORITY = (
    'depth', 'md', 'dept', '深度', '井深', '测深', '测点深度', 'depthm', 'tvd', '垂深', 'tvdss',
)
_WELL_PRIORITY = ('well', '井', '井名', '井号', 'wellname', 'wellid', 'uwi', 'api')


def _norm_header(name: str) -> str:
    return ''.join(ch for ch in str(name or '').strip().lower() if ch not in ' _-')


def _smart_detect_well_and_depth(headers: list[str], df: pd.DataFrame) -> tuple[str, str]:
    """Detect well-name and depth columns with explicit priority even when multiple depth columns exist."""
    well_col = ''
    best_w_rank = 999
    for h in headers:
        nh = _norm_header(h)
        if nh in _WELL_PRIORITY:
            rk = _WELL_PRIORITY.index(nh)
            if rk < best_w_rank:
                best_w_rank = rk
                well_col = h

    depth_col = ''
    best_d_rank = 999
    for h in headers:
        if h == well_col:
            continue
        nh = _norm_header(h)
        if nh in _DEPTH_PRIORITY:
            rk = _DEPTH_PRIORITY.index(nh)
            if rk < best_d_rank:
                best_d_rank = rk
                depth_col = h

    if not depth_col:
        # Fallback: first numeric column that is not the well column
        for h in headers:
            if h == well_col:
                continue
            if not df.empty and pd.to_numeric(df[h], errors='coerce').notna().any():
                depth_col = h
                break
    if not depth_col and headers:
        depth_col = next((h for h in headers if h != well_col), headers[0])
    return well_col, depth_col


def _unit_choices_for_attr(attr: str) -> list[str]:
    if attr == _ATTR_DEPTH:
        return list(UNITS['Depth'])
    if attr in UNITS:
        return list(UNITS[attr])
    if attr in ('实测压力', 'Pp'):
        return list(UNITS['Pp'])
    if attr in ('POR', 'CN', 'SW', 'VSH'):
        return ['', 'v/v', 'fraction', '%', 'PU']
    if attr in ('GR',):
        return ['', 'API', 'gAPI']
    if attr in ('SP',):
        return ['', 'mV']
    if attr in ('CAL',):
        return ['', 'in', 'cm', 'mm']
    if attr in ('LLD', 'LLS', 'RT'):
        return ['', 'ohm.m', 'Ω·m']
    if attr in ('VP', 'VS'):
        return ['', 'm/s', 'km/s', 'ft/s']
    return ['']


class CurveImportDialog(QDialog):
    """Streamlined universal well-log and measured-pressure importer with embedded Attr/Unit preview."""

    def __init__(self, parent, paths=None, well='', measured=False, existing_wells=None, start_dir=''):
        super().__init__(parent)
        self.paths = [str(Path(p).resolve()) for p in (paths or []) if p]
        self._start_dir = str(start_dir or (Path(self.paths[0]).parent if self.paths else ''))
        self.forced_well = str(well or '').strip()
        self.measured = bool(measured)
        self._existing_wells = list(dict.fromkeys([*(existing_wells or []), *([self.forced_well] if self.forced_well else [])]))
        self._refreshing = False
        self._syncing_embedded = False
        self._las_mode = bool(self.paths) and is_las_file(self.paths[0])
        self._excel_mode = bool(self.paths) and is_excel_file(self.paths[0])
        self._detected_format: str = 'text'
        self._detected_rlev: float | None = None
        self._meta_units: dict[str, str] = {}
        self._meta_well_name: str = ""
        self._headers: list[str] = []
        self._preview_df: pd.DataFrame = pd.DataFrame()
        self._attr_combos: list[QComboBox] = []
        self._unit_combos: list[QComboBox] = []

        self.setWindowTitle('导入实测压力点' if measured else '导入井与测井曲线 (Log Import)')
        self.resize(1020, 720)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # Hidden internal sync combos (so well/depth/depth_unit live ONLY in the embedded Attr/Unit table rows)
        self.well_column = QComboBox(self)
        self.well_column.hide()
        self.depth = QComboBox(self)
        self.depth.hide()
        self.depth_unit = QComboBox(self)
        self.depth_unit.addItems(list(UNITS['Depth']))
        self.depth_unit.hide()

        # ---- Compact 3-Row Header Card (Petrel-style, tight label-to-input pairing) ----
        top_card = Card()
        top_lay = QVBoxLayout(top_card)
        top_lay.setContentsMargins(10, 8, 10, 8)
        top_lay.setSpacing(7)

        def _pair(label_text: str, widget: QWidget, *, stretch: int = 0) -> QHBoxLayout:
            h = QHBoxLayout()
            h.setContentsMargins(0, 0, 0, 0)
            h.setSpacing(6)
            lbl = QLabel(label_text)
            lbl.setStyleSheet('color: #334155;')
            h.addWidget(lbl)
            h.addWidget(widget, stretch)
            return h

        # Row 0: Log File + Browse / Add / Remove
        row0 = QHBoxLayout()
        row0.setSpacing(6)
        lbl_file = QLabel('测井文件：')
        lbl_file.setStyleSheet('color: #1E293B; font-weight: 600;')
        self.file_combo = QComboBox()
        self.file_combo.setMinimumWidth(340)
        self.browse_replace_btn = QPushButton('浏览…')
        self.browse_replace_btn.setMinimumWidth(78)
        self.add_files_btn = QPushButton('+ 追加…')
        self.remove_file_btn = QPushButton('移除')
        row0.addWidget(lbl_file)
        row0.addWidget(self.file_combo, 1)
        row0.addWidget(self.browse_replace_btn)
        row0.addWidget(self.add_files_btn)
        row0.addWidget(self.remove_file_btn)
        top_lay.addLayout(row0)

        # Row 1: Target Well Routing (tightly grouped pairs with clear separation)
        row1 = QHBoxLayout()
        row1.setSpacing(16)
        self.target_mode = QComboBox()
        self.target_mode.addItem('按井名列分井（无井名列用文件名）', 'auto')
        self.target_mode.addItem('归入指定井', 'target')
        self.target_mode.setMinimumWidth(220)

        self.target_well_combo = QComboBox()
        self.target_well_combo.setEditable(True)
        self.target_well_combo.setMinimumWidth(145)
        self.target_well_combo.addItems(self._existing_wells)
        if self.forced_well:
            self.target_mode.setCurrentIndex(1)
            self.target_well_combo.setCurrentText(self.forced_well)
        else:
            self.target_mode.setCurrentIndex(0)

        self.filter_well_cb = QCheckBox('多井文件仅提取该井行')
        self.filter_well_cb.setToolTip('若文件包含多口井且指定了目标井：勾选则只读取该井行；取消勾选则整份文件归入该井。')
        self.filter_well_cb.setChecked(True)

        row1.addLayout(_pair('归属方式：', self.target_mode))
        row1.addLayout(_pair('目标井名：', self.target_well_combo))
        row1.addWidget(self.filter_well_cb)
        row1.addStretch(1)
        top_lay.addLayout(row1)

        # Row 2: Core Parse Options + Resample + Collapsible Advanced Row Toggle
        row2 = QHBoxLayout()
        row2.setSpacing(14)

        self.delimiter = QComboBox()
        for title, val in [('自动', 'auto'), ('空格', 'whitespace'), ('Tab', '\t'), ('逗号 ,', ','), ('分号 ;', ';'), ('竖线 |', '|')]:
            self.delimiter.addItem(title, val)
        self.delimiter.setMinimumWidth(82)

        self.encoding = QComboBox()
        for title, val in [('自动', 'auto'), ('UTF-8', 'utf-8-sig'), ('GBK', 'gb18030'), ('Latin-1', 'latin-1')]:
            self.encoding.addItem(title, val)
        self.encoding.setMinimumWidth(82)

        self.null_values = QLineEdit(str(DEFAULT_UNIVERSAL_OPTIONS['null_values']))
        self.null_values.setPlaceholderText('-999.25, -9999')
        self.null_values.setMaximumWidth(135)

        self.resample_cb = QCheckBox('重采样')
        self.resample_cb.setChecked(False)
        self.resample_cb.setToolTip('默认关闭以保留原始采样深度；勾选后按指定步长重采样到独立标准化 CSV，不改动源文件。')
        self.resample_step_spin = QDoubleSpinBox()
        self.resample_step_spin.setRange(0.01, 50.0)
        self.resample_step_spin.setDecimals(3)
        self.resample_step_spin.setSingleStep(0.025)
        self.resample_step_spin.setValue(0.125)
        self.resample_step_spin.setSuffix(' m')
        self.resample_step_spin.setMaximumWidth(95)
        self.resample_step_spin.setEnabled(False)
        self.resample_cb.toggled.connect(self.resample_step_spin.setEnabled)

        self.more_opts_btn = QPushButton('高级解析 ▾')
        self.more_opts_btn.setCheckable(True)
        self.more_opts_btn.setChecked(False)
        self.more_opts_btn.setStyleSheet('QPushButton { padding: 2px 8px; font-size: 11px; }')

        row2.addLayout(_pair('分隔符：', self.delimiter))
        row2.addLayout(_pair('编码：', self.encoding))
        row2.addLayout(_pair('空值：', self.null_values))
        res_pair = QHBoxLayout()
        res_pair.setSpacing(4)
        res_pair.addWidget(self.resample_cb)
        res_pair.addWidget(self.resample_step_spin)
        row2.addLayout(res_pair)
        row2.addStretch(1)
        row2.addWidget(self.more_opts_btn)
        top_lay.addLayout(row2)

        # Collapsible Row 3 (Advanced: Excel Sheet, Header/Unit/Data Row, Cleaning)
        self.advanced_box = QWidget()
        adv_lay = QHBoxLayout(self.advanced_box)
        adv_lay.setContentsMargins(0, 4, 0, 0)
        adv_lay.setSpacing(12)

        self.sheet_combo = QComboBox()
        self.sheet_combo.setMinimumWidth(110)

        self.header_row = QSpinBox()
        self.header_row.setRange(0, 100000)
        self.header_row.setSpecialValueText('0(无)')
        self.header_row.setValue(1)
        self.header_row.setMaximumWidth(74)
        self.header_row.setKeyboardTracking(False)

        self.unit_row = QSpinBox()
        self.unit_row.setRange(0, 100000)
        self.unit_row.setSpecialValueText('0(无)')
        self.unit_row.setValue(0)
        self.unit_row.setMaximumWidth(74)
        self.unit_row.setKeyboardTracking(False)

        self.data_row = QSpinBox()
        self.data_row.setRange(1, 100000)
        self.data_row.setValue(2)
        self.data_row.setMaximumWidth(74)
        self.data_row.setKeyboardTracking(False)

        self.drop_invalid_depth_cb = QCheckBox('跳过非法深度')
        self.drop_invalid_depth_cb.setChecked(True)
        self.dedupe_depth_cb = QCheckBox('重复深度保留首条')
        self.dedupe_depth_cb.setChecked(True)

        adv_lay.addLayout(_pair('工作表：', self.sheet_combo))
        adv_lay.addLayout(_pair('表头行：', self.header_row))
        adv_lay.addLayout(_pair('单位行：', self.unit_row))
        adv_lay.addLayout(_pair('起始行：', self.data_row))
        adv_lay.addWidget(self.drop_invalid_depth_cb)
        adv_lay.addWidget(self.dedupe_depth_cb)
        adv_lay.addStretch(1)
        self.advanced_box.setVisible(False)
        self.more_opts_btn.toggled.connect(self._toggle_advanced_box)
        top_lay.addWidget(self.advanced_box)

        layout.addWidget(top_card)

        # Disable inapplicable format controls
        self.sheet_combo.setEnabled(self._excel_mode)
        self.delimiter.setEnabled((not self._excel_mode) and (not self._las_mode))
        self.encoding.setEnabled(not self._excel_mode)
        for spin in (self.header_row, self.unit_row, self.data_row):
            spin.setEnabled(not self._las_mode)

        # 2. Tabs: Unified Embedded Attr+Unit+Data Preview (Primary) + Raw File Preview + LAS Converter
        self.tabs = QTabWidget()

        embedded_page = QWidget()
        emb_lay = QVBoxLayout(embedded_page)
        emb_lay.setContentsMargins(4, 4, 4, 4)
        emb_lay.setSpacing(5)

        quick_bar = QHBoxLayout()
        quick_bar.setSpacing(6)
        for text, cb in (
            ('全选数值列', self._select_all_numeric_cols),
            ('仅常用测井', self._select_common_log_cols),
            ('全部 skip', self._skip_all_curves),
            ('恢复自动识别', self._reset_auto_mapping),
            ('检查单位', self._run_unit_range_check_popup),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(cb)
            quick_bar.addWidget(btn)
        quick_bar.addStretch()
        self.col_summary_lbl = QLabel('')
        self.col_summary_lbl.setStyleSheet('color: #1D4ED8; font-weight: 600; font-size: 11px;')
        quick_bar.addWidget(self.col_summary_lbl)
        emb_lay.addLayout(quick_bar)

        self.table = QTableWidget(0, 0)
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setDefaultSectionSize(134)
        self.table.horizontalHeader().setMinimumSectionSize(104)
        emb_lay.addWidget(self.table, 1)
        self.tabs.addTab(embedded_page, '导入到项目（列映射与预览）')

        self.raw_preview = QTableWidget(0, 2)
        self.raw_preview.setHorizontalHeaderLabels(['行号', '原始文件内容'])
        self.raw_preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.raw_preview.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(self.raw_preview, '原始文件预览')

        # Tab 3: Transform into LAS 2.0
        las_page = QWidget()
        las_lay = QVBoxLayout(las_page)
        las_lay.setContentsMargins(8, 8, 8, 8)
        las_lay.setSpacing(6)
        las_tip = QLabel(
            '提示：本软件已支持直接识别 Forward/CIFLog（format 1）、#表头（format 2）及 CSV/TXT/Excel 并一键导入项目，无需先转 LAS。\n'
            '如需将当前已选文件批量转换为标准 LAS 2.0（供其他解释软件使用或归档），可在此设置输出目录并点击转换：'
        )
        las_tip.setWordWrap(True)
        las_tip.setStyleSheet(
            'background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 4px; padding: 6px 8px; color: #1E40AF;'
        )
        las_lay.addWidget(las_tip)

        fmt_example = QPlainTextEdit()
        fmt_example.setReadOnly(True)
        fmt_example.setPlainText(
            '自动支持的常见测井文本格式示例（除常规 CSV / TXT / Excel / LAS 2.0 外）：\n\n'
            'format 1 (Forward / CIFLog 导出文本):\n'
            'STDEP=1000\n'
            'ENDEP=1500\n'
            'RLEV=0.125\n'
            'CURVENAME=DEPTH, DT, GR\n'
            '#\n'
            '1000      257.565   54.996\n'
            '1000.125  263.205   55.862\n\n'
            'format 2 (# 开头的列名行):\n'
            '#DEPTH    DT        GR\n'
            '1000      257.565   54.996\n'
            '1000.125  263.205   55.862'
        )
        fmt_example.setStyleSheet('font-family: Consolas, "Courier New", monospace; font-size: 11px;')
        las_lay.addWidget(fmt_example, 1)

        las_row = QHBoxLayout()
        las_row.addWidget(QLabel('LAS 输出目录：'))
        init_las_dir = str(Path(self.paths[0]).parent / 'converted_las') if self.paths else (str(Path(self._start_dir) / 'converted_las') if self._start_dir else '')
        self.las_out_dir_edit = QLineEdit(init_las_dir)
        self.las_browse_btn = QPushButton('选择目录…')
        self.las_convert_btn = QPushButton('批量转换为 LAS 2.0')
        self.las_convert_btn.setMinimumWidth(160)
        las_row.addWidget(self.las_out_dir_edit, 1)
        las_row.addWidget(self.las_browse_btn)
        las_row.addWidget(self.las_convert_btn)
        las_lay.addLayout(las_row)
        self.tabs.addTab(las_page, '转换为 LAS 2.0')

        layout.addWidget(self.tabs, 1)

        # 3. Single compact diagnostic & status log box
        self.diag_log = QPlainTextEdit()
        self.diag_log.setReadOnly(True)
        self.diag_log.setMaximumHeight(72)
        self.diag_log.setStyleSheet(
            'QPlainTextEdit { background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 4px; '
            'font-size: 11px; color: #334155; padding: 4px 6px; }'
        )
        layout.addWidget(self.diag_log)

        # Keep status_lbl as hidden attribute for backward compatibility without adding visual clutter
        self.status_lbl = QLabel(self)
        self.status_lbl.hide()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.ok_button.setText('确认导入')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(self.validate_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Wire live refresh & bidirectional sync
        self.file_combo.currentIndexChanged.connect(self._on_active_file_changed)
        self.browse_replace_btn.clicked.connect(self._browse_replace_files)
        self.add_files_btn.clicked.connect(self._browse_add_files)
        self.remove_file_btn.clicked.connect(self._remove_active_file)
        self.las_browse_btn.clicked.connect(self._browse_las_output_dir)
        self.las_convert_btn.clicked.connect(self._run_transform_to_las)
        self.target_mode.currentIndexChanged.connect(self._update_target_controls)
        self.well_column.currentIndexChanged.connect(self._on_top_well_or_depth_changed)
        self.depth.currentIndexChanged.connect(self._on_top_well_or_depth_changed)
        self.depth_unit.currentIndexChanged.connect(self._on_top_depth_unit_changed)
        self.sheet_combo.currentIndexChanged.connect(self._refresh_from_source)
        self.delimiter.currentIndexChanged.connect(self._refresh_from_source)
        self.encoding.currentIndexChanged.connect(self._refresh_from_source)
        self.header_row.valueChanged.connect(self._on_header_or_unit_changed)
        self.unit_row.valueChanged.connect(self._on_header_or_unit_changed)
        self.data_row.valueChanged.connect(self._refresh_from_source)
        self.null_values.editingFinished.connect(self._refresh_from_source)

        self._sync_file_combo()
        self._update_target_controls()
        self._refresh_from_source()
        self.screen_guard = WindowBoundsGuard(self)

    def _toggle_advanced_box(self, checked: bool) -> None:
        self.advanced_box.setVisible(checked)
        self.more_opts_btn.setText('收起高级 ▴' if checked else '高级解析 ▾')

    def _active_preview_path(self) -> Path | None:
        if not self.paths:
            return None
        idx = self.file_combo.currentIndex()
        if 0 <= idx < len(self.paths):
            return Path(self.paths[idx])
        return Path(self.paths[0])

    def _sync_file_combo(self, select_idx: int = 0) -> None:
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        total = len(self.paths)
        if total == 0:
            self.file_combo.addItem('（尚未选择文件，请点击右侧「浏览…」选择测井曲线文件）', '')
        else:
            for i, p in enumerate(self.paths):
                self.file_combo.addItem(f'[{i + 1}/{total}] {Path(p).name}  —  {Path(p).parent}', p)
            self.file_combo.setCurrentIndex(max(0, min(select_idx, total - 1)))
        self.file_combo.blockSignals(False)
        self.add_files_btn.setEnabled(total > 0)
        self.remove_file_btn.setEnabled(total > 1)
        self.las_convert_btn.setEnabled(total > 0)
        self.ok_button.setEnabled(total > 0)

    def _on_active_file_changed(self, *_) -> None:
        p = self._active_preview_path()
        if p is None:
            self._las_mode = False
            self._excel_mode = False
            self._refresh_from_source()
            return
        self._las_mode = is_las_file(p)
        self._excel_mode = is_excel_file(p)
        self.sheet_combo.blockSignals(True)
        self.sheet_combo.clear()
        self.sheet_combo.blockSignals(False)
        self.sheet_combo.setEnabled(self._excel_mode)
        self.delimiter.setEnabled((not self._excel_mode) and (not self._las_mode))
        self.encoding.setEnabled(not self._excel_mode)
        for spin in (self.header_row, self.unit_row, self.data_row):
            spin.setEnabled(not self._las_mode)
        if not self.las_out_dir_edit.text().strip():
            self.las_out_dir_edit.setText(str(p.parent / 'converted_las'))
        self._refresh_from_source()

    def _browse_replace_files(self) -> None:
        start = str(Path(self.paths[0]).parent) if self.paths else self._start_dir
        chosen, _ = QFileDialog.getOpenFileNames(self, '选择测井文件', start, WELL_FILE_FILTER)
        if not chosen:
            return
        self.paths = [str(Path(p).resolve()) for p in chosen]
        self._start_dir = str(Path(self.paths[0]).parent)
        self.las_out_dir_edit.setText(str(Path(self.paths[0]).parent / 'converted_las'))
        self._sync_file_combo(0)
        self._on_active_file_changed()

    def _browse_add_files(self) -> None:
        start = str(Path(self.paths[-1]).parent) if self.paths else self._start_dir
        chosen, _ = QFileDialog.getOpenFileNames(self, '追加测井文件', start, WELL_FILE_FILTER)
        if not chosen:
            return
        existing = set(self.paths)
        added = 0
        for p in chosen:
            rp = str(Path(p).resolve())
            if rp not in existing:
                self.paths.append(rp)
                existing.add(rp)
                added += 1
        if added:
            self._sync_file_combo(len(self.paths) - 1)
            self._on_active_file_changed()

    def _remove_active_file(self) -> None:
        if len(self.paths) <= 1:
            return
        idx = self.file_combo.currentIndex()
        if 0 <= idx < len(self.paths):
            self.paths.pop(idx)
            self._sync_file_combo(min(idx, len(self.paths) - 1))
            self._on_active_file_changed()

    def _browse_las_output_dir(self) -> None:
        cur = self.las_out_dir_edit.text().strip() or (str(Path(self.paths[0]).parent) if self.paths else self._start_dir)
        chosen = QFileDialog.getExistingDirectory(self, '选择 LAS 2.0 输出目录', cur)
        if chosen:
            self.las_out_dir_edit.setText(chosen)

    def _run_transform_to_las(self) -> None:
        if not self.paths:
            QMessageBox.information(self, '请先选择文件', '请先点击顶部「浏览…」选择需要转换的测井文件。')
            return
        out_dir = self.las_out_dir_edit.text().strip()
        if not out_dir:
            QMessageBox.warning(self, '请选择输出目录', '请先指定转换后 LAS 2.0 文件的保存目录。')
            return
        opts = self.import_options()
        step = self.resample_step_spin.value() if self.resample_cb.isChecked() else None
        written: list[Path] = []
        failed: list[str] = []
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            for p in self.paths:
                try:
                    files = convert_log_file_to_las(
                        p,
                        out_dir,
                        import_options=opts,
                        depth_col=self.depth.currentText().strip(),
                        depth_unit=self.depth_unit.currentText(),
                        well_col=self.well_column.currentText().strip(),
                        well_name_override=self.resolved_target_well(),
                        null_value=(self.null_values.text().split(',')[0].strip() if self.null_values.text().strip() else '-999.25'),
                        resample_step=step,
                    )
                    written.extend(files)
                except Exception as exc:
                    failed.append(f'{Path(p).name}：{exc}')
        finally:
            QApplication.restoreOverrideCursor()

        if not written:
            QMessageBox.warning(self, '转换为 LAS 失败', '\n'.join(failed) or '未生成任何 LAS 文件。')
            return
        lines = [f'已成功转换生成 {len(written)} 个标准 LAS 2.0 文件：', f'输出目录：{out_dir}']
        if failed:
            lines.append(f'失败 {len(failed)} 个：' + '；'.join(failed[:3]))
        box = QMessageBox(self)
        box.setWindowTitle('LAS 2.0 转换完成')
        box.setIcon(QMessageBox.Icon.Information)
        box.setText('\n'.join(lines))
        open_btn = box.addButton('打开输出目录', QMessageBox.ButtonRole.ActionRole)
        box.addButton('确定', QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if box.clickedButton() == open_btn:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(out_dir).resolve())))

    def _update_target_controls(self, *_):
        use_target = self.target_mode.currentData() == 'target'
        self.target_well_combo.setEnabled(use_target)
        has_well_col = bool(self.well_column.currentText().strip())
        self.filter_well_cb.setEnabled(use_target and has_well_col)
        self._update_diagnostics()

    def _on_header_or_unit_changed(self, *_):
        min_data = max(self.header_row.value() + 1, self.unit_row.value() + 1, 1)
        if self.data_row.value() < min_data:
            self.data_row.blockSignals(True)
            self.data_row.setValue(min_data)
            self.data_row.blockSignals(False)
        self._refresh_from_source()

    def import_options(self) -> dict:
        return {
            'sheet_name': self.sheet_combo.currentText().strip() if self._excel_mode else '',
            'header_row': int(self.header_row.value()),
            'unit_row': int(self.unit_row.value()),
            'data_row': int(self.data_row.value()),
            'delimiter': self.delimiter.currentData() or 'auto',
            'encoding': self.encoding.currentData() or 'auto',
            'null_values': self.null_values.text().strip(),
        }

    def _is_standard_simple_csv_xlsx(self) -> bool:
        p = self._active_preview_path()
        if p is None or self._las_mode or self._detected_format in ('forward_kv', 'hash_header'):
            return False
        opts = self.import_options()
        is_default_rows = (opts['header_row'] == 1 and opts['unit_row'] == 0 and opts['data_row'] == 2)
        is_default_fmt = (opts['delimiter'] == 'auto' and opts['encoding'] == 'auto' and not opts['sheet_name'])
        is_simple_ext = p.suffix.lower() in ('.xlsx', '.csv')
        return is_default_rows and is_default_fmt and is_simple_ext and (opts['null_values'] in ('', '-999.25, -9999'))

    def _make_attr_combo(self, col_idx: int, header: str, initial_attr: str) -> QComboBox:
        cb = QComboBox()
        cb.setEditable(True)
        cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        choices = [_ATTR_SKIP, _ATTR_WELL, _ATTR_DEPTH]
        if self.measured:
            choices.append('实测压力')
        if header and header not in choices:
            choices.append(header)
        for std in _STANDARD_CURVE_CHOICES:
            if std not in choices:
                choices.append(std)
        if initial_attr and initial_attr not in choices:
            choices.append(initial_attr)
        cb.addItems(choices)
        cb.setCurrentText(initial_attr)
        cb.currentTextChanged.connect(lambda txt, idx=col_idx: self._on_embedded_attr_changed(idx, txt))
        return cb

    def _make_unit_combo(self, col_idx: int, attr: str, initial_unit: str) -> QComboBox:
        cb = QComboBox()
        cb.setEditable(True)
        cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._populate_unit_combo(cb, attr, initial_unit)
        cb.currentTextChanged.connect(lambda txt, idx=col_idx: self._on_embedded_unit_changed(idx, txt))
        return cb

    @staticmethod
    def _populate_unit_combo(cb: QComboBox, attr: str, unit_val: str) -> None:
        cb.blockSignals(True)
        cb.clear()
        opts = list(_unit_choices_for_attr(attr))
        if unit_val and unit_val not in opts:
            opts.insert(0, unit_val)
        cb.addItems(opts)
        cb.setCurrentText(unit_val)
        cb.setEnabled(attr not in (_ATTR_SKIP, _ATTR_WELL))
        cb.blockSignals(False)

    def _build_embedded_table(self, headers: list[str], df: pd.DataFrame, well_col: str, depth_col: str) -> None:
        self._syncing_embedded = True
        try:
            self._headers = list(headers)
            self._preview_df = df.copy()
            self._attr_combos = []
            self._unit_combos = []
            n_cols = len(headers)
            n_rows = len(df)
            self.table.clear()
            self.table.setColumnCount(n_cols)
            self.table.setRowCount(2 + n_rows)
            self.table.setHorizontalHeaderLabels([f'{i + 1}: {h}' for i, h in enumerate(headers)])
            self.table.setVerticalHeaderLabels(['Attr', 'Unit', *[str(i + 1) for i in range(n_rows)]])

            used_names: set[str] = set()
            for c_idx, col_name in enumerate(headers):
                raw_unit = str(self._meta_units.get(col_name, '')).strip()
                if col_name == well_col:
                    attr_val = _ATTR_WELL
                    unit_val = ''
                elif col_name == depth_col:
                    attr_val = _ATTR_DEPTH
                    unit_val = self.depth_unit.currentText()
                else:
                    key = curve_key(col_name)
                    # Secondary depth-like columns (e.g. TVD when MD is depth) keep original name instead of reserved 'Depth'
                    if key in ('Depth', 'well', 'source_row', 'Pp_pred'):
                        key = col_name
                    if self.measured:
                        if key == 'Pp' and '实测压力' not in used_names:
                            attr_val = '实测压力'
                            unit_val = self._normalize_unit_hint('Pp', raw_unit)
                            used_names.add(attr_val)
                        else:
                            attr_val = _ATTR_SKIP
                            unit_val = raw_unit
                    else:
                        numeric = pd.to_numeric(df[col_name], errors='coerce').notna().any() if not df.empty else True
                        if numeric or key in UNITS:
                            # Disambiguate duplicate canonical aliases (e.g. AC + DT -> AC and DT)
                            if key in used_names:
                                attr_val = col_name if col_name not in used_names else f'{col_name}_{c_idx + 1}'
                            else:
                                attr_val = key
                            used_names.add(attr_val)
                            unit_val = self._normalize_unit_hint(attr_val, raw_unit)
                        else:
                            attr_val = _ATTR_SKIP
                            unit_val = raw_unit

                attr_cb = self._make_attr_combo(c_idx, col_name, attr_val)
                unit_cb = self._make_unit_combo(c_idx, attr_val, unit_val)
                self._attr_combos.append(attr_cb)
                self._unit_combos.append(unit_cb)
                self.table.setCellWidget(0, c_idx, attr_cb)
                self.table.setCellWidget(1, c_idx, unit_cb)

                for r_idx in range(n_rows):
                    v = df.iloc[r_idx, c_idx]
                    it = QTableWidgetItem('' if pd.isna(v) else str(v))
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(2 + r_idx, c_idx, it)

            self.table.setRowHeight(0, 30)
            self.table.setRowHeight(1, 28)
            for c_idx in range(n_cols):
                self.table.setColumnWidth(c_idx, max(124, min(180, len(headers[c_idx]) * 11 + 52)))
        finally:
            self._syncing_embedded = False
        self._style_embedded_columns()
        self._update_diagnostics()

    def _on_top_well_or_depth_changed(self, *_):
        if self._syncing_embedded or self._refreshing:
            self._update_target_controls()
            return
        self._syncing_embedded = True
        try:
            want_well = self.well_column.currentText().strip()
            want_depth = self.depth.currentText().strip()
            for idx, h in enumerate(self._headers):
                cb = self._attr_combos[idx]
                ucb = self._unit_combos[idx]
                cur = cb.currentText().strip()
                if h == want_depth:
                    cb.blockSignals(True); cb.setCurrentText(_ATTR_DEPTH); cb.blockSignals(False)
                    self._populate_unit_combo(ucb, _ATTR_DEPTH, self.depth_unit.currentText())
                elif h == want_well:
                    cb.blockSignals(True); cb.setCurrentText(_ATTR_WELL); cb.blockSignals(False)
                    self._populate_unit_combo(ucb, _ATTR_WELL, '')
                elif cur in (_ATTR_DEPTH, _ATTR_WELL):
                    # Previously marked depth/well -> revert to skip or safe source name
                    fallback = _ATTR_SKIP if self.measured else h
                    cb.blockSignals(True); cb.setCurrentText(fallback); cb.blockSignals(False)
                    self._populate_unit_combo(ucb, fallback, self._normalize_unit_hint(fallback, self._meta_units.get(h, '')))
        finally:
            self._syncing_embedded = False
        self._style_embedded_columns()
        self._update_target_controls()

    def _on_top_depth_unit_changed(self, *_):
        if self._syncing_embedded:
            return
        self._syncing_embedded = True
        try:
            d_unit = self.depth_unit.currentText()
            for idx, cb in enumerate(self._attr_combos):
                if cb.currentText().strip() == _ATTR_DEPTH:
                    ucb = self._unit_combos[idx]
                    ucb.blockSignals(True); ucb.setCurrentText(d_unit); ucb.blockSignals(False)
        finally:
            self._syncing_embedded = False
        self._update_diagnostics()

    def _on_embedded_attr_changed(self, col_idx: int, new_text: str) -> None:
        if self._syncing_embedded:
            return
        self._syncing_embedded = True
        try:
            attr = new_text.strip()
            col_name = self._headers[col_idx]
            if attr == _ATTR_DEPTH:
                # Ensure unique depth column
                for j, cb in enumerate(self._attr_combos):
                    if j != col_idx and cb.currentText().strip() == _ATTR_DEPTH:
                        cb.blockSignals(True); cb.setCurrentText(_ATTR_SKIP); cb.blockSignals(False)
                        self._populate_unit_combo(self._unit_combos[j], _ATTR_SKIP, '')
                self.depth.blockSignals(True)
                self.depth.setCurrentText(col_name)
                self.depth.blockSignals(False)
                if self.well_column.currentText() == col_name:
                    self.well_column.blockSignals(True); self.well_column.setCurrentText(''); self.well_column.blockSignals(False)
                self._populate_unit_combo(self._unit_combos[col_idx], _ATTR_DEPTH, self.depth_unit.currentText())
            elif attr == _ATTR_WELL:
                for j, cb in enumerate(self._attr_combos):
                    if j != col_idx and cb.currentText().strip() == _ATTR_WELL:
                        cb.blockSignals(True); cb.setCurrentText(_ATTR_SKIP); cb.blockSignals(False)
                        self._populate_unit_combo(self._unit_combos[j], _ATTR_SKIP, '')
                self.well_column.blockSignals(True)
                self.well_column.setCurrentText(col_name)
                self.well_column.blockSignals(False)
                if self.depth.currentText() == col_name:
                    self.depth.blockSignals(True); self.depth.setCurrentIndex(-1); self.depth.blockSignals(False)
                self._populate_unit_combo(self._unit_combos[col_idx], _ATTR_WELL, '')
            else:
                if self.well_column.currentText() == col_name:
                    self.well_column.blockSignals(True); self.well_column.setCurrentText(''); self.well_column.blockSignals(False)
                if self.depth.currentText() == col_name:
                    self.depth.blockSignals(True); self.depth.setCurrentIndex(-1); self.depth.blockSignals(False)
                cur_u = self._unit_combos[col_idx].currentText().strip()
                inferred = self._normalize_unit_hint(attr, cur_u or self._meta_units.get(col_name, ''))
                self._populate_unit_combo(self._unit_combos[col_idx], attr, inferred)
        finally:
            self._syncing_embedded = False
        self._style_embedded_columns()
        self._update_target_controls()

    def _on_embedded_unit_changed(self, col_idx: int, new_unit: str) -> None:
        if self._syncing_embedded:
            return
        if col_idx < len(self._attr_combos) and self._attr_combos[col_idx].currentText().strip() == _ATTR_DEPTH:
            if new_unit in UNITS['Depth']:
                self._syncing_embedded = True
                self.depth_unit.blockSignals(True)
                self.depth_unit.setCurrentText(new_unit)
                self.depth_unit.blockSignals(False)
                self._syncing_embedded = False
        self._update_diagnostics()

    def _style_embedded_columns(self) -> None:
        for c_idx, cb in enumerate(self._attr_combos):
            attr = cb.currentText().strip()
            if attr == _ATTR_SKIP:
                fg = QColor('#94A3B8')
                cb.setStyleSheet('color: #64748B;')
            elif attr in (_ATTR_WELL, _ATTR_DEPTH):
                fg = QColor('#1E3A8A')
                cb.setStyleSheet('color: #1D4ED8; font-weight: 600; background: #EFF6FF;')
            else:
                fg = QColor('#0F172A')
                cb.setStyleSheet('color: #0F172A; font-weight: 600;')
            for r_idx in range(2, self.table.rowCount()):
                it = self.table.item(r_idx, c_idx)
                if it is not None:
                    it.setForeground(fg)

    def _select_all_numeric_cols(self) -> None:
        if not self._headers:
            return
        self._syncing_embedded = True
        try:
            used: set[str] = set()
            for idx, h in enumerate(self._headers):
                cb = self._attr_combos[idx]
                cur = cb.currentText().strip()
                if cur in (_ATTR_WELL, _ATTR_DEPTH):
                    continue
                numeric = pd.to_numeric(self._preview_df[h], errors='coerce').notna().any() if not self._preview_df.empty else True
                if numeric:
                    k = curve_key(h)
                    if k in ('Depth', 'well', 'source_row', 'Pp_pred') or k in used:
                        k = h if h not in used else f'{h}_{idx + 1}'
                    used.add(k)
                    cb.blockSignals(True); cb.setCurrentText(k); cb.blockSignals(False)
                    self._populate_unit_combo(self._unit_combos[idx], k, self._normalize_unit_hint(k, self._meta_units.get(h, '')))
        finally:
            self._syncing_embedded = False
        self._style_embedded_columns()
        self._update_diagnostics()

    def _select_common_log_cols(self) -> None:
        if not self._headers:
            return
        self._syncing_embedded = True
        try:
            used: set[str] = set()
            for idx, h in enumerate(self._headers):
                cb = self._attr_combos[idx]
                cur = cb.currentText().strip()
                if cur in (_ATTR_WELL, _ATTR_DEPTH):
                    continue
                k = curve_key(h)
                if k in _COMMON_LOG_KEYS and k not in used:
                    used.add(k)
                    cb.blockSignals(True); cb.setCurrentText(k); cb.blockSignals(False)
                    self._populate_unit_combo(self._unit_combos[idx], k, self._normalize_unit_hint(k, self._meta_units.get(h, '')))
                else:
                    cb.blockSignals(True); cb.setCurrentText(_ATTR_SKIP); cb.blockSignals(False)
                    self._populate_unit_combo(self._unit_combos[idx], _ATTR_SKIP, '')
        finally:
            self._syncing_embedded = False
        self._style_embedded_columns()
        self._update_diagnostics()

    def _skip_all_curves(self) -> None:
        self._syncing_embedded = True
        try:
            for idx, cb in enumerate(self._attr_combos):
                if cb.currentText().strip() not in (_ATTR_WELL, _ATTR_DEPTH):
                    cb.blockSignals(True); cb.setCurrentText(_ATTR_SKIP); cb.blockSignals(False)
                    self._populate_unit_combo(self._unit_combos[idx], _ATTR_SKIP, '')
        finally:
            self._syncing_embedded = False
        self._style_embedded_columns()
        self._update_diagnostics()

    def _reset_auto_mapping(self) -> None:
        if not self._headers:
            return
        well_col, depth_col = _smart_detect_well_and_depth(self._headers, self._preview_df)
        self.well_column.blockSignals(True); self.well_column.setCurrentText(well_col); self.well_column.blockSignals(False)
        self.depth.blockSignals(True); self.depth.setCurrentText(depth_col); self.depth.blockSignals(False)
        self._build_embedded_table(self._headers, self._preview_df, well_col, depth_col)

    def _collect_unit_warnings(self) -> list[str]:
        warns: list[str] = []
        if self._preview_df.empty:
            return warns
        for idx, h in enumerate(self._headers):
            attr = self._attr_combos[idx].currentText().strip()
            unit = self._unit_combos[idx].currentText().strip()
            if attr in (_ATTR_SKIP, _ATTR_WELL, _ATTR_DEPTH):
                continue
            vals = pd.to_numeric(self._preview_df[h], errors='coerce').dropna()
            if vals.empty:
                continue
            med = float(vals.median())
            vmax = float(vals.max())
            if attr == 'DEN':
                if unit == 'g/cc' and med > 500.0:
                    warns.append(f'第 {idx + 1} 列 [{h}] DEN 预览中位数 {med:.1f}，疑似 kg/m³ 而非 g/cc')
                elif unit == 'kg/m3' and 0.5 < med < 10.0:
                    warns.append(f'第 {idx + 1} 列 [{h}] DEN 预览中位数 {med:.2f}，疑似 g/cc 而非 kg/m³')
            elif attr == 'AC':
                if unit == 'us/ft' and med > 175.0:
                    warns.append(f'第 {idx + 1} 列 [{h}] AC 预览中位数 {med:.1f}，疑似 us/m 而非 us/ft')
                elif unit == 'us/m' and 35.0 < med < 140.0:
                    warns.append(f'第 {idx + 1} 列 [{h}] AC 预览中位数 {med:.1f}，疑似 us/ft 而非 us/m')
            elif attr in ('POR', 'CN') and unit in ('v/v', 'fraction') and vmax > 1.5:
                warns.append(f'第 {idx + 1} 列 [{h}] 最大值 {vmax:.2f} > 1，疑似百分数 (%) 而非小数')
            elif attr in ('Pp', '实测压力') and unit == 'MPa' and med > 500.0:
                warns.append(f'第 {idx + 1} 列 [{h}] 压力预览中位数 {med:.1f}，疑似 kPa 或 psi 而非 MPa')
        return warns

    def _run_unit_range_check_popup(self) -> None:
        warns = self._collect_unit_warnings()
        if not warns:
            QMessageBox.information(self, '单位范围检查', '当前预览数据数值范围与所选单位一致，未发现明显单位异常。')
        else:
            QMessageBox.warning(self, '发现疑似单位异常', '\n'.join(f'• {w}' for w in warns))

    def _collect_validation_issues(self) -> tuple[list[str], list[str]]:
        if not self.paths:
            return ['请点击右上角「浏览…」选择至少一个测井曲线文件。'], []
        errors: list[str] = []
        warnings = self._collect_unit_warnings()
        d_col = self.depth.currentText().strip()
        if not d_col:
            errors.append(f'未指定深度列：请在表格第 1 行 (Attr) 将深度列设为「{_ATTR_DEPTH}」。')
        if self.target_mode.currentData() == 'target' and not self.target_well_combo.currentText().strip():
            errors.append('已选择“归入指定井”，请选择已有井或输入新井名。')

        defs = self.definitions()
        if not defs:
            errors.append('请至少选择一条要导入的曲线（不要将所有曲线都设为 skip）。')
        seen: dict[str, int] = {}
        reserved = {'well', 'Depth', 'source_row', 'Pp_pred'}
        for item in defs:
            c_idx = item.get('_col_index', 0)
            src = item['column']
            name = item['name']
            unit = item['unit']
            if not name:
                errors.append(f'第 {c_idx + 1} 列 [{src}] 曲线名称为空。')
            elif name in reserved:
                errors.append(f'第 {c_idx + 1} 列 [{src}] 使用了系统保留名 "{name}"，请改为其他名称或设为 skip。')
            elif name in seen:
                errors.append(f'第 {c_idx + 1} 列 [{src}] 与第 {seen[name] + 1} 列曲线名重复为 "{name}"，请改名或将其中一列设为 skip。')
            else:
                seen[name] = c_idx
            if name in UNITS and unit not in UNITS[name]:
                errors.append(f'第 {c_idx + 1} 列 [{src}] ({name}) 单位 "{unit}" 不受支持，可选：{", ".join(UNITS[name])}。')
        if self.measured and defs:
            if len(defs) != 1 or defs[0]['unit'] not in UNITS['Pp']:
                errors.append('实测压力点每次仅选择 1 条压力列，且单位必须为 MPa、kPa 或 psi。')
        return errors, warnings

    def _update_diagnostics(self) -> None:
        if not self.paths:
            self.col_summary_lbl.setText('未选择文件')
            self.diag_log.setPlainText(
                '请点击顶部「浏览…」选择测井曲线文件（支持 Excel / CSV / TXT / LAS 2.0 / Forward 文本），即可实时预览并设置每列属性与单位。'
            )
            return
        errors, warnings = self._collect_validation_issues()
        defs = self.definitions()
        n_total = len(self._headers)
        n_skip = sum(1 for cb in self._attr_combos if cb.currentText().strip() == _ATTR_SKIP)
        self.col_summary_lbl.setText(f'共 {n_total} 列 · 导入 {len(defs)} 条曲线 · 跳过 {n_skip} 列')

        lines: list[str] = []
        if errors:
            for e in errors:
                lines.append(f'✗ {e}')
        else:
            p = self._active_preview_path()
            fmt_label = {
                'las': 'LAS 2.0',
                'excel': 'Excel',
                'forward_kv': 'Forward / CIFLog',
                'hash_header': '#表头文本',
            }.get(self._detected_format, '文本表格')
            w_txt = self.well_column.currentText().strip() or '无'
            d_txt = f"{self.depth.currentText().strip()} ({self.depth_unit.currentText()})"
            rlev_txt = f'，步长 {self._detected_rlev:g} m' if self._detected_rlev else ''
            lines.append(
                f'✓ 就绪（{fmt_label}{rlev_txt} · {p.name if p else ""}）：井名列 = {w_txt}，深度列 = {d_txt}，准备导入 {len(defs)} 条曲线（共 {len(self.paths)} 个文件）。'
            )
        for w in warnings:
            lines.append(f'⚠ {w}')
        self.diag_log.setPlainText('\n'.join(lines))

    def _refresh_from_source(self, *_):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            first_path = self._active_preview_path()
            if first_path is None:
                self._headers = []
                self._preview_df = pd.DataFrame()
                self._attr_combos = []
                self._unit_combos = []
                self.table.clear()
                self.table.setColumnCount(6)
                self.table.setRowCount(10)
                self.table.setHorizontalHeaderLabels([str(i) for i in range(1, 7)])
                self.table.setVerticalHeaderLabels(['Attr', 'Unit', *[str(i) for i in range(1, 9)]])
                self.raw_preview.setRowCount(0)
                self._update_diagnostics()
                return
            opts = self.import_options()

            raw_rows, sheets = preview_raw_file(
                first_path,
                encoding=opts['encoding'],
                sheet_name=opts['sheet_name'],
                max_rows=40,
            )
            if self._excel_mode and sheets and self.sheet_combo.count() == 0:
                self.sheet_combo.blockSignals(True)
                self.sheet_combo.addItems(sheets)
                self.sheet_combo.blockSignals(False)
                opts['sheet_name'] = self.sheet_combo.currentText()
                if len(sheets) > 1 and not self.more_opts_btn.isChecked():
                    self.more_opts_btn.setChecked(True)

            self.raw_preview.setRowCount(len(raw_rows))
            for i, (rnum, text) in enumerate(raw_rows):
                self.raw_preview.setItem(i, 0, QTableWidgetItem(str(rnum)))
                self.raw_preview.setItem(i, 1, QTableWidgetItem(text))
            self.raw_preview.setColumnWidth(0, 65)

            df, meta = read_universal_table(first_path, opts, nrows=20)
            self._meta_units = dict(meta.get('units') or {})
            self._meta_well_name = str(meta.get('well_name') or '').strip()
            self._detected_format = str(meta.get('format') or 'text')
            self._detected_rlev = meta.get('rlev')
            if self._detected_rlev is not None and not self.resample_cb.isChecked():
                self.resample_step_spin.setValue(float(self._detected_rlev))

            headers = [str(c) for c in df.columns]
            auto_well, auto_depth = _smart_detect_well_and_depth(headers, df)
            prev_well = self.well_column.currentText()
            prev_depth = self.depth.currentText()

            self.well_column.blockSignals(True)
            self.well_column.clear()
            self.well_column.addItems([''] + headers)
            chosen_well = prev_well if (prev_well in headers and prev_well != auto_depth) else auto_well
            self.well_column.setCurrentText(chosen_well)
            self.well_column.blockSignals(False)

            self.depth.blockSignals(True)
            self.depth.clear()
            self.depth.addItems(headers)
            chosen_depth = prev_depth if (prev_depth in headers and prev_depth != chosen_well) else auto_depth
            if chosen_depth in headers:
                self.depth.setCurrentText(chosen_depth)
            elif headers:
                self.depth.setCurrentIndex(0)
                chosen_depth = self.depth.currentText()
            self.depth.blockSignals(False)

            d_unit_hint = str(self._meta_units.get(chosen_depth, '')).strip().lower()
            if d_unit_hint in ('ft', 'feet', 'f'):
                self.depth_unit.blockSignals(True); self.depth_unit.setCurrentText('ft'); self.depth_unit.blockSignals(False)
            elif d_unit_hint in ('m', 'meter', 'meters', 'metre'):
                self.depth_unit.blockSignals(True); self.depth_unit.setCurrentText('m'); self.depth_unit.blockSignals(False)

            if self._las_mode and self._meta_well_name and not self.forced_well and self.target_mode.currentData() == 'auto':
                if self.target_well_combo.findText(self._meta_well_name) < 0:
                    self.target_well_combo.addItem(self._meta_well_name)

            self._build_embedded_table(headers, df, chosen_well, chosen_depth)

            fmt_label = {
                'las': 'LAS 2.0',
                'excel': 'Excel',
                'forward_kv': 'Forward / CIFLog 测井文本',
                'hash_header': '#表头测井文本',
            }.get(self._detected_format, '文本表格')
            rlev_txt = f' · 文件步长 RLEV={self._detected_rlev:g} m' if self._detected_rlev else ''
            self.status_lbl.setText(
                f'预览成功（{fmt_label}{rlev_txt}）：共 {len(self.paths)} 个文件，当前预览 {first_path.name}（{len(headers)} 列、预览 {len(df)} 行）。'
                + (f' 井名：{self._meta_well_name}。' if self._meta_well_name else '')
            )
            self._update_target_controls()
        except Exception as exc:
            self.status_lbl.setText(f'预览解析提示：{exc}（可调整表头行、分隔符或编码重试）')
            self.diag_log.setPlainText(f'✗ 解析失败：{exc}')
        finally:
            self._refreshing = False

    @staticmethod
    def _normalize_unit_hint(key: str, raw_unit: str) -> str:
        u = (raw_unit or '').strip()
        if not u:
            return CANONICAL_UNITS.get(key, '')
        low = u.lower().replace(' ', '')
        if key == 'AC' and low in ('us/f', 'us/ft', 'usec/ft'):
            return 'us/ft'
        if key == 'AC' and low in ('us/m', 'usec/m'):
            return 'us/m'
        if key == 'DEN' and low in ('g/cm3', 'g/cc', 'g/c3', 'gm/cc'):
            return 'g/cc'
        if key == 'DEN' and low in ('kg/m3', 'kg/m^3'):
            return 'kg/m3'
        if key in ('Pp', '实测压力') and low == 'mpa':
            return 'MPa'
        if key in ('Pp', '实测压力') and low == 'kpa':
            return 'kPa'
        if key in ('Pp', '实测压力') and low == 'psi':
            return 'psi'
        if key in UNITS and u in UNITS[key]:
            return u
        return u if key not in UNITS else CANONICAL_UNITS.get(key, u)

    def resolved_target_well(self) -> str:
        if self.target_mode.currentData() == 'target':
            return self.target_well_combo.currentText().strip()
        return self._meta_well_name if (self._las_mode and self._meta_well_name and not self.well_column.currentText().strip()) else ''

    def definitions(self):
        result = []
        depth_col = self.depth.currentText().strip()
        well_col = self.well_column.currentText().strip()
        for idx, col_name in enumerate(self._headers):
            if idx >= len(self._attr_combos):
                break
            attr = self._attr_combos[idx].currentText().strip()
            if attr in (_ATTR_SKIP, _ATTR_WELL, _ATTR_DEPTH):
                continue
            if col_name in (depth_col, well_col):
                continue
            unit = self._unit_combos[idx].currentText().strip() if idx < len(self._unit_combos) else ''
            result.append(
                dict(
                    column=col_name,
                    name=attr,
                    unit=unit,
                    role='measurement' if self.measured else 'curve',
                    _col_index=idx,
                )
            )
        return result

    def validate_accept(self):
        errors, _ = self._collect_validation_issues()
        if errors:
            QMessageBox.warning(self, '请修正导入配置', '\n'.join(f'• {e}' for e in errors))
            return
        self.accept()

    def specs(self):
        target_well = self.resolved_target_well()
        well_col = self.well_column.currentText().strip()
        use_filter = bool(target_well and well_col and self.filter_well_cb.isChecked())
        effective_well_col = well_col if (not target_well or use_filter) else ''
        opts = self.import_options()
        use_opts = None if self._is_standard_simple_csv_xlsx() else opts
        clean_defs = [{k: v for k, v in d.items() if k != '_col_index'} for d in self.definitions()]
        resample_step = float(self.resample_step_spin.value()) if self.resample_cb.isChecked() else None
        resample_dir = None
        if resample_step is not None and self.parent() is not None and hasattr(self.parent(), 'project'):
            proj = self.parent().project
            if hasattr(proj, 'resolve'):
                resample_dir = str(Path(proj.resolve(proj.settings.get('output_dir', 'outputs'))) / 'resampled_imports')
        return [
            dict(
                path=str(p),
                well_column=effective_well_col,
                depth_column=self.depth.currentText(),
                depth_unit=self.depth_unit.currentText(),
                forced_well=target_well,
                filter_forced_well=use_filter,
                drop_invalid_depth=self.drop_invalid_depth_cb.isChecked(),
                dedupe_depth=self.dedupe_depth_cb.isChecked(),
                import_options=use_opts,
                resample_step=resample_step,
                resample_output_dir=resample_dir,
                definitions=clean_defs,
            )
            for p in self.paths
        ]


class ImportWorker(QThread):
    imported = Signal(list)
    problem = Signal(str)

    def __init__(self, specs, parent):
        super().__init__(parent)
        self.specs = specs

    def run(self):
        for spec in self.specs:
            if self.isInterruptionRequested():
                return
            try:
                spec = deepcopy(spec)
                path = spec.pop('path')
                training_default = spec.pop('training_default', True)
                import_opts = spec.get('import_options')
                headers = read_table(Path(path), nrows=0, import_options=import_opts).columns
                mapping = infer_columns(headers, {'well': spec['well_column'], 'Depth': spec['depth_column']})
                if spec['well_column'] and mapping['well'] not in headers:
                    if 'default_units' in spec:
                        spec['well_column'] = ''
                    else:
                        raise ValueError('缺少井名列，请单独导入并设置映射')
                spec['well_column'] = mapping['well'] if spec['well_column'] else ''
                spec['depth_column'] = mapping['Depth']
                for definition in spec.get('definitions') or []:
                    if definition['column'] not in headers:
                        definition['column'] = infer_columns(headers, {definition['name']: definition['column']})[definition['name']]
                legacy_columns = spec.pop('legacy_columns', None)
                if legacy_columns:
                    inferred = infer_columns(headers, legacy_columns)
                    spec['logical_names'] = {source: key for key, source in inferred.items()}
                wells = inspect_curve_file(path, **spec)
                for well in wells:
                    well['_training_default'] = training_default
                self.imported.emit(wells)
            except Exception as exc:
                self.problem.emit(f'{Path(spec.get("path", path)).name}：{exc}')


from .well_curve_viewer import CurveViewer, CurveReader


class WellLibrary:
    def __init__(self, owner):
        self.owner = owner
        self.wells = []
        self.worker = None
        self.errors = []
        self.active = False
        self.loading = False
        self.generation = 0
        self.training_card = Card('训练数据：选择井、输入曲线与预测目标')
        layout = QVBoxLayout(self.training_card)
        row = QHBoxLayout()
        self.well_list = QListWidget()
        self.well_list.setMinimumHeight(140)
        self.well_list.setMaximumHeight(220)
        self.feature_list = QListWidget()
        self.feature_list.setMinimumHeight(140)
        self.feature_list.setMaximumHeight(220)
        for title, widget in [('参与训练的井', self.well_list), ('模型输入曲线（可多选）', self.feature_list)]:
            box = QVBoxLayout()
            box.addWidget(QLabel(title))
            box.addWidget(widget)
            row.addLayout(box, 1)
        layout.addLayout(row)
        form = QFormLayout()
        self.target = QComboBox()
        form.addRow('预测目标曲线（独立于输入）', self.target)
        align_row = QWidget()
        align_lay = QHBoxLayout(align_row)
        align_lay.setContentsMargins(0, 0, 0, 0)
        align_lay.setSpacing(6)
        self.target_alignment = QComboBox()
        self.target_alignment.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.target_alignment.setMinimumContentsLength(12)
        self.target_alignment.addItem('精确深度匹配（常规连续曲线）', 'exact')
        self.target_alignment.addItem('稀疏散点对齐（从测井线性取特征，不插值目标）', 'sparse_linear')
        self.target_alignment.setToolTip(
            '常规连续曲线选“精确深度匹配”；岩心实测 TOC / 孔隙度 / 稀疏测压点选“稀疏散点对齐”，'
            '保留全部真实散点深度，仅在连续测井曲线相邻有效点间线性取特征值（不外推、不跨空值）。'
        )
        self.target_max_gap = QDoubleSpinBox()
        self.target_max_gap.setRange(0.0, 100.0)
        self.target_max_gap.setDecimals(2)
        self.target_max_gap.setSingleStep(0.25)
        self.target_max_gap.setSuffix(' m')
        self.target_max_gap.setSpecialValueText('间距: 自动')
        self.target_max_gap.setToolTip('稀疏散点对齐时允许相邻测井点的最大深度间隔（0 = 自动，取 5 倍测井中位步长）。')
        self.target_max_gap.setFixedWidth(104)
        self.target_max_gap.setEnabled(False)
        align_lay.addWidget(self.target_alignment, 1)
        align_lay.addWidget(self.target_max_gap)
        form.addRow('目标深度对齐', align_row)
        layout.addLayout(form)
        self.note = QLabel('从左侧“井”节点右键新建井或导入数据。不同文件曲线按相同深度匹配，不自动插值；训练会检查所选井是否缺少曲线。')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.well_list.itemChanged.connect(self.selection_changed)
        self.feature_list.itemChanged.connect(self.selection_changed)
        self.target.currentTextChanged.connect(self.selection_changed)
        self.target_alignment.currentIndexChanged.connect(self._alignment_changed)
        self.training_card.hide()

    def _alignment_changed(self, *_):
        sparse = self.target_alignment.currentData() == 'sparse_linear'
        self.target_max_gap.setEnabled(sparse)
        self.selection_changed()

    def checked(self, widget):
        return [widget.item(i).text() for i in range(widget.count()) if widget.item(i).checkState() == Qt.CheckState.Checked]

    def well_names(self) -> list[str]:
        return [w['name'] for w in self.wells]

    def get_well(self, name: str):
        return next((w for w in self.wells if w['name'] == name), None)

    def create_well(self, name: str, *, wellhead: dict | None = None, formations: list[dict] | None = None, notes: str = '') -> dict:
        """Create a new well object in the library (can start with only a well name)."""
        clean = str(name or '').strip()
        if not clean:
            raise ValueError('井名不能为空')
        if self.get_well(clean) is not None:
            raise ValueError(f'项目中已存在名为“{clean}”的井')
        entry = dict(name=clean, curves=[])
        if wellhead:
            entry['wellhead'] = deepcopy(wellhead)
        if formations is not None:
            entry['formations'] = deepcopy(formations)
        if notes:
            entry['notes'] = str(notes)
        self.wells.append(entry)
        self.active = True
        self.refresh()
        return entry

    def populate(self, cfg):
        self.generation += 1
        self.stop()
        self.wells = deepcopy(cfg.get('project_data', {}).get('wells', []))
        self.active = True
        data = cfg.get('data', {})
        align = str(data.get('target_alignment', 'exact') or 'exact')
        self.target_alignment.blockSignals(True)
        self.target_alignment.setCurrentIndex(max(0, self.target_alignment.findData(align)))
        self.target_alignment.blockSignals(False)
        self.target_max_gap.setValue(float(data.get('target_max_gap_m', 0.0) or 0.0))
        self.target_max_gap.setEnabled(align == 'sparse_linear')
        self.refresh(data.get('development_wells', []), data.get('features', list(FEATURES)), data.get('target_curve', 'Pp'))

    def refresh(self, selected=None, features=None, target=None):
        selected = self.checked(self.well_list) if selected is None else selected
        features = self.checked(self.feature_list) if features is None else features
        target = target or self.target.currentText() or 'Pp'
        names = list(dict.fromkeys(c['name'] for well in self.wells for c in well['curves'] if c.get('role') not in ('measurement', 'prediction') and c.get('axis_domain') != 'time'))
        self.loading = True
        self.well_list.clear()
        self.feature_list.clear()
        self.target.clear()
        well_names = {well['name'] for well in self.wells}
        for name in dict.fromkeys([*selected, *[well['name'] for well in self.wells]]):
            if name not in well_names:
                continue
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
            self.well_list.addItem(item)
        for name in dict.fromkeys([*features, *names]):
            if name == 'Pp':
                continue
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in features else Qt.CheckState.Unchecked)
            self.feature_list.addItem(item)
        pressure_first = list(dict.fromkeys(
            c['name'] for well in self.wells for c in well['curves']
            if c.get('role') not in ('prediction',) and c.get('axis_domain') != 'time'
            and c['name'] != 'Depth' and (c['name'] == 'Pp' or c.get('unit') in UNITS['Pp'])
        ))
        other_targets = list(dict.fromkeys(
            c['name'] for well in self.wells for c in well['curves']
            if c.get('role') not in ('prediction',) and c.get('axis_domain') != 'time'
            and c['name'] != 'Depth' and c['name'] not in pressure_first
        ))
        target_names = [*pressure_first, *other_targets]
        self.target.addItems(target_names)
        if target in target_names:
            self.target.setCurrentText(target)
        elif target_names:
            self.target.setCurrentIndex(0)
        else:
            self.target.setCurrentIndex(-1)
        self.target.setPlaceholderText('请先导入目标曲线（如 Pp、TOC、PHI、AC 等）')
        self.loading = False
        self.training_card.setVisible(self.active)
        self.selection_changed()
        if hasattr(self.owner, 'well_prediction'):
            self.owner.well_prediction.refresh_library()
        if hasattr(self.owner, 'traditional'):
            self.owner.traditional.refresh_library()
        if hasattr(self.owner, 'rock_physics'):
            self.owner.rock_physics.workflow.refresh_library()
        if hasattr(self.owner, 'shell'):
            self.owner.shell.signature = None
            self.owner.shell.refresh_tree()

    def current_target_unit(self) -> str:
        target = self.target.currentText().strip()
        if not target:
            return ''
        if target in UNITS:
            return CANONICAL_UNITS[target]
        selected = set(self.checked(self.well_list))
        for pool in ([w for w in self.wells if w['name'] in selected], self.wells):
            for well in pool:
                for curve in well['curves']:
                    if curve['name'] == target:
                        u = str(curve.get('unit', '') or '').strip()
                        return CANONICAL_UNITS['Pp'] if u in UNITS['Pp'] else u
        return ''

    def selection_changed(self, *_):
        if self.loading:
            return
        from .config import is_pressure_target
        target = self.target.currentText().strip()
        t_unit = self.current_target_unit()
        is_press = is_pressure_target(target, t_unit) if target else True
        self.loading = True
        for i in range(self.feature_list.count()):
            item = self.feature_list.item(i)
            flags = item.flags() | Qt.ItemFlag.ItemIsEnabled
            if item.text() == target:
                item.setCheckState(Qt.CheckState.Unchecked)
                flags &= ~Qt.ItemFlag.ItemIsEnabled
            item.setFlags(flags)
        self.loading = False
        unit_disp = f'（{t_unit}）' if t_unit else '（无单位）'
        sparse_mode = hasattr(self, 'target_alignment') and self.target_alignment.currentData() == 'sparse_linear'
        align_tip = '稀疏散点模式：保留真实目标深度，从连续测井曲线线性取特征（不插值目标）。' if sparse_mode else '常规曲线按精确深度匹配，不自动插值。'
        if target and not is_press:
            self.note.setText(
                f'当前预测目标：{target}{unit_disp}。{align_tip}'
                '非压力目标已自动关闭 Eaton 物理约束，预测后不换算压力系数，并按「预测·目标·算法」归入对应井下。'
            )
        else:
            self.note.setText(f'{align_tip}输入按清单顺序保存到模型；目标曲线不能勾选为输入；Eaton 物理约束仅适用于孔隙压力（MPa）目标且需要 Depth 和 AC。')
        if hasattr(self.owner, 'update_physics_availability'):
            self.owner.update_physics_availability()
        if hasattr(self.owner, 'well_prediction') and hasattr(self.owner, 'bundle_path'):
            self.owner.well_prediction.update_model_target_info(self.owner.bundle_path.text())

    def selected_units(self):
        units = {}
        selected = set(self.checked(self.well_list))
        for well in self.wells:
            if well['name'] in selected:
                for curve in well['curves']:
                    u = str(curve.get('unit', '') or '').strip()
                    units.setdefault(curve['name'], CANONICAL_UNITS.get(curve['name'], u))
        target = self.target.currentText().strip()
        if target and target not in units:
            units[target] = self.current_target_unit()
        return units

    def import_files(self, well='', measured=False):
        if self.worker is not None:
            QMessageBox.information(self.owner, '正在导入', '请等待当前批次导入结束。')
            return
        self.import_file_paths([], well=well, measured=measured)

    def import_file_paths(self, paths, well='', measured=False):
        if self.worker is not None:
            QMessageBox.information(self.owner, '正在导入', '请等待当前批次导入结束。')
            return
        dialog = None
        try:
            start_dir = str(self.owner.project.path.parent) if hasattr(self.owner, 'project') else ''
            dialog = CurveImportDialog(
                self.owner,
                list(paths or []),
                well,
                measured,
                existing_wells=self.well_names(),
                start_dir=start_dir,
            )
            if dialog.exec() == QDialog.DialogCode.Accepted:
                specs = dialog.specs()
                if specs:
                    self.import_specs(specs)
        except Exception as exc:
            QMessageBox.warning(self.owner, '无法读取文件', str(exc))
        finally:
            if dialog is not None:
                if hasattr(dialog, 'screen_guard'):
                    dialog.screen_guard.detach()
                dialog.deleteLater()

    def import_specs(self, specs):
        if self.worker is not None:
            return
        self.errors = []
        worker = ImportWorker(specs, self.owner)
        self.worker = worker
        generation = self.generation
        worker.imported.connect(lambda wells: self.receive(wells) if generation == self.generation else None)
        worker.problem.connect(lambda message: self.errors.append(message) if generation == self.generation else None)
        worker.finished.connect(lambda: self.finished(worker) if generation == self.generation else worker.deleteLater())
        worker.start()
        self.owner.status.setText('正在导入井曲线并检查井名、深度与字段…')

    def receive(self, wells):
        old = {w['name'] for w in self.wells}
        selected = self.checked(self.well_list)
        self.wells = merge_wells(self.wells, wells)
        self.active = True
        selected.extend(
            w['name'] for w in wells
            if w['name'] not in old and w.get('_training_default', True) and any(c['name'] == 'Pp' and c.get('role') not in ('measurement', 'derived', 'prediction') for c in w['curves'])
        )
        self.refresh(selected, self.checked(self.feature_list) or list(FEATURES))

    def finished(self, worker):
        self.worker = None
        worker.deleteLater()
        self.owner.status.setText(f'井库共 {len(self.wells)} 口井；导入结束' + (f'，{len(self.errors)} 个文件失败' if self.errors else ''))
        if self.errors:
            QMessageBox.warning(self.owner, '部分文件未导入', '\n'.join(self.errors))

    def stop(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait()
            self.worker = None

    def migrate_legacy(self, cfg):
        if self.wells or self.worker is not None or cfg['data'].get('training_selection') == 'well_library':
            return
        paths = cfg['data'].get('well_imports', cfg['data'].get('well_files', []))
        if not paths:
            return
        specs = []
        for value in paths:
            path = self.owner.project.resolve(value)
            if not path.is_file():
                continue
            specs.append(
                dict(
                    path=str(path),
                    well_column=cfg['data']['columns']['well'],
                    depth_column=cfg['data']['columns']['Depth'],
                    depth_unit=cfg['data']['units']['Depth'],
                    definitions=None,
                    default_units=cfg['data']['units'],
                    legacy_columns=cfg['data']['columns'],
                )
            )
        generation = self.generation
        if specs:
            QTimer.singleShot(0, lambda: self.import_specs(specs) if generation == self.generation else None)

    def import_spatial(self, kind, well=''):
        from .spatial_asset_dialog import AssetDialog
        from .well_spatial import read_asset
        dialog = None
        try:
            dialog = AssetDialog(
                self.owner,
                None,
                kind,
                forced_well=well,
                start_dir=str(self.owner.project.path.parent),
            )
            if dialog.exec() != QDialog.DialogCode.Accepted:
                return
            asset = dialog.config()
            raw, frame = read_asset(asset)
            names = frame.well.dropna().unique().tolist()
            if not names:
                raise ValueError('没有可关联的井名')
            asset['wells'] = names
            self.owner.catalog.assets.append(asset)
            self.owner.catalog.refresh()
            self.wells = merge_wells(self.wells, [dict(name=str(name), curves=[]) for name in names])
            self.refresh()
        except Exception as exc:
            QMessageBox.warning(self.owner, '无法导入空间数据', str(exc))
        finally:
            if dialog is not None:
                if hasattr(dialog, 'screen_guard'):
                    dialog.screen_guard.detach()
                dialog.deleteLater()
