"""Well object import, universal curve inspection and explicit training selection widgets."""
from copy import deepcopy
from pathlib import Path
import numpy as np
import pandas as pd
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtWidgets import (
    QWidget, QDialog, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel, QComboBox,
    QLineEdit, QPushButton, QFileDialog, QMessageBox, QTableWidget, QTableWidgetItem,
    QDialogButtonBox, QListWidget, QListWidgetItem, QCheckBox, QScrollArea,
    QAbstractItemView, QHeaderView, QSpinBox, QTabWidget, QGridLayout,
)
from .config import FEATURES, UNITS, CANONICAL_UNITS, selected_features, unit_factor
from .data import read_table
from .universal_table import (
    DEFAULT_UNIVERSAL_OPTIONS,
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


class CurveImportDialog(QDialog):
    """Universal well-log and measured-pressure importer with live preview & target-well routing."""

    def __init__(self, parent, paths, well='', measured=False, existing_wells=None):
        super().__init__(parent)
        self.paths = [str(Path(p).resolve()) for p in paths]
        self.forced_well = str(well or '').strip()
        self.measured = bool(measured)
        self._existing_wells = list(dict.fromkeys([*(existing_wells or []), *([self.forced_well] if self.forced_well else [])]))
        self._refreshing = False
        self._las_mode = is_las_file(self.paths[0])
        self._excel_mode = is_excel_file(self.paths[0])
        self._meta_units: dict[str, str] = {}
        self._meta_well_name: str = ""

        self.setWindowTitle('导入实测压力点' if measured else '通用导入井与测井曲线')
        self.resize(900, 740)
        layout = QVBoxLayout(self)
        layout.setSpacing(6)

        header_lbl = QLabel(
            f'共选择 {len(self.paths)} 个文件（预览首文件：{Path(self.paths[0]).name}）。'
            '支持 Excel（多工作表）、CSV、TXT（空格/Tab/逗号/分号）及标准 LAS 2.0 测井文件。'
        )
        header_lbl.setWordWrap(True)
        layout.addWidget(header_lbl)

        # 1. Target well routing + universal file parsing controls
        top_card = Card()
        top_grid = QGridLayout(top_card)
        top_grid.setSpacing(6)

        self.target_mode = QComboBox()
        self.target_mode.addItem('按文件井名列自动分井（无井名列用文件名/LAS井名）', 'auto')
        self.target_mode.addItem('归入指定井（可选已有井或输入新井名）', 'target')
        self.target_well_combo = QComboBox()
        self.target_well_combo.setEditable(True)
        self.target_well_combo.addItems(self._existing_wells)
        if self.forced_well:
            self.target_mode.setCurrentIndex(1)
            self.target_well_combo.setCurrentText(self.forced_well)
        else:
            self.target_mode.setCurrentIndex(0)
        self.filter_well_cb = QCheckBox('多井文件仅提取该井行')
        self.filter_well_cb.setToolTip('若文件包含多口井且指定了目标井：勾选则只读取该井行；取消勾选则整份文件归入该井。')
        self.filter_well_cb.setChecked(True)

        top_grid.addWidget(QLabel('归属方式'), 0, 0)
        top_grid.addWidget(self.target_mode, 0, 1, 1, 2)
        top_grid.addWidget(QLabel('目标井名'), 0, 3)
        top_grid.addWidget(self.target_well_combo, 0, 4)
        top_grid.addWidget(self.filter_well_cb, 0, 5)

        self.sheet_combo = QComboBox()
        self.delimiter = QComboBox()
        for title, val in [('自动识别', 'auto'), ('空格/连续空白', 'whitespace'), ('Tab', '\t'), ('逗号 ,', ','), ('分号 ;', ';'), ('竖线 |', '|')]:
            self.delimiter.addItem(title, val)
        self.encoding = QComboBox()
        for title, val in [('自动 (UTF-8/GBK)', 'auto'), ('UTF-8', 'utf-8-sig'), ('GB18030 / GBK', 'gb18030'), ('Latin-1', 'latin-1')]:
            self.encoding.addItem(title, val)

        top_grid.addWidget(QLabel('工作表'), 1, 0)
        top_grid.addWidget(self.sheet_combo, 1, 1)
        top_grid.addWidget(QLabel('分隔符'), 1, 2)
        top_grid.addWidget(self.delimiter, 1, 3)
        top_grid.addWidget(QLabel('编码'), 1, 4)
        top_grid.addWidget(self.encoding, 1, 5)

        self.header_row = QSpinBox()
        self.header_row.setRange(0, 100000)
        self.header_row.setSpecialValueText('0（无表头）')
        self.header_row.setValue(1)
        self.header_row.setKeyboardTracking(False)

        self.unit_row = QSpinBox()
        self.unit_row.setRange(0, 100000)
        self.unit_row.setSpecialValueText('0（无单位行）')
        self.unit_row.setValue(0)
        self.unit_row.setKeyboardTracking(False)

        self.data_row = QSpinBox()
        self.data_row.setRange(1, 100000)
        self.data_row.setValue(2)
        self.data_row.setKeyboardTracking(False)

        top_grid.addWidget(QLabel('表头行'), 2, 0)
        top_grid.addWidget(self.header_row, 2, 1)
        top_grid.addWidget(QLabel('单位行'), 2, 2)
        top_grid.addWidget(self.unit_row, 2, 3)
        top_grid.addWidget(QLabel('数据起始行'), 2, 4)
        top_grid.addWidget(self.data_row, 2, 5)

        self.well_column = QComboBox()
        self.depth = QComboBox()
        self.depth_unit = QComboBox()
        self.depth_unit.addItems(list(UNITS['Depth']))

        top_grid.addWidget(QLabel('井名列（可留空）'), 3, 0)
        top_grid.addWidget(self.well_column, 3, 1)
        top_grid.addWidget(QLabel('深度列'), 3, 2)
        top_grid.addWidget(self.depth, 3, 3)
        top_grid.addWidget(QLabel('深度单位'), 3, 4)
        top_grid.addWidget(self.depth_unit, 3, 5)

        self.null_values = QLineEdit(str(DEFAULT_UNIVERSAL_OPTIONS['null_values']))
        self.null_values.setPlaceholderText('-999.25, -9999')
        self.drop_invalid_depth_cb = QCheckBox('自动跳过空/非法深度行')
        self.drop_invalid_depth_cb.setChecked(True)
        self.dedupe_depth_cb = QCheckBox('重复深度保留首条')
        self.dedupe_depth_cb.setChecked(True)

        top_grid.addWidget(QLabel('空值标记'), 4, 0)
        top_grid.addWidget(self.null_values, 4, 1, 1, 2)
        top_grid.addWidget(self.drop_invalid_depth_cb, 4, 3, 1, 2)
        top_grid.addWidget(self.dedupe_depth_cb, 4, 5)
        layout.addWidget(top_card)

        # Disable inapplicable format controls
        self.sheet_combo.setEnabled(self._excel_mode)
        self.delimiter.setEnabled((not self._excel_mode) and (not self._las_mode))
        self.encoding.setEnabled(not self._excel_mode)
        for spin in (self.header_row, self.unit_row, self.data_row):
            spin.setEnabled(not self._las_mode)

        # 2. Tabs: Curve Mapping + Raw Preview + Parsed Preview
        self.tabs = QTabWidget()

        curve_page = QWidget()
        curve_lay = QVBoxLayout(curve_page)
        curve_lay.setContentsMargins(4, 4, 4, 4)
        hint = QLabel(
            '勾选需要导入的曲线列，可自由修改统一曲线名与源单位（已知标准曲线自动单位换算，其它任意测井曲线保持原单位导入）。'
        )
        hint.setWordWrap(True)
        curve_lay.addWidget(hint)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(['导入', '源列', '曲线名称', '源单位'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        curve_lay.addWidget(self.table, 1)
        self.tabs.addTab(curve_page, '曲线映射与单位')

        self.raw_preview = QTableWidget(0, 2)
        self.raw_preview.setHorizontalHeaderLabels(['行号', '原始文件内容'])
        self.raw_preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.raw_preview.horizontalHeader().setStretchLastSection(True)
        self.tabs.addTab(self.raw_preview, '原始文件预览（前 40 行）')

        self.parsed_preview = QTableWidget(0, 0)
        self.parsed_preview.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabs.addTab(self.parsed_preview, '解析后数据预览（前 15 行）')

        layout.addWidget(self.tabs, 1)

        self.status_lbl = QLabel('')
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet('color: #475569; font-size: 11px;')
        layout.addWidget(self.status_lbl)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText('确认导入')
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText('取消')
        buttons.accepted.connect(self.validate_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        # Wire live refresh
        self.target_mode.currentIndexChanged.connect(self._update_target_controls)
        self.well_column.currentIndexChanged.connect(self._update_target_controls)
        self.sheet_combo.currentIndexChanged.connect(self._refresh_from_source)
        self.delimiter.currentIndexChanged.connect(self._refresh_from_source)
        self.encoding.currentIndexChanged.connect(self._refresh_from_source)
        self.header_row.valueChanged.connect(self._on_header_or_unit_changed)
        self.unit_row.valueChanged.connect(self._on_header_or_unit_changed)
        self.data_row.valueChanged.connect(self._refresh_from_source)
        self.null_values.editingFinished.connect(self._refresh_from_source)

        self._update_target_controls()
        self._refresh_from_source()
        self.screen_guard = WindowBoundsGuard(self)

    def _update_target_controls(self, *_):
        use_target = self.target_mode.currentData() == 'target'
        self.target_well_combo.setEnabled(use_target)
        has_well_col = bool(self.well_column.currentText().strip())
        self.filter_well_cb.setEnabled(use_target and has_well_col)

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
        if self._las_mode:
            return False
        opts = self.import_options()
        is_default_rows = (opts['header_row'] == 1 and opts['unit_row'] == 0 and opts['data_row'] == 2)
        is_default_fmt = (opts['delimiter'] == 'auto' and opts['encoding'] == 'auto' and not opts['sheet_name'])
        is_simple_ext = Path(self.paths[0]).suffix.lower() in ('.xlsx', '.csv')
        return is_default_rows and is_default_fmt and is_simple_ext and (opts['null_values'] in ('', '-999.25, -9999'))

    def _refresh_from_source(self, *_):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            first_path = Path(self.paths[0])
            opts = self.import_options()

            # Populate raw preview and sheet list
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

            self.raw_preview.setRowCount(len(raw_rows))
            for i, (rnum, text) in enumerate(raw_rows):
                self.raw_preview.setItem(i, 0, QTableWidgetItem(str(rnum)))
                self.raw_preview.setItem(i, 1, QTableWidgetItem(text))
            self.raw_preview.setColumnWidth(0, 65)

            # Parse preview rows
            df, meta = read_universal_table(first_path, opts, nrows=15)
            self._meta_units = dict(meta.get('units') or {})
            self._meta_well_name = str(meta.get('well_name') or '').strip()

            # Fill parsed preview table
            headers = [str(c) for c in df.columns]
            self.parsed_preview.setColumnCount(len(headers))
            self.parsed_preview.setHorizontalHeaderLabels(headers)
            self.parsed_preview.setRowCount(len(df))
            for r in range(len(df)):
                for c in range(len(headers)):
                    v = df.iloc[r, c]
                    self.parsed_preview.setItem(r, c, QTableWidgetItem('' if pd.isna(v) else str(v)))

            # Auto-populate well/depth combos
            mapping = infer_columns(headers, {'well': '井', 'Depth': 'Depth'})
            prev_well = self.well_column.currentText()
            prev_depth = self.depth.currentText()
            self.well_column.blockSignals(True)
            self.well_column.clear()
            self.well_column.addItems([''] + headers)
            if prev_well in headers:
                self.well_column.setCurrentText(prev_well)
            elif mapping['well'] in headers:
                self.well_column.setCurrentText(mapping['well'])
            else:
                self.well_column.setCurrentText('')
            self.well_column.blockSignals(False)

            self.depth.blockSignals(True)
            self.depth.clear()
            self.depth.addItems(headers)
            if prev_depth in headers:
                self.depth.setCurrentText(prev_depth)
            elif mapping['Depth'] in headers:
                self.depth.setCurrentText(mapping['Depth'])
            elif headers:
                self.depth.setCurrentIndex(0)
            self.depth.blockSignals(False)

            # Auto-detect depth unit from LAS / unit_row if available
            d_col = self.depth.currentText()
            d_unit_hint = str(self._meta_units.get(d_col, '')).strip().lower()
            if d_unit_hint in ('ft', 'feet', 'f'):
                self.depth_unit.setCurrentText('ft')
            elif d_unit_hint in ('m', 'meter', 'meters', 'metre'):
                self.depth_unit.setCurrentText('m')

            # If LAS carries a well name and no forced well was chosen, suggest it
            if self._las_mode and self._meta_well_name and not self.forced_well and self.target_mode.currentData() == 'auto':
                if self.target_well_combo.findText(self._meta_well_name) < 0:
                    self.target_well_combo.addItem(self._meta_well_name)

            # Populate curve mapping table
            self.table.setRowCount(0)
            for column in headers:
                if column in (self.well_column.currentText(), self.depth.currentText()):
                    continue
                key = curve_key(column)
                numeric = pd.to_numeric(df[column], errors='coerce').notna().any() if not df.empty else True
                row = self.table.rowCount()
                self.table.insertRow(row)
                checked = QTableWidgetItem()
                checked.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                should_check = (not self.measured and (numeric or key in UNITS)) or (self.measured and key == 'Pp')
                checked.setCheckState(Qt.CheckState.Checked if should_check else Qt.CheckState.Unchecked)
                self.table.setItem(row, 0, checked)
                source = QTableWidgetItem(column)
                source.setFlags(Qt.ItemFlag.ItemIsEnabled)
                self.table.setItem(row, 1, source)
                self.table.setItem(row, 2, QTableWidgetItem('实测压力' if self.measured and key == 'Pp' else key))
                raw_unit = str(self._meta_units.get(column, '')).strip()
                inferred_unit = self._normalize_unit_hint(key, raw_unit)
                self.table.setItem(row, 3, QTableWidgetItem(inferred_unit))

            fmt_label = 'LAS 2.0' if self._las_mode else ('Excel' if self._excel_mode else '文本表格')
            self.status_lbl.setText(
                f'预览成功（{fmt_label}）：识别到 {len(headers)} 列、预览 {len(df)} 行。'
                + (f' LAS 井名：{self._meta_well_name}。' if self._meta_well_name else '')
            )
            self._update_target_controls()
        except Exception as exc:
            self.status_lbl.setText(f'预览解析提示：{exc}（可调整表头行、分隔符或编码重试）')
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
        if key == 'Pp' and low == 'mpa':
            return 'MPa'
        if key == 'Pp' and low == 'kpa':
            return 'kPa'
        if key == 'Pp' and low == 'psi':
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
        for row in range(self.table.rowCount()):
            chk = self.table.item(row, 0)
            if chk is None or chk.checkState() != Qt.CheckState.Checked:
                continue
            column = self.table.item(row, 1).text()
            if column in (self.depth.currentText(), self.well_column.currentText()):
                continue
            name_it = self.table.item(row, 2)
            unit_it = self.table.item(row, 3)
            result.append(
                dict(
                    column=column,
                    name=(name_it.text().strip() if name_it else column),
                    unit=(unit_it.text().strip() if unit_it else ''),
                    role='measurement' if self.measured else 'curve',
                )
            )
        return result

    def validate_accept(self):
        if not self.depth.currentText().strip():
            QMessageBox.warning(self, '检查深度列', '请先选择有效的深度列（如预览列不对，请调整表头行或分隔符）。')
            return
        if self.target_mode.currentData() == 'target' and not self.target_well_combo.currentText().strip():
            QMessageBox.warning(self, '检查目标井', '已选择“归入指定井”，请选择已有井或输入新井名。')
            return
        definitions = self.definitions()
        names = [d['name'] for d in definitions]
        if not names or any(not n or n in ('well', 'Depth', 'source_row', 'Pp_pred') for n in names) or len(names) != len(set(names)):
            QMessageBox.warning(self, '检查曲线名称', '请至少选择一条曲线，名称不能重复或使用保留字段。')
            return
        if self.measured and (len(names) != 1 or definitions[0]['unit'] not in UNITS['Pp']):
            QMessageBox.warning(self, '检查压力单位', '实测点每次选择一条压力列，单位必须为 MPa、kPa 或 psi。')
            return
        for item in definitions:
            if item['name'] in UNITS and item['unit'] not in UNITS[item['name']]:
                QMessageBox.warning(self, '检查单位', f'{item["name"]} 支持的单位：{", ".join(UNITS[item["name"]])}')
                return
        self.accept()

    def specs(self):
        target_well = self.resolved_target_well()
        well_col = self.well_column.currentText().strip()
        use_filter = bool(target_well and well_col and self.filter_well_cb.isChecked())
        # If user chose to assign entire file to target_well without filtering, ignore well_col
        effective_well_col = well_col if (not target_well or use_filter) else ''
        opts = self.import_options()
        use_opts = None if self._is_standard_simple_csv_xlsx() else opts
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
                definitions=self.definitions(),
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
        self.training_card = Card('训练数据：选择井、输入曲线与压力目标')
        layout = QVBoxLayout(self.training_card)
        row = QHBoxLayout()
        self.well_list = QListWidget()
        self.well_list.setMaximumHeight(140)
        self.feature_list = QListWidget()
        self.feature_list.setMaximumHeight(140)
        for title, widget in [('参与训练的井', self.well_list), ('模型输入曲线（可多选）', self.feature_list)]:
            box = QVBoxLayout()
            box.addWidget(QLabel(title))
            box.addWidget(widget)
            row.addLayout(box, 1)
        layout.addLayout(row)
        form = QFormLayout()
        self.target = QComboBox()
        form.addRow('压力目标曲线（独立于输入）', self.target)
        layout.addLayout(form)
        self.note = QLabel('从左侧“井”节点右键新建井或导入数据。不同文件曲线按相同深度匹配，不自动插值；训练会检查所选井是否缺少曲线。')
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.well_list.itemChanged.connect(self.selection_changed)
        self.feature_list.itemChanged.connect(self.selection_changed)
        self.target.currentTextChanged.connect(self.selection_changed)
        self.training_card.hide()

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
        self.refresh(cfg['data'].get('development_wells', []), cfg['data'].get('features', list(FEATURES)), cfg['data'].get('target_curve', 'Pp'))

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
        pressure_names = list(dict.fromkeys(c['name'] for well in self.wells for c in well['curves'] if c.get('role') not in ('measurement', 'derived', 'prediction') and c.get('unit') in UNITS['Pp']))
        self.target.addItems(pressure_names)
        self.target.setCurrentText(target)
        if target not in pressure_names:
            self.target.setCurrentIndex(-1)
        self.target.setPlaceholderText('请先导入压力目标曲线（MPa / kPa / psi）')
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

    def selection_changed(self, *_):
        if self.loading:
            return
        self.loading = True
        for i in range(self.feature_list.count()):
            item = self.feature_list.item(i)
            flags = item.flags() | Qt.ItemFlag.ItemIsEnabled
            if item.text() == self.target.currentText():
                item.setCheckState(Qt.CheckState.Unchecked)
                flags &= ~Qt.ItemFlag.ItemIsEnabled
            item.setFlags(flags)
        self.loading = False
        self.note.setText('不同曲线按相同深度匹配，不自动插值；输入按清单顺序保存到模型。压力目标不能勾选为输入。Eaton 约束需要 Depth 和 AC。')

    def selected_units(self):
        units = {}
        selected = set(self.checked(self.well_list))
        for well in self.wells:
            if well['name'] in selected:
                for curve in well['curves']:
                    units.setdefault(curve['name'], CANONICAL_UNITS.get(curve['name'], curve.get('unit', '')))
        return units

    def import_files(self, well='', measured=False):
        if self.worker is not None:
            QMessageBox.information(self.owner, '正在导入', '请等待当前批次导入结束。')
            return
        title = (f'为井 {well} 导入实测压力点' if well else '导入实测压力点') if measured else (f'为井 {well} 导入测井曲线' if well else '导入井与测井曲线')
        paths, _ = QFileDialog.getOpenFileNames(self.owner, title, str(self.owner.project.path.parent), WELL_FILE_FILTER)
        if not paths:
            return
        self.import_file_paths(paths, well=well, measured=measured)

    def import_file_paths(self, paths, well='', measured=False):
        if self.worker is not None:
            QMessageBox.information(self.owner, '正在导入', '请等待当前批次导入结束。')
            return
        if not paths:
            return
        dialog = None
        try:
            dialog = CurveImportDialog(self.owner, list(paths), well, measured, existing_wells=self.well_names())
            if dialog.exec() == QDialog.DialogCode.Accepted:
                self.import_specs(dialog.specs())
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
        title = (f'为井 {well} 导入井口坐标' if well else '导入井口坐标') if kind == 'coordinates' else (f'为井 {well} 导入井轨迹' if well else '导入井轨迹')
        path, _ = QFileDialog.getOpenFileName(
            self.owner,
            title,
            str(self.owner.project.path.parent),
            '井数据 (*.xlsx *.xls *.csv *.txt *.dat);;所有文件 (*)',
        )
        if not path:
            return
        dialog = None
        try:
            dialog = AssetDialog(self.owner, path, kind, forced_well=well)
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
