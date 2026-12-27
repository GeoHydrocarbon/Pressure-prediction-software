"""BasinMod 1-D spreadsheet-style data editors with multi-step Undo/Redo, pickers, I/O, and live plotting."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QBrush, QColor, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from ..charts import FigureStyle
from ..plot_frame import PlotResizeControls
from ..ui_style import AspectPreview, WindowBoundsGuard, cleanup_dialog
from .guo_overpressure import (
    PALEO_PRESSURE_KIND_CHOICES,
    PALEO_PRESSURE_ROLE_CHOICES,
    TECTONIC_PHASE_STRATEGY_CHOICES,
    TECTONIC_POROSITY_MODE_CHOICES,
    PaleoPressurePoint,
)
from .kinetics import KINETIC_PRESETS, build_kinetic_presets
from .lithology import BASINMOD_LITHOLOGIES, LITHOLOGY_CN_NAMES, LITHOLOGY_COLORS, LITHOLOGY_ORDER
from .plotting import (
    _configure_fonts,
    apply_figure_style,
    build_heat_flow_preview_figure,
    build_ro_preview_figure,
    build_strat_column_figure,
)
from .widgets import (
    apply_basin_style_inplace,
    default_basin_figure_style,
    open_basin_style_dialog,
)
from .service import (
    THERMAL_MODEL_CHOICES,
    default_rifting_episodes,
    estimate_present_hf_from_bht,
    export_table_rows_to_file,
    import_table_rows_from_file,
)
from .solver import compute_rifting_heat_flow_details, compute_rifting_heat_flow_history


PICKER_LIST_QSS = (
    "QListWidget { background: #FFFFFF; border: 1px solid #94A3B8; border-radius: 2px; outline: none; font-size: 12px; }"
    "QListWidget::item { padding: 4px 8px; border-radius: 0px; }"
    "QListWidget::item:selected { background: #2563EB; color: #FFFFFF; }"
)


# ---------------------------------------------------------------------------
# Reusable Matplotlib Preview Dialog with Native Toolbar + Mouse Aspect Resize
# ---------------------------------------------------------------------------

class QuickPlotDialog(QDialog):
    """Interactive Matplotlib preview dialog with native toolbar & mouse-draggable aspect ratio."""

    def __init__(self, title: str, figure: Figure, default_filename: str = "basin_plot.png", parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(860, 580)
        self._default_filename = default_filename

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        self.canvas = FigureCanvasQTAgg(figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        w_in, h_in = figure.get_size_inches()
        self._default_size_cm = (round(w_in * 2.54, 1), round(h_in * 2.54, 1))
        self.plot_style = default_basin_figure_style(
            width_cm=w_in * 2.54,
            height_cm=h_in * 2.54,
            dpi=300,
        )
        apply_figure_style(figure, self.plot_style)

        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)
        top_row.addWidget(self.toolbar, 1)
        style_btn = QPushButton("字体/样式…")
        style_btn.clicked.connect(self.choose_plot_style)
        top_row.addWidget(style_btn)
        copy_btn = QPushButton("复制图片")
        copy_btn.setToolTip("复制当前高清图件到剪贴板（≥300 DPI）")
        copy_btn.clicked.connect(self.copy_to_clipboard)
        top_row.addWidget(copy_btn)
        export_btn = QPushButton("导出高清图件…")
        export_btn.clicked.connect(self.choose_export)
        top_row.addWidget(export_btn)
        root.addLayout(top_row)

        self.aspect_preview = AspectPreview(self.canvas)
        self.preview_controls = PlotResizeControls(self.aspect_preview, "basin_quick", self)
        root.addWidget(self.preview_controls)

        scroll = QScrollArea()
        scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self.aspect_preview)
        root.addWidget(scroll, 1)

        self.aspect_preview.set_plot_size(w_in * 2.54, h_in * 2.54)
        self.canvas.draw_idle()
        from ..plot_settings import install_hover_cursor, register_plot_style_target
        install_hover_cursor(self.canvas)
        register_plot_style_target(self, "apply_plot_style_inplace")
        self.screen_guard = WindowBoundsGuard(self)

    def copy_to_clipboard(self) -> None:
        from ..plot_settings import copy_figure_to_clipboard
        try:
            copy_figure_to_clipboard(self.canvas, self.plot_style)
        except Exception as exc:
            QMessageBox.warning(self, "复制图片失败", str(exc))

    def apply_plot_style_inplace(self, new_style: FigureStyle) -> None:
        self.plot_style = apply_basin_style_inplace(
            self.canvas,
            self.aspect_preview,
            self.plot_style,
            new_style,
        )

    def choose_plot_style(self) -> None:
        updated = open_basin_style_dialog(
            self,
            self.plot_style,
            on_apply=self.apply_plot_style_inplace,
            default_style=default_basin_figure_style(*self._default_size_cm, dpi=300),
        )
        if updated is not None:
            self.apply_plot_style_inplace(updated)

    def choose_export(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出图件",
            self._default_filename,
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
        )
        if not path:
            return
        try:
            self.canvas.figure.savefig(path, dpi=self.plot_style.dpi)
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))


# ---------------------------------------------------------------------------
# SpreadsheetTable with Excel Copy/Paste + Multi-step Ctrl+Z / Ctrl+Y Undo/Redo
# ---------------------------------------------------------------------------

class SpreadsheetTable(QTableWidget):
    """QTableWidget with rectangular multi-cell copy/paste, Delete, row ops, and multi-step Undo/Redo."""

    MAX_UNDO_STEPS = 60

    def __init__(
        self,
        rows: int = 0,
        cols: int = 0,
        *,
        highlight_cols: set[int] | None = None,
        readonly_cols: set[int] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(rows, cols, parent)
        self.highlight_cols: set[int] = set(highlight_cols or ())
        self.readonly_cols: set[int] = set(readonly_cols or ())
        self._undo_stack: list[list[list[str]]] = []
        self._redo_stack: list[list[list[str]]] = []
        self._last_snapshot: list[list[str]] = []
        self._restoring_history = False

        self.setSelectionMode(QAbstractItemView.SelectionMode.ContiguousSelection)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectItems)
        self.verticalHeader().setDefaultSectionSize(24)
        self.horizontalHeader().setStretchLastSection(False)
        self.setAlternatingRowColors(False)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.customContextMenuRequested.connect(self._open_context_menu)
        self.itemChanged.connect(self._on_item_changed_for_undo)
        self.setStyleSheet(
            "QTableWidget { background: #FFFFFF; gridline-color: #CBD5E1; border: 1px solid #94A3B8; font-size: 12px; }"
            "QHeaderView::section { background: #E2E8F0; color: #0F172A; font-weight: 600; padding: 5px 6px; "
            "border: none; border-right: 1px solid #CBD5E1; border-bottom: 1px solid #94A3B8; }"
            "QTableWidget::item:selected { background: #BFDBFE; color: #0F172A; }"
        )

    def make_item(self, text: str, col: int, *, align_right: bool = False) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        if align_right:
            item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        if col in self.highlight_cols:
            item.setBackground(QBrush(QColor("#FEF9C3")))
        if col in self.readonly_cols:
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        return item

    def apply_row_formatting(self, row: int) -> None:
        for col in range(self.columnCount()):
            item = self.item(row, col)
            if item is None:
                item = self.make_item("", col)
                self.setItem(row, col, item)
            else:
                if col in self.highlight_cols:
                    item.setBackground(QBrush(QColor("#FEF9C3")))
                if col in self.readonly_cols:
                    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)

    # ---- Undo / Redo Snapshot Stack ----
    def snapshot(self) -> list[list[str]]:
        rows: list[list[str]] = []
        for r in range(self.rowCount()):
            row_vals = []
            for c in range(self.columnCount()):
                it = self.item(r, c)
                row_vals.append(it.text() if it is not None else "")
            rows.append(row_vals)
        return rows

    def reset_undo_history(self) -> None:
        """Mark the current table contents as the initial baseline for Ctrl+Z undo."""
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._last_snapshot = self.snapshot()

    def push_undo_snapshot(self, snap: list[list[str]] | None = None) -> None:
        """Push a snapshot onto the undo stack before a programmatic or batch mutation."""
        data = deepcopy(snap if snap is not None else self._last_snapshot or self.snapshot())
        if self._undo_stack and self._undo_stack[-1] == data:
            return
        self._undo_stack.append(data)
        if len(self._undo_stack) > self.MAX_UNDO_STEPS:
            self._undo_stack.pop(0)
        self._redo_stack.clear()

    def commit_snapshot(self) -> None:
        self._last_snapshot = self.snapshot()

    def _on_item_changed_for_undo(self, _item: QTableWidgetItem) -> None:
        if self._restoring_history:
            return
        curr = self.snapshot()
        if curr != self._last_snapshot:
            if self._last_snapshot or self.rowCount() > 0:
                self.push_undo_snapshot(self._last_snapshot)
            self._last_snapshot = curr

    def restore_snapshot(self, snap: list[list[str]]) -> None:
        self._restoring_history = True
        self.blockSignals(True)
        try:
            self.setRowCount(len(snap))
            for r, row_vals in enumerate(snap):
                for c in range(self.columnCount()):
                    txt = row_vals[c] if c < len(row_vals) else ""
                    existing = self.item(r, c)
                    if existing is None:
                        self.setItem(r, c, self.make_item(txt, c))
                    else:
                        existing.setText(txt)
                self.apply_row_formatting(r)
        finally:
            self.blockSignals(False)
            self._restoring_history = False
        self._last_snapshot = self.snapshot()
        if self.rowCount() > 0 and self.columnCount() > 0:
            it = self.item(0, 0)
            if it is not None:
                self._restoring_history = True
                try:
                    self.itemChanged.emit(it)
                finally:
                    self._restoring_history = False

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        curr = self.snapshot()
        prev = self._undo_stack.pop()
        self._redo_stack.append(curr)
        self.restore_snapshot(prev)
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        curr = self.snapshot()
        nxt = self._redo_stack.pop()
        self._undo_stack.append(curr)
        self.restore_snapshot(nxt)
        return True

    def _selected_bounds(self) -> tuple[int, int, int, int] | None:
        ranges = self.selectedRanges()
        if not ranges:
            r, c = self.currentRow(), self.currentColumn()
            if r >= 0 and c >= 0:
                return r, r, c, c
            return None
        top = min(rg.topRow() for rg in ranges)
        bot = max(rg.bottomRow() for rg in ranges)
        left = min(rg.leftColumn() for rg in ranges)
        right = max(rg.rightColumn() for rg in ranges)
        return top, bot, left, right

    def copy_selection(self) -> str:
        bounds = self._selected_bounds()
        if bounds is None:
            return ""
        top, bot, left, right = bounds
        lines = []
        for r in range(top, bot + 1):
            row_vals = []
            for c in range(left, right + 1):
                item = self.item(r, c)
                row_vals.append(item.text() if item is not None else "")
            lines.append("\t".join(row_vals))
        tsv = "\n".join(lines)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(tsv)
        return tsv

    def paste_selection(self, text: str | None = None) -> int:
        if text is None:
            cb = QApplication.clipboard()
            text = cb.text() if cb is not None else ""
        if not text:
            return 0
        raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if raw_lines and raw_lines[-1] == "":
            raw_lines = raw_lines[:-1]
        if not raw_lines:
            return 0

        bounds = self._selected_bounds()
        start_r = bounds[0] if bounds is not None else max(self.currentRow(), 0)
        start_c = bounds[2] if bounds is not None else max(self.currentColumn(), 0)

        before = self.snapshot()
        pasted = 0
        self.blockSignals(True)
        try:
            for dr, line in enumerate(raw_lines):
                r = start_r + dr
                while r >= self.rowCount():
                    new_r = self.rowCount()
                    self.insertRow(new_r)
                    self.apply_row_formatting(new_r)
                if "\t" in line:
                    cells = line.split("\t")
                elif self.columnCount() > 1 and ("," in line or "，" in line):
                    cells = [part for part in line.replace("，", ",").split(",")]
                else:
                    cells = [line]
                for dc, val in enumerate(cells):
                    c = start_c + dc
                    if c >= self.columnCount() or c in self.readonly_cols:
                        continue
                    cleaned = val.strip()
                    if len(cleaned) >= 2 and cleaned[0] == '"' and cleaned[-1] == '"':
                        cleaned = cleaned[1:-1].replace('""', '"').strip()
                    item = self.item(r, c)
                    if item is not None and not (item.flags() & Qt.ItemFlag.ItemIsEditable):
                        continue
                    if item is None:
                        item = self.make_item(cleaned, c)
                        self.setItem(r, c, item)
                    else:
                        item.setText(cleaned)
                    pasted += 1
        finally:
            self.blockSignals(False)

        if pasted > 0:
            self.push_undo_snapshot(before)
            self.commit_snapshot()
            if start_r < self.rowCount() and start_c < self.columnCount():
                item = self.item(start_r, start_c)
                if item is not None:
                    self._restoring_history = True
                    try:
                        self.itemChanged.emit(item)
                    finally:
                        self._restoring_history = False
        return pasted

    def clear_selection(self) -> None:
        bounds = self._selected_bounds()
        if bounds is None:
            return
        before = self.snapshot()
        top, bot, left, right = bounds
        changed = False
        self.blockSignals(True)
        try:
            for r in range(top, bot + 1):
                for c in range(left, right + 1):
                    if c in self.readonly_cols:
                        continue
                    item = self.item(r, c)
                    if item is not None and (item.flags() & Qt.ItemFlag.ItemIsEditable) and item.text():
                        item.setText("")
                        changed = True
        finally:
            self.blockSignals(False)
        if changed:
            self.push_undo_snapshot(before)
            self.commit_snapshot()
            it = self.item(top, left)
            if it is not None:
                self._restoring_history = True
                try:
                    self.itemChanged.emit(it)
                finally:
                    self._restoring_history = False

    def cut_selection(self) -> None:
        self.copy_selection()
        self.clear_selection()

    def insert_blank_row(self, at_row: int | None = None) -> int:
        before = self.snapshot()
        row = self.rowCount() if at_row is None or at_row < 0 or at_row > self.rowCount() else at_row
        self.blockSignals(True)
        try:
            self.insertRow(row)
            self.apply_row_formatting(row)
        finally:
            self.blockSignals(False)
        self.push_undo_snapshot(before)
        self.commit_snapshot()
        return row

    def delete_selected_rows(self) -> None:
        bounds = self._selected_bounds()
        if bounds is None:
            return
        before = self.snapshot()
        top, bot, _, _ = bounds
        self.blockSignals(True)
        try:
            for r in range(min(bot, self.rowCount() - 1), max(top, 0) - 1, -1):
                self.removeRow(r)
        finally:
            self.blockSignals(False)
        self.push_undo_snapshot(before)
        self.commit_snapshot()

    def clear_all_rows(self) -> None:
        if self.rowCount() == 0:
            return
        self.push_undo_snapshot(self.snapshot())
        self.blockSignals(True)
        try:
            self.setRowCount(0)
        finally:
            self.blockSignals(False)
        self.commit_snapshot()

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.matches(QKeySequence.StandardKey.Undo):
            self.undo()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Redo):
            self.redo()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Copy):
            self.copy_selection()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Paste):
            self.paste_selection()
            event.accept()
            return
        if event.matches(QKeySequence.StandardKey.Cut):
            self.cut_selection()
            event.accept()
            return
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace) and self.state() != QAbstractItemView.State.EditingState:
            self.clear_selection()
            event.accept()
            return
        super().keyPressEvent(event)

    def _open_context_menu(self, pos) -> None:
        menu = QMenu(self)
        act_undo = menu.addAction("撤销 (Ctrl+Z)", self.undo)
        act_undo.setEnabled(self.can_undo())
        act_redo = menu.addAction("重做 (Ctrl+Y)", self.redo)
        act_redo.setEnabled(self.can_redo())
        menu.addSeparator()
        menu.addAction("复制选区 (Ctrl+C)", self.copy_selection)
        menu.addAction("粘贴 (Ctrl+V)", lambda: self.paste_selection())
        menu.addAction("剪切 (Ctrl+X)", self.cut_selection)
        menu.addAction("清空选中单元格 (Del)", self.clear_selection)
        menu.addSeparator()
        row = self.indexAt(pos).row()
        menu.addAction("在上方插入行", lambda: self.insert_blank_row(max(row, 0)))
        menu.addAction("在下方插入行", lambda: self.insert_blank_row(row + 1 if row >= 0 else self.rowCount()))
        menu.addAction("删除选中行", self.delete_selected_rows)
        menu.exec(self.viewport().mapToGlobal(pos))


# ---------------------------------------------------------------------------
# BasinMod-style Double-Click Pickers (Lithology & Organofacies/Kerogens)
# ---------------------------------------------------------------------------

class LithologyPickerDialog(QDialog):
    """BasinMod-style lithology selector listing 8 pure lithologies + custom Lith Mix entries."""

    def __init__(
        self,
        custom_mix_map: dict[str, dict[str, float]],
        current_name: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("选择岩性 (Lithology)")
        self.resize(440, 420)
        self.selected_name: str = current_name

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)
        root.addWidget(QLabel("双击或选择岩性（来源于「岩性配比」表及 8 种标准纯岩性）："))

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet(PICKER_LIST_QSS)

        # 1. Custom mixed lithologies (from Lith Mix)
        for name, mix in custom_mix_map.items():
            if name in BASINMOD_LITHOLOGIES:
                continue
            parts = [f"{LITHOLOGY_CN_NAMES.get(k, k)}{float(v):g}%" for k, v in mix.items() if float(v) > 0]
            label = f"{name}  [{', '.join(parts[:4])}{'…' if len(parts) > 4 else ''}]"
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, name)
            self.list_widget.addItem(it)
            if name == current_name:
                self.list_widget.setCurrentItem(it)

        # 2. All 8 standard pure lithologies
        for lith in LITHOLOGY_ORDER:
            label = f"{lith}  ({LITHOLOGY_CN_NAMES[lith]} · 纯岩性 100%)"
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, lith)
            self.list_widget.addItem(it)
            if lith == current_name:
                self.list_widget.setCurrentItem(it)

        if self.list_widget.currentRow() < 0 and self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)
        root.addWidget(self.list_widget, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        ok_btn = QPushButton("确定 (OK)")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消 (Cancel)")
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

        self.list_widget.itemDoubleClicked.connect(self._on_accept)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)
        self.screen_guard = WindowBoundsGuard(self)

    def _on_accept(self, *_) -> None:
        cur = self.list_widget.currentItem()
        if cur is not None:
            self.selected_name = str(cur.data(Qt.ItemDataRole.UserRole) or "")
        self.accept()


class KerogenPickerDialog(QDialog):
    """BasinMod 1-D 'Organofacies/Kerogens' model picker dialog."""

    def __init__(
        self,
        kinetic_presets_dict: dict[str, dict[str, Any]] | None = None,
        current_name: str = "",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Organofacies/Kerogens（生烃动力学模型）")
        self.resize(440, 380)
        self._presets = build_kinetic_presets(kinetic_presets_dict)
        self.selected_name: str = current_name
        self.selected_default_hi: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        self.list_widget = QListWidget()
        self.list_widget.setStyleSheet(PICKER_LIST_QSS)

        none_item = QListWidgetItem("(无 / 非烃源岩)")
        none_item.setData(Qt.ItemDataRole.UserRole, "")
        self.list_widget.addItem(none_item)
        if not current_name:
            self.list_widget.setCurrentItem(none_item)

        for name in self._presets:
            it = QListWidgetItem(name)
            it.setData(Qt.ItemDataRole.UserRole, name)
            self.list_widget.addItem(it)
            if name == current_name:
                self.list_widget.setCurrentItem(it)

        if self.list_widget.currentRow() < 0 and self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)
        root.addWidget(self.list_widget, 1)

        self.info_label = QLabel("")
        self.info_label.setObjectName("statusMessage")
        self.info_label.setStyleSheet(
            "background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 3px; padding: 5px 8px; "
            "color: #334155; font-size: 11px;"
        )
        root.addWidget(self.info_label)

        footer = QHBoxLayout()
        footer.addStretch()
        ok_btn = QPushButton("确定 (OK)")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消 (Cancel)")
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

        self.list_widget.currentItemChanged.connect(self._update_info)
        self.list_widget.itemDoubleClicked.connect(self._on_accept)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)
        self._update_info()
        self.screen_guard = WindowBoundsGuard(self)

    def _update_info(self, *_) -> None:
        cur = self.list_widget.currentItem()
        key = str(cur.data(Qt.ItemDataRole.UserRole) or "") if cur is not None else ""
        if not key or key not in self._presets:
            self.info_label.setText("非烃源岩：该层不参与干酪根生排烃动力学计算。")
            return
        p = self._presets[key]
        e_min, e_max = float(np.min(p.e_kcal)), float(np.max(p.e_kcal))
        self.info_label.setText(
            f"默认 HI = {p.default_hi:g} mg/g TOC  |  产油比例 = {p.oil_fraction * 100:.0f}%  |  "
            f"活化能 E = {e_min:g}～{e_max:g} kcal/mol  |  A = {p.freq_a_sec:.2e} /s"
        )

    def _on_accept(self, *_) -> None:
        cur = self.list_widget.currentItem()
        key = str(cur.data(Qt.ItemDataRole.UserRole) or "") if cur is not None else ""
        self.selected_name = key
        self.selected_default_hi = self._presets[key].default_hi if key in self._presets else None
        self.accept()


# ---------------------------------------------------------------------------
# BasinMod 1-D Data Table Dialogs (Strat / Lith Mix / Thermal Options / Ro / BHT)
# ---------------------------------------------------------------------------

STRAT_COLUMNS = (
    "Formation /\nEvent Name",
    "Type\n(F/E)",
    "Begin Age\n(Ma)",
    "Top Depth\n(m)",
    "Present Thick\n(m)",
    "Eroded Thick\n(m)",
    "Lithology",
    "Organofacies /\nKerogen",
    "Initial TOC\n(%)",
    "Initial HI\n(mg/g TOC)",
    "Expulsion\nThreshold",
)


class StratigraphyDialog(QDialog):
    """BasinMod 1-D Stratigraphy spreadsheet dialog with Undo/Redo, Lithology & Kerogen double-click pickers."""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Stratigraphy 地层表 · {payload.get('well_name', '')}")
        self.resize(1220, 520)
        self._payload = deepcopy(payload)
        self._orig_events = deepcopy(payload.get("events", []))
        self._kinetic_presets_dict = deepcopy(payload.get("kinetic_presets") or {})
        self._orig_lith_map: dict[str, dict[str, float]] = {}
        for name, mix in (payload.get("custom_lithologies") or {}).items():
            if isinstance(mix, dict) and mix:
                self._orig_lith_map[str(name)] = deepcopy(mix)
        for e in self._orig_events:
            if str(e.get("event_type", "F")).upper() == "F":
                nm = str(e.get("lithology_name") or e.get("name") or "")
                mix = e.get("lithology_mix") or {}
                if nm and mix:
                    self._orig_lith_map[nm] = deepcopy(mix)
                fm_nm = str(e.get("name", ""))
                if fm_nm and mix:
                    self._orig_lith_map.setdefault(fm_nm, deepcopy(mix))

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        menubar = QMenuBar(self)
        menubar.setNativeMenuBar(False)
        self.table = SpreadsheetTable(0, len(STRAT_COLUMNS), highlight_cols={3, 4}, parent=self)
        self.table.setHorizontalHeaderLabels(list(STRAT_COLUMNS))

        m_file = menubar.addMenu("文件(&F)")
        m_file.addAction("导入地层表 (CSV/Excel)…", self.import_from_file)
        m_file.addAction("导出地层表 (CSV/Excel)…", self.export_to_file)
        m_file.addSeparator()
        m_file.addAction("地层柱状图预览…", self.preview_plot)

        m_edit = menubar.addMenu("编辑(&E)")
        m_edit.addAction("撤销 (Ctrl+Z)", self.table.undo)
        m_edit.addAction("重做 (Ctrl+Y)", self.table.redo)
        m_edit.addSeparator()
        m_edit.addAction("复制 (Ctrl+C)", self.table.copy_selection)
        m_edit.addAction("粘贴 (Ctrl+V)", self.table.paste_selection)
        m_edit.addAction("剪切 (Ctrl+X)", self.table.cut_selection)
        m_edit.addAction("清空选区 (Del)", self.table.clear_selection)
        m_edit.addSeparator()
        m_edit.addAction("插入新行", lambda: self.table.insert_blank_row(max(self.table.currentRow(), 0)))
        m_edit.addAction("末尾追加行", lambda: self.table.insert_blank_row(self.table.rowCount()))
        m_edit.addAction("删除选中行", self.table.delete_selected_rows)
        root.addWidget(menubar)

        body = QWidget()
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(6, 6, 6, 6)
        body_layout.setSpacing(6)

        widths = (108, 60, 88, 96, 114, 114, 105, 175, 88, 100, 88)
        for col, w in enumerate(widths):
            self.table.setColumnWidth(col, w)
        body_layout.addWidget(self.table, 1)

        footer = QHBoxLayout()
        undo_btn = QPushButton("撤销")
        redo_btn = QPushButton("重做")
        add_btn = QPushButton("+ 追加行")
        del_btn = QPushButton("删除选中行")
        imp_btn = QPushButton("导入…")
        exp_btn = QPushButton("导出…")
        plot_btn = QPushButton("地层柱预览")
        tip = QLabel("提示：Ctrl+Z/Y 撤销重做；双击 Lithology 选岩性，双击 Organofacies 选生烃模型；支持多行列复制粘贴。")
        tip.setStyleSheet("color: #475569; font-size: 11px;")
        ok_btn = QPushButton("保存并关闭")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消")

        for b in (undo_btn, redo_btn, add_btn, del_btn, imp_btn, exp_btn, plot_btn):
            footer.addWidget(b)
        footer.addWidget(tip, 1)
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        body_layout.addLayout(footer)
        root.addWidget(body, 1)

        undo_btn.clicked.connect(self.table.undo)
        redo_btn.clicked.connect(self.table.redo)
        add_btn.clicked.connect(lambda: self.table.insert_blank_row(self.table.rowCount()))
        del_btn.clicked.connect(self.table.delete_selected_rows)
        imp_btn.clicked.connect(self.import_from_file)
        exp_btn.clicked.connect(self.export_to_file)
        plot_btn.clicked.connect(self.preview_plot)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)

        self._populate(payload)
        self.table.reset_undo_history()
        self.screen_guard = WindowBoundsGuard(self)

    def _on_cell_double_clicked(self, row: int, col: int) -> None:
        type_item = self.table.item(row, 1)
        etype = (type_item.text().strip().upper() if type_item else "F") or "F"
        if etype != "F":
            return
        if col == 6:
            cur = self.table.item(row, col).text().strip() if self.table.item(row, col) else ""
            dlg = LithologyPickerDialog(self._orig_lith_map, current_name=cur, parent=self)
            try:
                if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_name:
                    self.table.push_undo_snapshot()
                    self.table.blockSignals(True)
                    self.table.setItem(row, col, self.table.make_item(dlg.selected_name, col))
                    self.table.blockSignals(False)
                    self.table.commit_snapshot()
            finally:
                cleanup_dialog(dlg)
        elif col == 7:
            cur = self.table.item(row, col).text().strip() if self.table.item(row, col) else ""
            dlg = KerogenPickerDialog(self._kinetic_presets_dict, current_name=cur, parent=self)
            try:
                if dlg.exec() == QDialog.DialogCode.Accepted:
                    self.table.push_undo_snapshot()
                    self.table.blockSignals(True)
                    self.table.setItem(row, col, self.table.make_item(dlg.selected_name, col))
                    # Auto-fill default HI if HI cell is blank and a kerogen model was selected
                    hi_it = self.table.item(row, 9)
                    hi_txt = hi_it.text().strip() if hi_it else ""
                    if dlg.selected_name and dlg.selected_default_hi is not None and not hi_txt:
                        self.table.setItem(row, 9, self.table.make_item(f"{dlg.selected_default_hi:g}", 9, align_right=True))
                    self.table.blockSignals(False)
                    self.table.commit_snapshot()
            finally:
                cleanup_dialog(dlg)

    def _populate(self, payload: dict[str, Any]) -> None:
        src_map = {str(s.get("formation", "")): s for s in payload.get("source_rocks", [])}
        events = payload.get("events", [])
        self.table.blockSignals(True)
        self.table.setRowCount(len(events))
        for r, ev in enumerate(events):
            name = str(ev.get("name", ""))
            etype = str(ev.get("event_type", "F")).upper()
            src = src_map.get(name) if etype == "F" else None
            lith_name = str(ev.get("lithology_name") or (name if etype == "F" else ""))
            if etype == "F" and not ev.get("lithology_name"):
                mix = ev.get("lithology_mix") or {}
                pos = [k for k, v in mix.items() if float(v) > 0]
                if len(pos) == 1 and name not in BASINMOD_LITHOLOGIES:
                    lith_name = pos[0]
            vals = (
                name,
                etype,
                "" if ev.get("begin_age_ma") is None else f"{float(ev['begin_age_ma']):g}",
                "" if ev.get("top_depth_m") is None else f"{float(ev['top_depth_m']):g}",
                "" if ev.get("present_thick_m") is None else f"{float(ev['present_thick_m']):g}",
                "" if ev.get("eroded_thick_m") is None else f"{float(ev['eroded_thick_m']):g}",
                lith_name,
                str(src.get("kinetic_name", "")) if src else "",
                f"{float(src['toc_wt_pct']):g}" if src and src.get("toc_wt_pct") is not None else "",
                f"{float(src['hi_mg_g']):g}" if src and src.get("hi_mg_g") is not None else "",
                f"{float(src.get('expulsion_sat_threshold', 0.10)):g}" if src else "",
            )
            for c, txt in enumerate(vals):
                item = self.table.make_item(txt, c, align_right=(c in (2, 3, 4, 5, 8, 9, 10)))
                self.table.setItem(r, c, item)
        self.table.blockSignals(False)

    def import_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入地层表", "", "数据表 (*.xlsx *.xlsm *.csv *.txt)")
        if not path:
            return
        try:
            rows = import_table_rows_from_file(path)
            if not rows:
                raise ValueError("文件为空。")
            # Skip header row if column 2 (Begin Age) is non-numeric
            start_idx = 0
            if len(rows[0]) >= 3:
                try:
                    float(rows[0][2])
                except ValueError:
                    start_idx = 1
            data_rows = rows[start_idx:]
            if not data_rows:
                raise ValueError("未解析到有效数据行。")
            self.table.push_undo_snapshot()
            self.table.blockSignals(True)
            self.table.setRowCount(len(data_rows))
            for r, vals in enumerate(data_rows):
                for c in range(self.table.columnCount()):
                    txt = vals[c] if c < len(vals) else ""
                    self.table.setItem(r, c, self.table.make_item(txt, c, align_right=(c in (2, 3, 4, 5, 8, 9, 10))))
            self.table.blockSignals(False)
            self.table.commit_snapshot()
        except Exception as exc:
            QMessageBox.warning(self, "导入地层表失败", str(exc))

    def export_to_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出地层表", "stratigraphy.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            headers = [h.replace("\n", " ") for h in STRAT_COLUMNS]
            export_table_rows_to_file(path, headers, self.table.snapshot())
        except Exception as exc:
            QMessageBox.warning(self, "导出地层表失败", str(exc))

    def preview_plot(self) -> None:
        try:
            events, _ = self.collect()
            fig = build_strat_column_figure(events, dpi=110)
            dlg = QuickPlotDialog("地层柱状图预览 (Stratigraphy)", fig, "stratigraphy_column.png", parent=self)
            try:
                dlg.exec()
            finally:
                cleanup_dialog(dlg)
        except Exception as exc:
            QMessageBox.warning(self, "无法预览地层柱状图", str(exc))

    def collect(self, lith_mix_catalog: dict[str, dict[str, float]] | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        catalog = dict(self._orig_lith_map)
        if lith_mix_catalog:
            catalog.update(lith_mix_catalog)

        def cell(r: int, c: int) -> str:
            it = self.table.item(r, c)
            return it.text().strip() if it is not None else ""

        def to_opt_float(txt: str, label: str) -> float | None:
            if not txt:
                return None
            clean = txt.rstrip("%").strip()
            try:
                return float(clean)
            except ValueError as exc:
                raise ValueError(f"{label} 必须为数值，当前为 '{txt}'。") from exc

        events: list[dict[str, Any]] = []
        source_rocks: list[dict[str, Any]] = []
        for r in range(self.table.rowCount()):
            name = cell(r, 0)
            if not name:
                continue
            etype = (cell(r, 1) or "F").upper()
            if etype not in ("F", "E"):
                raise ValueError(f"第 {r + 1} 行 '{name}' 类型必须为 F 或 E。")
            age = to_opt_float(cell(r, 2), f"第 {r + 1} 行起始年龄")
            if age is None:
                raise ValueError(f"第 {r + 1} 行 '{name}' 缺少起始年龄 Begin Age。")
            top_d = to_opt_float(cell(r, 3), f"第 {r + 1} 行顶深")
            thick = to_opt_float(cell(r, 4), f"第 {r + 1} 行现今厚度")
            erod = to_opt_float(cell(r, 5), f"第 {r + 1} 行剥蚀厚度")
            lith_name = cell(r, 6) or (name if etype == "F" else "")

            mix: dict[str, float] = {}
            if etype == "F":
                if lith_name in BASINMOD_LITHOLOGIES:
                    mix = {lith_name: 100.0}
                elif lith_name in catalog and catalog[lith_name]:
                    mix = deepcopy(catalog[lith_name])
                elif name in catalog and catalog[name]:
                    mix = deepcopy(catalog[name])
                else:
                    mix = {"Shale": 100.0}

                kin = cell(r, 7)
                toc = to_opt_float(cell(r, 8), f"第 {r + 1} 行 TOC")
                hi = to_opt_float(cell(r, 9), f"第 {r + 1} 行 HI")
                exp = to_opt_float(cell(r, 10), f"第 {r + 1} 行排烃阈值")
                if toc is not None and toc > 0:
                    source_rocks.append({
                        "formation": name,
                        "kinetic_name": kin or "Type II (Burnham '89)",
                        "toc_wt_pct": toc,
                        "hi_mg_g": hi,
                        "expulsion_sat_threshold": 0.10 if exp is None else exp,
                    })

            events.append({
                "name": name,
                "event_type": etype,
                "begin_age_ma": age,
                "top_depth_m": top_d,
                "present_thick_m": thick,
                "eroded_thick_m": erod,
                "lithology_name": lith_name,
                "lithology_mix": mix,
            })
        if not events:
            raise ValueError("地层表至少需要 1 行有效事件。")
        return events, source_rocks

    def _on_accept(self) -> None:
        try:
            self.collect()
        except Exception as exc:
            QMessageBox.warning(self, "地层表校验失败", str(exc))
            return
        self.accept()


class LithologyMixDialog(QDialog):
    """BasinMod 1-D Lithology Mix spreadsheet showing custom mixes + all 8 standard pure lithologies."""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Lithology Mix 岩性配比表 · {payload.get('well_name', '')}")
        self.resize(1060, 520)
        self._formation_names: set[str] = {
            str(e.get("name", "")) for e in payload.get("events", []) if str(e.get("event_type", "F")).upper() == "F"
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        headers = ["岩性 / 层位名", *(f"{lith}\n({LITHOLOGY_CN_NAMES[lith]} %)" for lith in LITHOLOGY_ORDER), "合计 (%)"]
        self.table = SpreadsheetTable(0, len(headers), readonly_cols={len(headers) - 1}, parent=self)
        self.table.setHorizontalHeaderLabels(headers)
        self.table.setColumnWidth(0, 128)
        for c in range(1, len(headers)):
            self.table.setColumnWidth(c, 88)
        root.addWidget(self.table, 1)

        footer = QHBoxLayout()
        undo_btn = QPushButton("撤销")
        redo_btn = QPushButton("重做")
        add_btn = QPushButton("+ 新增混合岩性")
        norm_btn = QPushButton("全部归一化至 100%")
        imp_btn = QPushButton("导入…")
        exp_btn = QPushButton("导出…")
        plot_btn = QPushButton("配比图预览")
        tip = QLabel("提示：下方含 8 种标准纯岩性（只读基准）；支持 Ctrl+Z/Y 撤销与 Excel 多行列粘贴。")
        tip.setStyleSheet("color: #475569; font-size: 11px;")
        ok_btn = QPushButton("保存并关闭")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消")
        for b in (undo_btn, redo_btn, add_btn, norm_btn, imp_btn, exp_btn, plot_btn):
            footer.addWidget(b)
        footer.addWidget(tip, 1)
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

        self._populate(payload)
        self.table.reset_undo_history()
        self.table.itemChanged.connect(self._recalc_sums)
        undo_btn.clicked.connect(self.table.undo)
        redo_btn.clicked.connect(self.table.redo)
        add_btn.clicked.connect(self._add_custom_lithology)
        norm_btn.clicked.connect(self._normalize_all)
        imp_btn.clicked.connect(self.import_from_file)
        exp_btn.clicked.connect(self.export_to_file)
        plot_btn.clicked.connect(self.preview_plot)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)
        self.screen_guard = WindowBoundsGuard(self)

    def _set_row(self, r: int, name: str, mix: dict[str, float], *, is_pure: bool = False) -> None:
        name_item = self.table.make_item(name, 0)
        name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
        if is_pure:
            name_item.setBackground(QBrush(QColor("#F1F5F9")))
            name_item.setForeground(QBrush(QColor("#334155")))
            name_item.setToolTip(f"标准纯岩性：{LITHOLOGY_CN_NAMES.get(name, name)} (100%)")
        self.table.setItem(r, 0, name_item)
        total = 0.0
        for idx, lith in enumerate(LITHOLOGY_ORDER):
            val = float(mix.get(lith, 0.0))
            total += val
            txt = f"{val:g}" if val > 0 else ""
            it = self.table.make_item(txt, 1 + idx, align_right=True)
            if is_pure:
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it.setBackground(QBrush(QColor("#F1F5F9")))
                it.setForeground(QBrush(QColor("#475569")))
            self.table.setItem(r, 1 + idx, it)
        s_item = self.table.make_item(f"{total:.2f}", len(LITHOLOGY_ORDER) + 1, align_right=True)
        s_item.setForeground(QBrush(QColor("#0F766E" if abs(total - 100.0) < 0.05 else "#B45309")))
        if is_pure:
            s_item.setBackground(QBrush(QColor("#F1F5F9")))
        self.table.setItem(r, len(LITHOLOGY_ORDER) + 1, s_item)

    def _populate(self, payload: dict[str, Any]) -> None:
        entries: list[tuple[str, dict[str, float], bool]] = []
        seen: set[str] = set()

        # 1. Formation mixes
        for ev in payload.get("events", []):
            if str(ev.get("event_type", "F")).upper() != "F":
                continue
            name = str(ev.get("name", "")).strip()
            if name and name not in seen and name not in BASINMOD_LITHOLOGIES:
                entries.append((name, deepcopy(ev.get("lithology_mix") or {}), False))
                seen.add(name)

        # 2. Extra named custom mixes
        for name, mix in (payload.get("custom_lithologies") or {}).items():
            nm = str(name).strip()
            if nm and nm not in seen and nm not in BASINMOD_LITHOLOGIES and isinstance(mix, dict):
                entries.append((nm, deepcopy(mix), False))
                seen.add(nm)

        # 3. All 8 standard pure lithologies
        for lith in LITHOLOGY_ORDER:
            entries.append((lith, {lith: 100.0}, True))

        self.table.blockSignals(True)
        self.table.setRowCount(len(entries))
        for r, (name, mix, is_pure) in enumerate(entries):
            self._set_row(r, name, mix, is_pure=is_pure)
        self.table.blockSignals(False)

    def _add_custom_lithology(self) -> None:
        name, ok = QInputDialog.getText(self, "新增自定义混合岩性", "请输入岩性名称（如 ShalySand）：")
        name = name.strip()
        if not ok or not name:
            return
        existing = {self.table.item(r, 0).text().strip() for r in range(self.table.rowCount()) if self.table.item(r, 0)}
        if name in existing:
            QMessageBox.information(self, "名称已存在", f"岩性名称 '{name}' 已存在。")
            return
        # Insert right before the 8 standard pure lithologies
        insert_row = max(self.table.rowCount() - len(LITHOLOGY_ORDER), 0)
        self.table.push_undo_snapshot()
        self.table.blockSignals(True)
        self.table.insertRow(insert_row)
        self._set_row(insert_row, name, {"Sandstone": 50.0, "Shale": 50.0}, is_pure=False)
        self.table.blockSignals(False)
        self.table.commit_snapshot()
        self.table.selectRow(insert_row)

    def _recalc_sums(self, *_) -> None:
        self.table.blockSignals(True)
        sum_col = len(LITHOLOGY_ORDER) + 1
        for r in range(self.table.rowCount()):
            name_it = self.table.item(r, 0)
            is_pure = bool(name_it and name_it.text().strip() in BASINMOD_LITHOLOGIES)
            total = 0.0
            for c in range(1, sum_col):
                it = self.table.item(r, c)
                if it is not None and it.text().strip():
                    try:
                        total += max(float(it.text().strip()), 0.0)
                    except ValueError:
                        pass
            s_item = self.table.make_item(f"{total:.2f}", sum_col, align_right=True)
            s_item.setForeground(QBrush(QColor("#0F766E" if abs(total - 100.0) < 0.05 else "#B45309")))
            if is_pure:
                s_item.setBackground(QBrush(QColor("#F1F5F9")))
            self.table.setItem(r, sum_col, s_item)
        self.table.blockSignals(False)

    def _normalize_all(self) -> None:
        self.table.push_undo_snapshot()
        self.table.blockSignals(True)
        sum_col = len(LITHOLOGY_ORDER) + 1
        for r in range(self.table.rowCount()):
            name_it = self.table.item(r, 0)
            if name_it and name_it.text().strip() in BASINMOD_LITHOLOGIES:
                continue
            vals = []
            for c in range(1, sum_col):
                it = self.table.item(r, c)
                try:
                    vals.append(max(float(it.text().strip()), 0.0) if (it and it.text().strip()) else 0.0)
                except ValueError:
                    vals.append(0.0)
            total = sum(vals)
            if total > 0:
                for idx, v in enumerate(vals):
                    txt = f"{v * 100.0 / total:.2f}" if v > 0 else ""
                    self.table.setItem(r, 1 + idx, self.table.make_item(txt, 1 + idx, align_right=True))
        self.table.blockSignals(False)
        self._recalc_sums()
        self.table.commit_snapshot()

    def import_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入岩性配比表", "", "数据表 (*.xlsx *.xlsm *.csv *.txt)")
        if not path:
            return
        try:
            rows = import_table_rows_from_file(path)
            if not rows:
                raise ValueError("文件为空。")
            start_idx = 1 if len(rows[0]) >= 2 and not rows[0][1].replace(".", "", 1).isdigit() else 0
            row_map: dict[str, dict[str, float]] = {}
            for vals in rows[start_idx:]:
                if not vals or not vals[0].strip():
                    continue
                nm = vals[0].strip()
                if nm in BASINMOD_LITHOLOGIES:
                    continue
                mix = {}
                for idx, lith in enumerate(LITHOLOGY_ORDER):
                    col_i = 1 + idx
                    if col_i < len(vals) and vals[col_i].strip():
                        v = float(vals[col_i].strip())
                        if v > 0:
                            mix[lith] = v
                if mix:
                    row_map[nm] = mix
            if not row_map:
                raise ValueError("未解析到有效岩性配比行。")
            self.table.push_undo_snapshot()
            self.table.blockSignals(True)
            for r in range(self.table.rowCount()):
                nm = self.table.item(r, 0).text().strip() if self.table.item(r, 0) else ""
                if nm in row_map:
                    self._set_row(r, nm, row_map.pop(nm), is_pure=False)
            insert_row = max(self.table.rowCount() - len(LITHOLOGY_ORDER), 0)
            for nm, mix in row_map.items():
                self.table.insertRow(insert_row)
                self._set_row(insert_row, nm, mix, is_pure=False)
                insert_row += 1
            self.table.blockSignals(False)
            self._recalc_sums()
            self.table.commit_snapshot()
        except Exception as exc:
            QMessageBox.warning(self, "导入岩性配比失败", str(exc))

    def export_to_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出岩性配比表", "lithology_mix.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            headers = ["Name", *LITHOLOGY_ORDER, "Sum (%)"]
            export_table_rows_to_file(path, headers, self.table.snapshot())
        except Exception as exc:
            QMessageBox.warning(self, "导出岩性配比失败", str(exc))

    def preview_plot(self) -> None:
        _configure_fonts()
        try:
            mix_map = self.collect_mix_map()
            custom_items = [(k, v) for k, v in mix_map.items() if k not in BASINMOD_LITHOLOGIES]
            if not custom_items:
                custom_items = list(mix_map.items())
            fig = Figure(figsize=(8.0, max(4.2, 0.42 * len(custom_items) + 1.5)), dpi=110, layout="constrained", facecolor="#FFFFFF")
            ax = fig.add_subplot(111)
            y = np.arange(len(custom_items))
            left = np.zeros(len(custom_items), dtype=float)
            for lith in LITHOLOGY_ORDER:
                vals = np.array([
                    100.0 * float(m.get(lith, 0.0)) / max(sum(m.values()), 1e-9)
                    for _, m in custom_items
                ])
                if np.any(vals > 0):
                    ax.barh(y, vals, left=left, height=0.68, color=LITHOLOGY_COLORS[lith], edgecolor="#334155", linewidth=0.5, label=f"{LITHOLOGY_CN_NAMES[lith]} ({lith})")
                    left += vals
            ax.set_yticks(y)
            ax.set_yticklabels([k for k, _ in custom_items], fontsize=9)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.set_xlabel("岩性体积比例 (%)", fontsize=10)
            ax.set_title("各层位 / 自定义混合岩性配比组成", fontsize=11.5, fontweight="bold", color="#1E3A5F")
            ax.legend(fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4)
            ax.grid(True, axis="x", linestyle=":", alpha=0.5)
            dlg = QuickPlotDialog("岩性配比柱状预览 (Lithology Mix)", fig, "lithology_mix.png", parent=self)
            try:
                dlg.exec()
            finally:
                cleanup_dialog(dlg)
        except Exception as exc:
            QMessageBox.warning(self, "无法预览岩性配比图", str(exc))

    def collect_mix_map(self) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        for r in range(self.table.rowCount()):
            name_it = self.table.item(r, 0)
            name = name_it.text().strip() if name_it else ""
            if not name:
                continue
            if name in BASINMOD_LITHOLOGIES:
                out[name] = {name: 100.0}
                continue
            mix: dict[str, float] = {}
            for idx, lith in enumerate(LITHOLOGY_ORDER):
                it = self.table.item(r, 1 + idx)
                txt = it.text().strip() if it else ""
                if not txt:
                    continue
                try:
                    val = float(txt)
                except ValueError as exc:
                    raise ValueError(f"岩性 '{name}' 的 {lith} 含量必须为数值。") from exc
                if val > 0:
                    mix[lith] = val
            if not mix:
                raise ValueError(f"岩性 '{name}' 至少需要一种含量大于 0 的组分。")
            out[name] = mix
        return out

    def collect_custom_lithologies(self) -> dict[str, dict[str, float]]:
        all_mix = self.collect_mix_map()
        return {k: v for k, v in all_mix.items() if k not in BASINMOD_LITHOLOGIES}

    def _on_accept(self) -> None:
        try:
            self.collect_mix_map()
        except Exception as exc:
            QMessageBox.warning(self, "岩性配比校验失败", str(exc))
            return
        self.accept()


# ---------------------------------------------------------------------------
# Generic 2-Column Calibration / History Dialog (Ro / BHT / HF / SWIT / Gradient)
# ---------------------------------------------------------------------------

class TwoColumnCalibrationDialog(QDialog):
    """Spreadsheet dialog with Undo/Redo, CSV/Excel Import & Export, and Matplotlib Plot Preview."""

    def __init__(
        self,
        title: str,
        headers: tuple[str, str],
        rows: list[tuple[float, float]],
        *,
        positive_second: bool = False,
        plot_kind: str = "generic",
        enable_inversion_jump: bool = False,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(620 if enable_inversion_jump else 580, 450)
        self.open_inversion_requested: bool = False
        self._headers = headers
        self._positive_second = positive_second
        self._plot_kind = plot_kind

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        tip = QLabel("提示：支持 Ctrl+Z/Y 撤销重做、鼠标框选多行多列复制粘贴，以及 CSV/Excel 导入导出与绘图预览。")
        tip.setStyleSheet("color: #475569; font-size: 11px;")
        root.addWidget(tip)

        self.table = SpreadsheetTable(len(rows), 2, highlight_cols={0, 1}, parent=self)
        self.table.setHorizontalHeaderLabels(list(headers))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.blockSignals(True)
        for r, (x0, x1) in enumerate(rows):
            self.table.setItem(r, 0, self.table.make_item(f"{float(x0):g}", 0, align_right=True))
            self.table.setItem(r, 1, self.table.make_item(f"{float(x1):g}", 1, align_right=True))
        self.table.blockSignals(False)
        self.table.reset_undo_history()
        root.addWidget(self.table, 1)

        tools = QHBoxLayout()
        undo_btn = QPushButton("撤销")
        redo_btn = QPushButton("重做")
        add_btn = QPushButton("+ 追加行")
        del_btn = QPushButton("删除选中行")
        clear_btn = QPushButton("清空")
        imp_btn = QPushButton("导入…")
        exp_btn = QPushButton("导出…")
        plot_btn = QPushButton("绘图预览")
        for b in (undo_btn, redo_btn, add_btn, del_btn, clear_btn, imp_btn, exp_btn, plot_btn):
            tools.addWidget(b)
        tools.addStretch()
        root.addLayout(tools)

        footer = QHBoxLayout()
        footer.addStretch()
        if enable_inversion_jump:
            inv_btn = QPushButton("Ro/BHT 综合反演…")
            inv_btn.clicked.connect(self._on_jump_inversion)
            footer.addWidget(inv_btn)
        ok_btn = QPushButton("保存并关闭")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消")
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

        undo_btn.clicked.connect(self.table.undo)
        redo_btn.clicked.connect(self.table.redo)
        add_btn.clicked.connect(lambda: self.table.insert_blank_row(self.table.rowCount()))
        del_btn.clicked.connect(self.table.delete_selected_rows)
        clear_btn.clicked.connect(self.table.clear_all_rows)
        imp_btn.clicked.connect(self.import_from_file)
        exp_btn.clicked.connect(self.export_to_file)
        plot_btn.clicked.connect(self.preview_plot)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)
        self.screen_guard = WindowBoundsGuard(self)

    def _on_jump_inversion(self) -> None:
        try:
            self.collect_pairs()
        except Exception as exc:
            QMessageBox.warning(self, "数据校验失败", str(exc))
            return
        self.open_inversion_requested = True
        self.accept()

    def import_from_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入数据表", "", "数据表 (*.xlsx *.xlsm *.csv *.txt)")
        if not path:
            return
        try:
            rows = import_table_rows_from_file(path)
            pairs: list[tuple[float, float]] = []
            for vals in rows:
                if len(vals) < 2:
                    continue
                try:
                    v0, v1 = float(vals[0]), float(vals[1])
                except ValueError:
                    continue
                pairs.append((v0, v1))
            if not pairs:
                raise ValueError("未解析到有效的两列数值数据。")
            self.table.push_undo_snapshot()
            self.table.blockSignals(True)
            self.table.setRowCount(len(pairs))
            for r, (v0, v1) in enumerate(pairs):
                self.table.setItem(r, 0, self.table.make_item(f"{v0:g}", 0, align_right=True))
                self.table.setItem(r, 1, self.table.make_item(f"{v1:g}", 1, align_right=True))
            self.table.blockSignals(False)
            self.table.commit_snapshot()
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))

    def export_to_file(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出数据表", f"{self._plot_kind}_data.xlsx", "Excel (*.xlsx);;CSV (*.csv)")
        if not path:
            return
        try:
            export_table_rows_to_file(path, list(self._headers), self.table.snapshot())
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def preview_plot(self) -> None:
        _configure_fonts()
        try:
            pairs = self.collect_pairs()
        except Exception as exc:
            QMessageBox.warning(self, "无法绘图", str(exc))
            return
        if not pairs:
            QMessageBox.information(self, "暂无数据", "请先输入或导入至少 1 行数据后再绘图。")
            return

        xs = np.array([p[0] for p in pairs], dtype=float)
        ys = np.array([p[1] for p in pairs], dtype=float)

        if self._plot_kind == "ro":
            fig = build_ro_preview_figure([{"tvd_m": z, "ro": r} for z, r in pairs], dpi=110)
        elif self._plot_kind == "bht":
            fig = Figure(figsize=(6.2, 5.4), dpi=110, layout="constrained", facecolor="#FFFFFF")
            ax = fig.add_subplot(111)
            ax.scatter(ys, xs, color="#DC2626", edgecolor="#0F172A", marker="D", s=48, zorder=4, label=f"实测 BHT ({len(pairs)}点)")
            order = np.argsort(xs)
            ax.plot(ys[order], xs[order], color="#EA580C", lw=1.2, ls="--", alpha=0.7)
            ax.invert_yaxis()
            ax.set_xlabel("实测地温 BHT (°C)", fontsize=10)
            ax.set_ylabel("垂深 TVD (m)", fontsize=10)
            ax.set_title("实测地温 BHT 随深度分布", fontsize=11.5, fontweight="bold", color="#1E3A5F")
            ax.grid(True, ls=":", alpha=0.5)
            ax.legend(fontsize=8.5, loc="upper right")
        elif self._plot_kind == "heat_flow":
            fig = build_heat_flow_preview_figure([{"age_ma": a, "heat_flow_mw_m2": q} for a, q in pairs], dpi=110)
        elif self._plot_kind in ("swit", "gradient"):
            fig = Figure(figsize=(7.2, 4.6), dpi=110, layout="constrained", facecolor="#FFFFFF")
            ax = fig.add_subplot(111)
            order = np.argsort(xs)
            color = "#0284C7" if self._plot_kind == "swit" else "#D97706"
            ax.plot(xs[order], ys[order], "-o", color=color, lw=2.0, markersize=5)
            ax.invert_xaxis()
            ax.set_xlabel("地质年代 Age (Ma)", fontsize=10)
            ax.set_ylabel(self._headers[1], fontsize=10)
            ax.set_title(f"{self._headers[1]} 演化曲线", fontsize=11.5, fontweight="bold", color="#1E3A5F")
            ax.grid(True, ls=":", alpha=0.5)
        else:
            fig = Figure(figsize=(6.8, 4.8), dpi=110, layout="constrained", facecolor="#FFFFFF")
            ax = fig.add_subplot(111)
            ax.plot(xs, ys, "-o", color="#2563EB", lw=1.8)
            ax.set_xlabel(self._headers[0], fontsize=10)
            ax.set_ylabel(self._headers[1], fontsize=10)
            ax.set_title(self.windowTitle(), fontsize=11.5, fontweight="bold", color="#1E3A5F")
            ax.grid(True, ls=":", alpha=0.5)

        dlg = QuickPlotDialog(f"数据预览 · {self.windowTitle()}", fig, f"{self._plot_kind}_preview.png", parent=self)
        try:
            dlg.exec()
        finally:
            cleanup_dialog(dlg)

    def collect_pairs(self) -> list[tuple[float, float]]:
        out: list[tuple[float, float]] = []
        for r in range(self.table.rowCount()):
            t0 = self.table.item(r, 0).text().strip() if self.table.item(r, 0) else ""
            t1 = self.table.item(r, 1).text().strip() if self.table.item(r, 1) else ""
            if not t0 and not t1:
                continue
            try:
                v0 = float(t0)
                v1 = float(t1)
            except ValueError as exc:
                raise ValueError(f"第 {r + 1} 行必须为有效数值。") from exc
            if self._positive_second and v1 <= 0:
                raise ValueError(f"第 {r + 1} 行数值必须大于 0。")
            out.append((v0, v1))
        return out

    def _on_accept(self) -> None:
        try:
            self.collect_pairs()
        except Exception as exc:
            QMessageBox.warning(self, "数据校验失败", str(exc))
            return
        self.accept()


# ---------------------------------------------------------------------------
# BasinMod 1-D Rifting Heat Flow & Thermal Options Dialogs (Image 1 Style)
# ---------------------------------------------------------------------------

class RiftingHeatFlowDialog(QDialog):
    """BasinMod 1-D aligned McKenzie multi-episode rifting heat flow dialog anchored to present-day 0 Ma heat flow."""

    COLS = ("裂陷开始\nAge Start (Ma)", "裂陷结束\nAge End (Ma)", "拉伸因子\nBeta (β)", "岩石圈厚度\n(km)")

    def __init__(
        self,
        episodes: list[dict[str, float]],
        max_age_ma: float = 65.0,
        parent: QWidget | None = None,
        *,
        present_hf_mw_m2: float | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("Rifting Heat Flow 裂谷拉张热流模型 (BasinMod / McKenzie)")
        self.resize(740, 560)
        self._max_age = max(float(max_age_ma), 10.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        note = QLabel(
            "与 BasinMod 1-D 一致：设定「现今基底热流 (0 Ma)」与各期裂陷起止年龄和拉伸因子 β，软件按 McKenzie 热衰减模型自动反算裂陷前平衡背景热流 q₀ = q(0)/F(0)，保证 0 Ma 严格等于现今热流。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #334155; font-size: 11px;")
        root.addWidget(note)

        eps = episodes if episodes else default_rifting_episodes()
        init_present = present_hf_mw_m2
        if init_present is None and eps:
            init_present = eps[0].get("present_hf_mw_m2", eps[0].get("base_hf_mw_m2", 42.15))
        init_present = float(init_present if init_present is not None else 42.15)

        anchor_row = QHBoxLayout()
        anchor_row.setSpacing(10)
        anchor_row.addWidget(QLabel("现今基底热流 (Present day heat flow, 0 Ma)："))
        self.present_hf_spin = QDoubleSpinBox()
        self.present_hf_spin.setRange(5.0, 250.0)
        self.present_hf_spin.setDecimals(2)
        self.present_hf_spin.setSuffix(" mW/m²")
        self.present_hf_spin.setMinimumWidth(130)
        self.present_hf_spin.setValue(init_present)
        anchor_row.addWidget(self.present_hf_spin)
        self.summary_badge = QLabel("")
        self.summary_badge.setObjectName("statusMessage")
        self.summary_badge.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 3px; "
            "padding: 4px 8px; color: #1E3A8A; font-size: 11px; font-weight: 600;"
        )
        anchor_row.addWidget(self.summary_badge, 1)
        root.addLayout(anchor_row)

        self.table = SpreadsheetTable(0, len(self.COLS), highlight_cols={0, 1, 2}, parent=self)
        self.table.setHorizontalHeaderLabels(list(self.COLS))
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.blockSignals(True)
        self.table.setRowCount(len(eps))
        for r, ep in enumerate(eps):
            vals = (
                f"{float(ep.get('rift_start_ma', 50.0)):g}",
                f"{float(ep.get('rift_end_ma', 32.0)):g}",
                f"{float(ep.get('beta', 1.35)):g}",
                f"{float(ep.get('litho_thickness_km', 125.0)):g}",
            )
            for c, txt in enumerate(vals):
                self.table.setItem(r, c, self.table.make_item(txt, c, align_right=True))
        self.table.blockSignals(False)
        self.table.reset_undo_history()
        self.table.setMaximumHeight(165)
        root.addWidget(self.table)

        row_btns = QHBoxLayout()
        undo_btn = QPushButton("撤销")
        redo_btn = QPushButton("重做")
        add_btn = QPushButton("+ 添加裂陷期")
        del_btn = QPushButton("删除选中期")
        refresh_btn = QPushButton("刷新热流曲线")
        for b in (undo_btn, redo_btn, add_btn, del_btn, refresh_btn):
            row_btns.addWidget(b)
        row_btns.addStretch()
        root.addLayout(row_btns)

        self.canvas = FigureCanvasQTAgg(Figure(figsize=(6.8, 2.8), dpi=100, layout="constrained", facecolor="#FFFFFF"))
        self.canvas.setMinimumHeight(210)
        root.addWidget(self.canvas, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        ok_btn = QPushButton("确定 (OK)")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消 (Cancel)")
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

        undo_btn.clicked.connect(self.table.undo)
        redo_btn.clicked.connect(self.table.redo)
        add_btn.clicked.connect(self._add_episode)
        del_btn.clicked.connect(self.table.delete_selected_rows)
        refresh_btn.clicked.connect(self._redraw_curve)
        self.present_hf_spin.valueChanged.connect(self._redraw_curve)
        self.table.itemChanged.connect(self._redraw_curve)
        ok_btn.clicked.connect(self._on_accept)
        cancel_btn.clicked.connect(self.reject)

        self._redraw_curve()
        self.screen_guard = WindowBoundsGuard(self)

    def present_hf_value(self) -> float:
        return float(self.present_hf_spin.value())

    def _add_episode(self) -> None:
        r = self.table.insert_blank_row(self.table.rowCount())
        self.table.blockSignals(True)
        for c, txt in enumerate(("30", "20", "1.2", "125")):
            self.table.setItem(r, c, self.table.make_item(txt, c, align_right=True))
        self.table.blockSignals(False)
        self.table.commit_snapshot()
        self._redraw_curve()

    def collect_episodes(self) -> list[dict[str, float]]:
        q_present = float(self.present_hf_spin.value())
        out: list[dict[str, float]] = []
        for r in range(self.table.rowCount()):
            vals = [self.table.item(r, c).text().strip() if self.table.item(r, c) else "" for c in range(4)]
            if not any(vals):
                continue
            try:
                t_start = float(vals[0])
                t_end = float(vals[1])
                beta = float(vals[2])
                litho_km = float(vals[3] or "125")
            except ValueError as exc:
                raise ValueError(f"第 {r + 1} 行裂谷参数必须为数值。") from exc
            if beta < 1.0:
                raise ValueError(f"第 {r + 1} 行拉伸因子 β 必须 ≥ 1.0。")
            out.append({
                "rift_start_ma": max(t_start, t_end),
                "rift_end_ma": min(t_start, t_end),
                "beta": beta,
                "present_hf_mw_m2": q_present,
                "base_hf_mw_m2": q_present,
                "litho_thickness_km": max(litho_km, 30.0),
            })
        if not out:
            raise ValueError("裂谷热流模型至少需要 1 期裂陷参数。")
        return out

    def _redraw_curve(self, *_) -> None:
        _configure_fonts()
        fig = self.canvas.figure
        fig.clear()
        ax = fig.add_subplot(111)
        try:
            eps = self.collect_episodes()
            max_a = max([self._max_age, *(e["rift_start_ma"] + 5.0 for e in eps)])
            ages = np.linspace(max_a, 0.0, 200)
            q_vals, q0_val, q_now, q_peak = compute_rifting_heat_flow_details(
                ages,
                eps,
                present_hf_mw_m2=self.present_hf_value(),
            )
            self.summary_badge.setText(
                f"反算裂前 q₀ = {q0_val:.2f}  |  峰值 = {q_peak:.2f}  |  0 Ma = {q_now:.2f} mW/m²"
            )
            ax.plot(ages, q_vals, color="#DC2626", lw=2.0, label="McKenzie 裂谷热流 q(t)")
            ax.axhline(q0_val, color="#64748B", lw=1.0, ls="--", label=f"反算裂前 q0 = {q0_val:.2f} mW/m²")
            ax.fill_between(ages, np.min(q_vals) * 0.95, q_vals, color="#FCA5A5", alpha=0.25)
            ax.invert_xaxis()
            ax.set_xlabel("地质年代 Age (Ma)", fontsize=9.5)
            ax.set_ylabel("基底热流 (mW/m²)", fontsize=9.5)
            ax.set_title(
                f"裂谷基底热流史（现今 0 Ma 锁定 = {q_now:.2f} mW/m²，反算 q0 = {q0_val:.2f} mW/m²）",
                fontsize=10.5,
                fontweight="bold",
                color="#1E3A5F",
            )
            ax.grid(True, ls=":", alpha=0.5)
            ax.legend(fontsize=8.5, loc="upper right")
        except Exception as exc:
            self.summary_badge.setText(f"参数无效：{exc}")
            ax.text(0.5, 0.5, str(exc), ha="center", va="center", color="#B91C1C", fontsize=9)
        self.canvas.draw_idle()

    def _on_accept(self) -> None:
        try:
            self.collect_episodes()
        except Exception as exc:
            QMessageBox.warning(self, "裂谷热流校验失败", str(exc))
            return
        self.accept()


class ThermalOptionsDialog(QDialog):
    """BasinMod 1-D Thermal Options dialog supporting Gradient, Steady-State, Transient, and Rifting HF."""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(f"Thermal Options 热史与热流模型设置 · {payload.get('well_name', '')}")
        self.resize(580, 390)
        self._payload = deepcopy(payload)
        opts = self._payload.get("options", {})

        self._hf_rows: list[dict[str, float]] = deepcopy(self._payload.get("heat_flow_history") or [{"age_ma": 0.0, "heat_flow_mw_m2": 45.0}])
        self._swit_rows: list[dict[str, float]] = deepcopy(self._payload.get("surface_temp_history") or [])
        self._grad_rows: list[dict[str, float]] = deepcopy(self._payload.get("gradient_history") or [])
        self._rifting_episodes: list[dict[str, float]] = deepcopy(self._payload.get("rifting_episodes") or default_rifting_episodes())

        ages_ev = [float(e["begin_age_ma"]) for e in self._payload.get("events", []) if e.get("begin_age_ma") is not None]
        self._max_age = max(ages_ev) if ages_ev else 65.0

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # 1. Geothermal calculation selector
        top_form = QFormLayout()
        top_form.setSpacing(8)
        self.model_combo = QComboBox()
        for key, label in THERMAL_MODEL_CHOICES:
            self.model_combo.addItem(label, key)
        cur_mode = str(opts.get("thermal_model", "transient")).lower()
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(cur_mode)))
        top_form.addRow("地温计算模型 (Geothermal calculation)：", self.model_combo)
        root.addLayout(top_form)

        root.addWidget(self._hline())

        # 2. Surface temperature (SWIT)
        swit_form = QFormLayout()
        swit_form.setSpacing(8)

        swit_hist_row = QHBoxLayout()
        self.swit_mode_label = QLabel()
        self.swit_mode_label.setObjectName("statusMessage")
        self.swit_edit_btn = QPushButton("编辑古地表温度表 (Edit)…")
        swit_hist_row.addWidget(self.swit_mode_label, 1)
        swit_hist_row.addWidget(self.swit_edit_btn)
        swit_form.addRow("古地表温度史 (Surface temperature)：", swit_hist_row)

        self.swit_spin = QDoubleSpinBox()
        self.swit_spin.setRange(-10.0, 80.0)
        self.swit_spin.setDecimals(2)
        self.swit_spin.setSuffix(" °C")
        self.swit_spin.setValue(float(opts.get("surface_temp_c", 15.0)))
        swit_form.addRow("现今地表温度 (Present day SWIT)：", self.swit_spin)
        root.addLayout(swit_form)

        root.addWidget(self._hline())

        # 3. Heat Flow & Gradient section
        hf_form = QFormLayout()
        hf_form.setSpacing(8)

        hf_row = QHBoxLayout()
        self.hf_edit_btn = QPushButton("编辑热流表 (Edit)…")
        self.hf_plot_btn = QPushButton("图形预览 (Graphic)…")
        hf_row.addWidget(self.hf_edit_btn)
        hf_row.addWidget(self.hf_plot_btn)
        hf_row.addStretch()
        hf_form.addRow("基底热流史 (Heat flow)：", hf_row)

        self.present_hf_spin = QDoubleSpinBox()
        self.present_hf_spin.setRange(5.0, 250.0)
        self.present_hf_spin.setDecimals(2)
        self.present_hf_spin.setSuffix(" mW/m²")
        self.present_hf_spin.setValue(self._get_present_hf())
        hf_form.addRow("现今热流 (Present day heat flow)：", self.present_hf_spin)

        grad_row = QHBoxLayout()
        self.grad_spin = QDoubleSpinBox()
        self.grad_spin.setRange(0.5, 15.0)
        self.grad_spin.setDecimals(2)
        self.grad_spin.setSuffix(" °C/100m")
        self.grad_spin.setValue(float(opts.get("gradient_c_per_100m", 3.0)))
        self.grad_edit_btn = QPushButton("编辑梯度史 (Edit)…")
        grad_row.addWidget(self.grad_spin, 1)
        grad_row.addWidget(self.grad_edit_btn)
        hf_form.addRow("地温梯度 (Gradient)：", grad_row)
        root.addLayout(hf_form)

        # 4. BasinMod Figure 1 bottom action buttons: BHT -> HF inversion + Ro/BHT inversion + Rifting Heat Flow...
        self.open_inversion_requested: bool = False
        special_row = QHBoxLayout()
        self.calc_bht_hf_btn = QPushButton("由实测 BHT 反算现今热流")
        self.ro_bht_inv_btn = QPushButton("Ro/BHT 综合反演…")
        self.rifting_btn = QPushButton("裂谷热流设置…")
        special_row.addWidget(self.calc_bht_hf_btn)
        special_row.addWidget(self.ro_bht_inv_btn)
        special_row.addWidget(self.rifting_btn)
        root.addLayout(special_row)

        self.info_label = QLabel("")
        self.info_label.setObjectName("statusMessage")
        self.info_label.setStyleSheet("color: #334155; font-size: 11px;")
        root.addWidget(self.info_label)

        root.addWidget(self._hline())

        footer = QHBoxLayout()
        footer.addStretch()
        ok_btn = QPushButton("保存并关闭")
        ok_btn.setProperty("role", "primary")
        cancel_btn = QPushButton("取消")
        footer.addWidget(ok_btn)
        footer.addWidget(cancel_btn)
        root.addLayout(footer)

        self.model_combo.currentIndexChanged.connect(self._sync_mode_ui)
        self.swit_edit_btn.clicked.connect(self._edit_swit_table)
        self.hf_edit_btn.clicked.connect(self._edit_hf_table)
        self.hf_plot_btn.clicked.connect(self._preview_thermal_graphic)
        self.grad_edit_btn.clicked.connect(self._edit_grad_table)
        self.present_hf_spin.valueChanged.connect(self._sync_present_hf_to_rows)
        self.calc_bht_hf_btn.clicked.connect(self._calculate_hf_from_bht)
        self.ro_bht_inv_btn.clicked.connect(self._on_jump_inversion)
        self.rifting_btn.clicked.connect(self._edit_rifting)
        ok_btn.clicked.connect(self.accept)
        cancel_btn.clicked.connect(self.reject)

        self._sync_mode_ui()
        self.screen_guard = WindowBoundsGuard(self)

    def _on_jump_inversion(self) -> None:
        self.open_inversion_requested = True
        self.accept()

    @staticmethod
    def _hline() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setStyleSheet("color: #CBD5E1;")
        return line

    def _get_present_hf(self) -> float:
        mode = self.model_combo.currentData() if hasattr(self, "model_combo") else None
        if mode == "rifting" and self._rifting_episodes:
            val = self._rifting_episodes[0].get("present_hf_mw_m2", self._rifting_episodes[0].get("base_hf_mw_m2"))
            if val is not None:
                return float(val)
        if not self._hf_rows:
            return 45.0
        nearest = min(self._hf_rows, key=lambda r: abs(float(r["age_ma"])))
        return float(nearest["heat_flow_mw_m2"])

    def _sync_present_hf_to_rows(self, val: float) -> None:
        v = float(val)
        if not self._hf_rows:
            self._hf_rows = [{"age_ma": 0.0, "heat_flow_mw_m2": v}]
        else:
            nearest = min(self._hf_rows, key=lambda r: abs(float(r["age_ma"])))
            if abs(float(nearest["age_ma"])) < 1e-6:
                nearest["heat_flow_mw_m2"] = v
            else:
                self._hf_rows.insert(0, {"age_ma": 0.0, "heat_flow_mw_m2": v})
        for ep in self._rifting_episodes:
            ep["present_hf_mw_m2"] = v
            ep["base_hf_mw_m2"] = v
        if hasattr(self, "model_combo") and self.model_combo.currentData() == "rifting":
            self._sync_mode_ui()

    def _sync_mode_ui(self) -> None:
        mode = self.model_combo.currentData() or "transient"
        is_grad = mode == "gradient"
        is_rift = mode == "rifting"
        is_hf_table = mode in ("steady_state", "transient")

        self.hf_edit_btn.setEnabled(is_hf_table)
        self.present_hf_spin.setEnabled(is_hf_table or is_rift)
        self.grad_spin.setEnabled(is_grad)
        self.grad_edit_btn.setEnabled(is_grad)
        self.rifting_btn.setEnabled(is_rift)
        bht_cnt = len(self._payload.get("observed_bht") or [])
        self.calc_bht_hf_btn.setEnabled(bht_cnt > 0 and not is_grad)
        if bht_cnt == 0:
            self.calc_bht_hf_btn.setToolTip("请先在「实测地温BHT」表中录入至少 1 个 BHT 测点。")
        else:
            self.calc_bht_hf_btn.setToolTip(f"当前已录入 {bht_cnt} 个实测 BHT 点，点击反算最优现今热流。")

        self.swit_mode_label.setText(
            f"已设置 {len(self._swit_rows)} 个古地表温度点" if self._swit_rows else "恒定使用现今地表温度"
        )
        if is_grad:
            extra = f"{len(self._grad_rows)} 个梯度史点" if self._grad_rows else f"恒定 {self.grad_spin.value():.2f} °C/100m"
            self.info_label.setText(f"当前模式：地温梯度法 ({extra})。")
        elif is_rift:
            _, q0_pre, q_now, q_peak = compute_rifting_heat_flow_details(
                np.array([0.0], dtype=float),
                self._rifting_episodes,
                present_hf_mw_m2=self.present_hf_spin.value(),
            )
            self.info_label.setText(
                f"当前模式：裂谷热流模型（{len(self._rifting_episodes)} 期裂陷，现今 0 Ma = {q_now:.2f} mW/m² → 自动反算裂前 q₀ = {q0_pre:.2f}，峰值 = {q_peak:.2f} mW/m²）。"
            )
        elif mode == "steady_state":
            self.info_label.setText(f"当前模式：稳态热流法（{len(self._hf_rows)} 个热流控制点，忽略热容瞬态项）。")
        else:
            self.info_label.setText(f"当前模式：瞬态热流法（{len(self._hf_rows)} 个热流控制点，完整 1D 瞬态热传导 PDE）。")

    def _edit_swit_table(self) -> None:
        rows = [(float(r["age_ma"]), float(r["temp_c"])) for r in self._swit_rows]
        if not rows:
            rows = [(0.0, self.swit_spin.value()), (self._max_age, self.swit_spin.value())]
        dlg = TwoColumnCalibrationDialog(
            "古地表温度史 SWIT (Surface Temperature)",
            ("地质年代 Age (Ma)", "地表温度 SWIT (°C)"),
            rows,
            positive_second=False,
            plot_kind="swit",
            parent=self,
        )
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                pairs = dlg.collect_pairs()
                self._swit_rows = [{"age_ma": a, "temp_c": t} for a, t in pairs]
                if pairs:
                    nearest = min(pairs, key=lambda p: abs(p[0]))
                    self.swit_spin.setValue(nearest[1])
                self._sync_mode_ui()
        finally:
            cleanup_dialog(dlg)

    def _edit_hf_table(self) -> None:
        rows = [(float(r["age_ma"]), float(r["heat_flow_mw_m2"])) for r in self._hf_rows]
        dlg = TwoColumnCalibrationDialog(
            "基底热流史 (Heat Flow History)",
            ("地质年代 Age (Ma)", "基底热流 (mW/m²)"),
            rows,
            positive_second=True,
            plot_kind="heat_flow",
            parent=self,
        )
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                pairs = dlg.collect_pairs()
                if pairs:
                    self._hf_rows = [{"age_ma": a, "heat_flow_mw_m2": q} for a, q in pairs]
                    self.present_hf_spin.blockSignals(True)
                    self.present_hf_spin.setValue(self._get_present_hf())
                    self.present_hf_spin.blockSignals(False)
                    self._sync_mode_ui()
        finally:
            cleanup_dialog(dlg)

    def _edit_grad_table(self) -> None:
        rows = [(float(r["age_ma"]), float(r["gradient_c_per_100m"])) for r in self._grad_rows]
        if not rows:
            rows = [(0.0, self.grad_spin.value()), (self._max_age, self.grad_spin.value())]
        dlg = TwoColumnCalibrationDialog(
            "地温梯度演化史 (Geothermal Gradient History)",
            ("地质年代 Age (Ma)", "地温梯度 (°C/100m)"),
            rows,
            positive_second=True,
            plot_kind="gradient",
            parent=self,
        )
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                pairs = dlg.collect_pairs()
                self._grad_rows = [{"age_ma": a, "gradient_c_per_100m": g} for a, g in pairs]
                if pairs:
                    nearest = min(pairs, key=lambda p: abs(p[0]))
                    self.grad_spin.setValue(nearest[1])
                self._sync_mode_ui()
        finally:
            cleanup_dialog(dlg)

    def _edit_rifting(self) -> None:
        dlg = RiftingHeatFlowDialog(
            self._rifting_episodes,
            max_age_ma=self._max_age,
            parent=self,
            present_hf_mw_m2=self.present_hf_spin.value(),
        )
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self._rifting_episodes = dlg.collect_episodes()
                q_now = dlg.present_hf_value()
                self.present_hf_spin.blockSignals(True)
                self.present_hf_spin.setValue(q_now)
                self.present_hf_spin.blockSignals(False)
                self._sync_present_hf_to_rows(q_now)
                self._sync_mode_ui()
        finally:
            cleanup_dialog(dlg)

    def _calculate_hf_from_bht(self) -> None:
        try:
            test_payload = deepcopy(self._payload)
            test_payload.setdefault("options", {})["surface_temp_c"] = self.swit_spin.value()
            res = estimate_present_hf_from_bht(test_payload)
            q_best = res["present_heat_flow_mw_m2"]
            rmse = res["bht_rmse_c"]
            old_q = self._get_present_hf()
            self.present_hf_spin.setValue(q_best)
            for ep in self._rifting_episodes:
                ep["present_hf_mw_m2"] = q_best
                ep["base_hf_mw_m2"] = q_best
            self._sync_mode_ui()
            self.info_label.setText(
                f"已根据 {res['bht_count']} 个实测 BHT 反算现今热流：{q_best:.2f} mW/m²（原 {old_q:.2f}，拟合 RMSE = {rmse:.2f} °C）。"
            )
        except Exception as exc:
            QMessageBox.warning(self, "BHT 反算热流失败", str(exc))

    def _preview_thermal_graphic(self) -> None:
        _configure_fonts()
        mode = self.model_combo.currentData() or "transient"
        if mode == "gradient":
            rows = self._grad_rows or [{"age_ma": 0.0, "gradient_c_per_100m": self.grad_spin.value()}, {"age_ma": self._max_age, "gradient_c_per_100m": self.grad_spin.value()}]
            ages = np.array([float(r["age_ma"]) for r in rows])
            vals = np.array([float(r["gradient_c_per_100m"]) for r in rows])
            order = np.argsort(ages)
            fig = Figure(figsize=(7.2, 4.5), dpi=110, layout="constrained", facecolor="#FFFFFF")
            ax = fig.add_subplot(111)
            ax.plot(ages[order], vals[order], "-o", color="#D97706", lw=2.0)
            ax.invert_xaxis()
            ax.set_xlabel("地质年代 Age (Ma)")
            ax.set_ylabel("地温梯度 (°C/100m)")
            ax.set_title("地温梯度演化曲线 (Gradient)", fontsize=11.5, fontweight="bold", color="#1E3A5F")
            ax.grid(True, ls=":", alpha=0.5)
        elif mode == "rifting":
            ages = np.linspace(max(self._max_age, 60.0), 0.0, 200)
            q_vals, q0_pre, q_now, q_peak = compute_rifting_heat_flow_details(
                ages,
                self._rifting_episodes,
                present_hf_mw_m2=self.present_hf_spin.value(),
            )
            fig = Figure(figsize=(7.2, 4.5), dpi=110, layout="constrained", facecolor="#FFFFFF")
            ax = fig.add_subplot(111)
            ax.plot(ages, q_vals, color="#DC2626", lw=2.2, label="Rifting Heat Flow (McKenzie)")
            ax.axhline(q0_pre, color="#64748B", lw=1.0, ls="--", label=f"反算裂前 q0 = {q0_pre:.2f} mW/m²")
            ax.fill_between(ages, np.min(q_vals) * 0.95, q_vals, color="#FCA5A5", alpha=0.25)
            ax.invert_xaxis()
            ax.set_xlabel("地质年代 Age (Ma)")
            ax.set_ylabel("基底热流 (mW/m²)")
            ax.set_title(
                f"裂谷拉伸热流演化曲线（现今 0 Ma = {q_now:.2f}，峰值 = {q_peak:.2f} mW/m²）",
                fontsize=11.5,
                fontweight="bold",
                color="#1E3A5F",
            )
            ax.grid(True, ls=":", alpha=0.5)
            ax.legend(fontsize=8.5)
        else:
            fig = build_heat_flow_preview_figure(self._hf_rows, dpi=110)

        dlg = QuickPlotDialog("热史曲线预览 (Thermal Graphic)", fig, "thermal_history.png", parent=self)
        try:
            dlg.exec()
        finally:
            cleanup_dialog(dlg)

    def collect_thermal_settings(self) -> dict[str, Any]:
        return {
            "thermal_model": str(self.model_combo.currentData() or "transient"),
            "surface_temp_c": self.swit_spin.value(),
            "surface_temp_history": deepcopy(self._swit_rows),
            "heat_flow_history": deepcopy(self._hf_rows),
            "gradient_c_per_100m": self.grad_spin.value(),
            "gradient_history": deepcopy(self._grad_rows),
            "rifting_episodes": deepcopy(self._rifting_episodes),
        }

    def collect(self) -> tuple[list[dict[str, float]], float]:
        """Backward-compatible helper returning (heat_flow_history, surface_temp_c)."""
        return deepcopy(self._hf_rows), self.swit_spin.value()


# Backward-compatible alias
HeatFlowSwitDialog = ThermalOptionsDialog


class PaleoPressureDialog(QDialog):
    """Streamlined table editor for fluid-inclusion paleo-pressure & tectonic expulsion constraints.

    Shows 5 intuitive core columns by default (Formation, Age, Paleo-Pressure, Role, Note) and
    keeps 4 advanced columns (Pressure Kind, End Age Window, Phase Strategy, Porosity Mode)
    behind an optional toggle so users are never overwhelmed or greeted by clipped headers.
    """

    _CORE_HEADERS = (
        "目标层位",
        "现今深度 (m)",
        "年龄 (Ma)",
        "古压力 (MPa)",
        "用途",
        "压力类型",
        "结束年龄 (Ma)",
        "排出策略",
        "孔隙假设",
        "备注",
    )
    _COL_WIDTHS = (132, 122, 112, 134, 138, 136, 134, 114, 128, 185)
    _ADV_COLS = (5, 6, 7, 8)

    _SHORT_KIND_CHOICES: tuple[tuple[str, str, str], ...] = (
        ("pp", "孔隙压力 Pp", "总孔隙流体压力 Pp (MPa)，包裹体古压力默认即为此项"),
        ("dp", "超压 ΔP", "剩余孔隙流体压力 ΔP = Pp - Ph (MPa)"),
        ("pc", "压力系数 PC", "压力系数 PC = Pp / Ph（无量纲）"),
    )
    _SHORT_ROLE_CHOICES: tuple[tuple[str, str, str], ...] = (
        ("calibration", "仅标定对比", "仅在图件上叠加测点与残差，不干预正演曲线"),
        ("tectonic_expulsion", "构造排烃泄压", "当计算压力 > 目标值时触发单向泄压并反算残留油气"),
    )
    _SHORT_PHASE_CHOICES: tuple[tuple[str, str, str], ...] = (
        ("gas_first", "气优先", "天然气优先排出（默认，符合郭论文第四章认识）"),
        ("proportional", "按比例同排", "油、气按排烃前地下体积比例同步排出"),
        ("free_gas_only", "仅排游离气", "仅允许游离天然气排出，原油全部保留"),
    )
    _SHORT_POROSITY_CHOICES: tuple[tuple[str, str, str], ...] = (
        ("auto", "自动", "埋藏期继承模型设置；抬升剥蚀期自动按情形 A 保持孔隙度"),
        ("keep_porosity", "情形A-不变", "排烃后孔隙度保持不变（式 2-27 / 式 4-40）"),
        ("compact_closure", "情形B-闭合", "排烃后上覆压实闭合前期消耗的干酪根空间（式 2-29 / 式 4-49）"),
    )

    def __init__(
        self,
        well_name: str,
        formation_names: list[str],
        points: list[dict[str, Any]] | None = None,
        parent: QWidget | None = None,
        *,
        source_formations: list[str] | None = None,
        formation_ages: Mapping[str, float] | None = None,
        formation_depths: Mapping[str, tuple[float, float]] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"古压力实测与构造排烃约束点 · {well_name}")
        self.resize(980, 520)
        self._formations = [str(f).strip() for f in (formation_names or []) if str(f).strip()] or ["Es4scs"]
        self._source_formations = [
            str(f).strip() for f in (source_formations or []) if str(f).strip() in self._formations
        ]
        self._default_fm = self._source_formations[0] if self._source_formations else self._formations[-1]
        self._formation_ages: dict[str, float] = {
            str(k).strip(): float(v) for k, v in (formation_ages or {}).items() if v is not None
        }
        self._formation_depths: dict[str, tuple[float, float]] = {
            str(k).strip(): (float(v[0]), float(v[1]))
            for k, v in (formation_depths or {}).items()
            if v is not None and len(v) == 2
        }

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Context-aware concise guidance banner
        if self._source_formations:
            src_parts = []
            for sfm in self._source_formations[:3]:
                age_s = self._formation_ages.get(sfm)
                dep_r = self._formation_depths.get(sfm)
                info_bits = []
                if dep_r is not None:
                    info_bits.append(f"{dep_r[0]:g}~{dep_r[1]:g} m")
                if age_s is not None:
                    info_bits.append(f"{age_s:g}~0 Ma")
                src_parts.append(f"{sfm}（{'，'.join(info_bits)}）" if info_bits else sfm)
            ctx_line = (
                f"当前井烃源岩：{'、'.join(src_parts)}。"
                "填写「现今深度 (m)」可自动匹配所属层位并精准定位取样点（留空则按层位中点计算）。"
            )
        else:
            max_age = max(self._formation_ages.values(), default=50.0)
            ctx_line = f"填写「现今深度 (m)」可自动匹配所属层位（留空按层位中点）；年龄填 0 ~ {max_age:g} Ma 正数，古压力默认填总孔隙压力 Pp（MPa）。"

        notice = QLabel(
            f"{ctx_line}\n"
            "• 「仅标定对比」：仅在图件中叠加实测散点与残差，不改变正演曲线；\n"
            "• 「构造排烃泄压」：严格单向泄压（仅计算压力 > 实测值时触发排烃；抬升剥蚀期自动保持孔隙度）。"
        )
        notice.setWordWrap(True)
        notice.setStyleSheet(
            "background: #EDF5FA; border: 1px solid #C8DFEE; border-radius: 4px; padding: 7px 10px; color: #1E425E; line-height: 1.45;"
        )
        root.addWidget(notice)

        # Compact action bar + advanced columns toggle
        bar = QHBoxLayout()
        bar.setSpacing(6)
        self.add_btn = QPushButton("新增一行")
        self.sample_btn = QPushButton("填入示例")
        self.sample_btn.setToolTip("按当前井烃源岩与年龄范围自动填入 2 条示范数据（1 条标定 + 1 条构造排烃），可直接修改数字")
        self.del_btn = QPushButton("删除选中行")
        self.import_btn = QPushButton("导入 Excel/CSV…")
        self.import_btn.setToolTip("支持最简 3~4 列（层位、年龄、古压力、备注）或完整导出的 9 列表格")
        self.template_btn = QPushButton("下载模板…")
        self.export_btn = QPushButton("导出表格…")
        for b in (self.add_btn, self.sample_btn, self.del_btn, self.import_btn, self.template_btn, self.export_btn):
            bar.addWidget(b)
        bar.addStretch()
        self.advanced_check = QCheckBox("显示高级列")
        self.advanced_check.setToolTip("展开：压力类型(Pp/ΔP/PC)、持续排烃结束年龄(时间窗)、油气排出策略、排烃后孔隙假设")
        bar.addWidget(self.advanced_check)
        root.addLayout(bar)

        # Table with explicit generous widths & taller rows so combos never clip
        self.table = QTableWidget(0, len(self._CORE_HEADERS))
        self.table.setHorizontalHeaderLabels(list(self._CORE_HEADERS))
        hdr = self.table.horizontalHeader()
        hdr.setFixedHeight(34)
        hdr.setMinimumSectionSize(82)
        hdr.setDefaultAlignment(Qt.AlignmentFlag.AlignCenter)
        fm = hdr.fontMetrics()
        for col_idx in range(len(self._CORE_HEADERS) - 1):
            hdr.setSectionResizeMode(col_idx, QHeaderView.ResizeMode.Interactive)
            min_w = fm.horizontalAdvance(self._CORE_HEADERS[col_idx]) + 34
            self.table.setColumnWidth(col_idx, max(self._COL_WIDTHS[col_idx], min_w))
        hdr.setSectionResizeMode(len(self._CORE_HEADERS) - 1, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(36)
        self.table.verticalHeader().setMinimumSectionSize(34)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        root.addWidget(self.table, 1)

        # Live status + footer
        footer = QHBoxLayout()
        self.summary_label = QLabel("")
        self.summary_label.setStyleSheet("color: #475569; font-size: 12px;")
        footer.addWidget(self.summary_label, 1)
        self.ok_btn = QPushButton("保存并关闭")
        self.ok_btn.setProperty("role", "primary")
        self.cancel_btn = QPushButton("取消")
        footer.addWidget(self.ok_btn)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

        self.add_btn.clicked.connect(lambda: self._append_row())
        self.sample_btn.clicked.connect(self.fill_sample_rows)
        self.del_btn.clicked.connect(self._delete_selected)
        self.import_btn.clicked.connect(self._import_rows)
        self.template_btn.clicked.connect(self._export_template)
        self.export_btn.clicked.connect(self._export_rows)
        self.advanced_check.toggled.connect(self._apply_advanced_visibility)
        self.table.itemChanged.connect(self._on_table_item_changed)
        self.ok_btn.clicked.connect(self._on_accept)
        self.cancel_btn.clicked.connect(self.reject)

        has_non_default_adv = False
        for raw in points or []:
            try:
                pt = PaleoPressurePoint.from_dict(raw)
                self._append_row(pt)
                if (
                    pt.value_kind != "pp"
                    or pt.end_age_ma is not None
                    or pt.phase_strategy != "gas_first"
                    or pt.porosity_mode != "auto"
                ):
                    has_non_default_adv = True
            except Exception:
                continue

        self.advanced_check.setChecked(has_non_default_adv)
        self._apply_advanced_visibility(has_non_default_adv, resize_window=False)
        self._update_summary_label()
        self.screen_guard = WindowBoundsGuard(self)

    @staticmethod
    def _make_combo(choices: tuple[tuple[str, str, str], ...], current_key: str) -> QComboBox:
        cb = QComboBox()
        cb.setMinimumHeight(24)
        for idx, (key, label, tip) in enumerate(choices):
            cb.addItem(label, key)
            cb.setItemData(idx, tip, Qt.ItemDataRole.ToolTipRole)
        pos = cb.findData(current_key)
        cb.setCurrentIndex(max(0, pos))
        cb.setToolTip(cb.itemData(cb.currentIndex(), Qt.ItemDataRole.ToolTipRole) or "")
        cb.currentIndexChanged.connect(
            lambda i, box=cb: box.setToolTip(box.itemData(i, Qt.ItemDataRole.ToolTipRole) or "")
        )
        return cb

    def _apply_advanced_visibility(self, show_adv: bool, *, resize_window: bool = True) -> None:
        for col in self._ADV_COLS:
            self.table.setColumnHidden(col, not show_adv)
        val_header = self.table.horizontalHeaderItem(3)
        if val_header is not None:
            val_header.setText("古压力数值" if show_adv else "古压力 (MPa)")
        if resize_window:
            target_w = 1320 if show_adv else 980
            self.resize(max(self.width(), target_w) if show_adv else min(self.width(), target_w), self.height())

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        """Auto-select matching formation when user enters a present-day TVD depth in column 1."""
        if item.column() != 1 or not self._formation_depths:
            return
        txt = item.text().strip()
        if not txt:
            return
        try:
            z_val = float(txt)
        except ValueError:
            return
        for fm_n, (z0, z1) in self._formation_depths.items():
            if z0 - 1e-6 <= z_val <= z1 + 1e-6:
                fm_cb = self.table.cellWidget(item.row(), 0)
                if isinstance(fm_cb, QComboBox):
                    idx = fm_cb.findText(fm_n)
                    if idx >= 0:
                        fm_cb.setCurrentIndex(idx)
                return

    def _sync_row_role_state(self, row: int) -> None:
        role_cb = self.table.cellWidget(row, 4)
        is_tec = isinstance(role_cb, QComboBox) and role_cb.currentData() == "tectonic_expulsion"
        # End age (col 6), phase strategy (col 7), porosity mode (col 8) only apply to tectonic expulsion
        end_item = self.table.item(row, 6)
        if end_item is not None:
            flags = end_item.flags()
            if is_tec:
                end_item.setFlags(flags | Qt.ItemFlag.ItemIsEditable | Qt.ItemFlag.ItemIsEnabled)
                end_item.setForeground(QColor("#1E293B"))
            else:
                end_item.setFlags((flags & ~Qt.ItemFlag.ItemIsEditable) | Qt.ItemFlag.ItemIsEnabled)
                end_item.setForeground(QColor("#94A3B8"))
        for col in (7, 8):
            w = self.table.cellWidget(row, col)
            if isinstance(w, QComboBox):
                w.setEnabled(is_tec)
        self._update_summary_label()

    def _update_summary_label(self) -> None:
        total = self.table.rowCount()
        if total == 0:
            self.summary_label.setText("当前尚未录入数据；点击「新增一行」或「填入示例」即可开始。")
            return
        tec = 0
        for r in range(total):
            w = self.table.cellWidget(r, 4)
            if isinstance(w, QComboBox) and w.currentData() == "tectonic_expulsion":
                tec += 1
        cal = total - tec
        self.summary_label.setText(f"当前共 {total} 条（标定对比 {cal} 条 · 构造排烃泄压 {tec} 条）")

    def _append_row(self, pt: PaleoPressurePoint | None = None) -> None:
        self.table.blockSignals(True)
        try:
            row = self.table.rowCount()
            self.table.insertRow(row)

            fm_cb = QComboBox()
            fm_cb.setEditable(True)
            fm_cb.setMinimumHeight(24)
            for fm in self._formations:
                fm_cb.addItem(fm)
            target_fm = pt.formation if (pt is not None and pt.formation) else self._default_fm
            idx = fm_cb.findText(target_fm)
            if idx >= 0:
                fm_cb.setCurrentIndex(idx)
            else:
                fm_cb.setEditText(target_fm)
            self.table.setCellWidget(row, 0, fm_cb)

            depth_txt = "" if (pt is None or pt.depth_m is None) else f"{pt.depth_m:g}"
            default_age = min(15.0, round(self._formation_ages.get(target_fm, 30.0) * 0.4, 1))
            age_txt = f"{pt.age_ma:g}" if pt is not None else f"{default_age:g}"
            val_txt = f"{pt.value:g}" if pt is not None else "45"
            end_txt = "" if (pt is None or pt.end_age_ma is None) else f"{pt.end_age_ma:g}"
            note_txt = pt.note if pt is not None else ""

            for col, text in ((1, depth_txt), (2, age_txt), (3, val_txt), (6, end_txt), (9, note_txt)):
                it = QTableWidgetItem(text)
                if col in (1, 2, 3, 6):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if col == 1:
                    it.setToolTip("填写样品的现今垂深 TVD (m) 将自动匹配所属层位；留空则按该层位中点计算")
                self.table.setItem(row, col, it)

            role_cb = self._make_combo(self._SHORT_ROLE_CHOICES, pt.role if pt else "calibration")
            kind_cb = self._make_combo(self._SHORT_KIND_CHOICES, pt.value_kind if pt else "pp")
            phase_cb = self._make_combo(self._SHORT_PHASE_CHOICES, pt.phase_strategy if pt else "gas_first")
            pmode_cb = self._make_combo(self._SHORT_POROSITY_CHOICES, pt.porosity_mode if pt else "auto")

            self.table.setCellWidget(row, 4, role_cb)
            self.table.setCellWidget(row, 5, kind_cb)
            self.table.setCellWidget(row, 7, phase_cb)
            self.table.setCellWidget(row, 8, pmode_cb)

            role_cb.currentIndexChanged.connect(lambda _i=0, cb=role_cb: self._on_role_combo_changed(cb))
        finally:
            self.table.blockSignals(False)
        self._sync_row_role_state(row)

    def _on_role_combo_changed(self, combo: QComboBox) -> None:
        for r in range(self.table.rowCount()):
            if self.table.cellWidget(r, 4) is combo:
                self._sync_row_role_state(r)
                return

    def fill_sample_rows(self) -> None:
        """Populate 2 well-tailored example rows so users immediately see the expected format."""
        fm = self._default_fm
        max_age = self._formation_ages.get(fm, 40.0)
        a_early = round(max(min(max_age * 0.45, max_age - 2.0), 2.0), 1)
        a_late = round(max(min(max_age * 0.15, a_early - 1.5), 1.0), 1)
        dep_rng = self._formation_depths.get(fm)
        sample_z = round(0.5 * (dep_rng[0] + dep_rng[1]), 1) if dep_rng is not None else None
        samples = [
            PaleoPressurePoint(
                formation=fm,
                depth_m=sample_z,
                age_ma=a_early,
                value=45.0,
                value_kind="pp",
                role="tectonic_expulsion",
                note="示例：方解石脉1期（构造泄压）",
            ),
            PaleoPressurePoint(
                formation=fm,
                depth_m=None,
                age_ma=a_late,
                value=48.0,
                value_kind="pp",
                role="calibration",
                note="示例：方解石脉2期（仅标定对比）",
            ),
        ]
        for pt in samples:
            self._append_row(pt)

    def _delete_selected(self) -> None:
        rows = sorted({idx.row() for idx in self.table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.table.removeRow(r)
        self._update_summary_label()

    def _import_rows(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入古压力与构造排烃约束点", "", "表格文件 (*.xlsx *.csv *.txt);;所有文件 (*)"
        )
        if not path:
            return
        try:
            raw_rows = import_table_rows_from_file(path)
            added = 0
            for r in raw_rows:
                if len(r) < 3:
                    continue
                try:
                    age_v = float(r[1])
                except ValueError:
                    continue  # header row

                fm_v = r[0].strip() or self._default_fm
                # Detect simple 3~5 col format: (formation, age, value[, role_or_note[, note]])
                # vs full 9 col format: (formation, age, end_age, value, value_kind, role, phase, porosity, note)
                if len(r) >= 6 and r[4].strip().lower() in ("pp", "dp", "pc"):
                    end_v = float(r[2]) if r[2].strip() else None
                    val_v = float(r[3])
                    v_kind = r[4]
                    role_v = r[5]
                    phase_v = r[6] if len(r) > 6 else "gas_first"
                    pmode_v = r[7] if len(r) > 7 else "auto"
                    note_v = r[8] if len(r) > 8 else ""
                else:
                    val_v = float(r[2])
                    end_v = None
                    v_kind = "pp"
                    role_v = "calibration"
                    phase_v = "gas_first"
                    pmode_v = "auto"
                    note_v = ""
                    if len(r) >= 4 and r[3].strip():
                        c3 = r[3].strip().lower()
                        if c3 in ("tectonic_expulsion", "构造排烃", "构造排烃泄压", "泄压", "yes", "true", "1"):
                            role_v = "tectonic_expulsion"
                            note_v = r[4].strip() if len(r) > 4 else ""
                        elif c3 in ("calibration", "仅标定对比", "标定", "no", "false", "0"):
                            role_v = "calibration"
                            note_v = r[4].strip() if len(r) > 4 else ""
                        else:
                            note_v = r[3].strip()

                pt = PaleoPressurePoint.from_dict({
                    "formation": fm_v,
                    "age_ma": age_v,
                    "end_age_ma": end_v,
                    "value": val_v,
                    "value_kind": v_kind,
                    "role": role_v,
                    "phase_strategy": phase_v,
                    "porosity_mode": pmode_v,
                    "note": note_v,
                })
                self._append_row(pt)
                added += 1
            QMessageBox.information(self, "导入完成", f"已导入 {added} 条古压力/构造排烃记录。")
        except Exception as exc:
            QMessageBox.warning(self, "导入失败", str(exc))

    def _export_template(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "保存古压力导入模板", "古压力与构造排烃模板.xlsx", "Excel (*.xlsx);;CSV (*.csv)"
        )
        if not path:
            return
        try:
            fm = self._default_fm
            dep_rng = self._formation_depths.get(fm)
            z_sample = f"{round(0.5 * (dep_rng[0] + dep_rng[1]), 1):g}" if dep_rng is not None else ""
            export_table_rows_to_file(
                path,
                ["层位", "现今深度(m,可留空)", "年龄(Ma)", "古压力Pp(MPa)", "用途(仅标定对比/构造排烃泄压)", "备注"],
                [
                    [fm, z_sample, "15.0", "45.0", "构造排烃泄压", "方解石脉1期（可修改）"],
                    [fm, "", "5.0", "48.0", "仅标定对比", "方解石脉2期（可修改）"],
                ],
            )
            QMessageBox.information(self, "模板已导出", f"模板已保存到：\n{path}")
        except Exception as exc:
            QMessageBox.warning(self, "导出模板失败", str(exc))

    def _export_rows(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "导出古压力与构造排烃约束点", "paleo_pressure_points.xlsx", "Excel (*.xlsx);;CSV (*.csv)"
        )
        if not path:
            return
        try:
            pts = self.collect_points()
            rows = [
                [
                    p["formation"],
                    "" if p.get("depth_m") is None else str(p["depth_m"]),
                    str(p["age_ma"]),
                    "" if p["end_age_ma"] is None else str(p["end_age_ma"]),
                    str(p["value"]),
                    p["value_kind"],
                    p["role"],
                    p["phase_strategy"],
                    p["porosity_mode"],
                    p["note"],
                ]
                for p in pts
            ]
            export_table_rows_to_file(
                path,
                ["formation", "depth_m", "age_ma", "end_age_ma", "value", "value_kind", "role", "phase_strategy", "porosity_mode", "note"],
                rows,
            )
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def collect_points(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in range(self.table.rowCount()):
            fm_cb = self.table.cellWidget(r, 0)
            fm = fm_cb.currentText().strip() if isinstance(fm_cb, QComboBox) else ""
            dep_it = self.table.item(r, 1)
            age_it = self.table.item(r, 2)
            val_it = self.table.item(r, 3)
            end_it = self.table.item(r, 6)
            note_it = self.table.item(r, 9)
            dep_s = dep_it.text().strip() if dep_it is not None else ""
            age_s = age_it.text().strip() if age_it is not None else ""
            val_s = val_it.text().strip() if val_it is not None else ""
            end_s = end_it.text().strip() if end_it is not None else ""
            if not fm and not dep_s and not age_s and not val_s:
                continue
            try:
                depth_val = float(dep_s) if dep_s else None
                age_val = float(age_s)
                val_num = float(val_s)
                end_val = float(end_s) if end_s else None
            except ValueError as exc:
                raise ValueError(f"第 {r + 1} 行深度、年龄或古压力数值格式无效。") from exc
            if depth_val is not None and depth_val < 0.0:
                raise ValueError(f"第 {r + 1} 行现今深度不能为负数。")
            if not fm and depth_val is not None and self._formation_depths:
                for fm_n, (z0, z1) in self._formation_depths.items():
                    if z0 - 1e-6 <= depth_val <= z1 + 1e-6:
                        fm = fm_n
                        break
            if not fm:
                raise ValueError(f"第 {r + 1} 行缺少目标层位（或现今深度未命中任何层位）。")
            if age_val < 0.0:
                raise ValueError(f"第 {r + 1} 行年龄不能为负数。")
            if val_num < 0.0:
                raise ValueError(f"第 {r + 1} 行古压力数值不能为负数。")

            role_cb = self.table.cellWidget(r, 4)
            kind_cb = self.table.cellWidget(r, 5)
            phase_cb = self.table.cellWidget(r, 7)
            pmode_cb = self.table.cellWidget(r, 8)

            role_val = role_cb.currentData() if isinstance(role_cb, QComboBox) else "calibration"
            pt = PaleoPressurePoint.from_dict({
                "formation": fm,
                "depth_m": depth_val,
                "age_ma": age_val,
                "end_age_ma": end_val if role_val == "tectonic_expulsion" else None,
                "value": val_num,
                "value_kind": kind_cb.currentData() if isinstance(kind_cb, QComboBox) else "pp",
                "role": role_val,
                "phase_strategy": phase_cb.currentData() if isinstance(phase_cb, QComboBox) else "gas_first",
                "porosity_mode": pmode_cb.currentData() if isinstance(pmode_cb, QComboBox) else "auto",
                "note": note_it.text().strip() if note_it is not None else "",
            })
            out.append(pt.to_dict())
        return out

    def _on_accept(self) -> None:
        try:
            self.collect_points()
        except Exception as exc:
            QMessageBox.warning(self, "古压力约束点校验未通过", str(exc))
            return
        self.accept()
