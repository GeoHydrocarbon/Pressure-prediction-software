"""BasinMod 1-D graph setup dialogs (Burial History, X vs. Time, X vs. Depth) and MDI custom graph view."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from ..charts import FigureStyle
from ..plot_frame import PlotResizeControls
from ..ui_style import AspectPreview, WindowBoundsGuard
from .plotting import (
    BURIAL_CONTOUR_FIELDS,
    X_VS_DEPTH_VARS,
    X_VS_TIME_VARS,
    apply_figure_style,
    build_custom_burial_figure,
    build_x_vs_depth_figure,
    build_x_vs_time_figure,
    export_custom_graph_data,
)
from .widgets import (
    apply_basin_style_inplace,
    default_basin_figure_style,
    open_basin_style_dialog,
    reset_toolbar_dialogs,
)

COMPACT_LIST_QSS = (
    "QListWidget { background: #FFFFFF; border: 1px solid #94A3B8; border-radius: 2px; outline: none; font-size: 12px; }"
    "QListWidget::item { padding: 3px 6px; border-radius: 0px; }"
    "QListWidget::item:selected { background: #2563EB; color: #FFFFFF; }"
)
PREVIEW_LIST_QSS = (
    "QListWidget { background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 2px; color: #334155; font-size: 12px; }"
    "QListWidget::item { padding: 3px 6px; border-radius: 0px; }"
)


class BurialHistoryDialog(QDialog):
    """BasinMod 1-D Burial History graph setup dialog (Image 3 style)."""

    def __init__(
        self,
        formation_names: list[str],
        initial: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("埋藏史绘图设置 (Burial History)")
        self.resize(560, 340)
        self._formation_names = list(formation_names)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(10)

        main = QHBoxLayout()
        main.setSpacing(16)

        # Left column: core checkboxes
        left = QVBoxLayout()
        left.setSpacing(8)
        self.burial_curve_cb = QCheckBox("埋藏史曲线 (Burial history curve)")
        self.isotherms_cb = QCheckBox("等温线 (Isotherms)")
        self.maturity_vr_cb = QCheckBox("成熟度 Ro 窗口填色 (Maturity VR windows)")
        self.shade_lith_cb = QCheckBox("岩性填充 (Shade lithology)")
        for cb in (self.burial_curve_cb, self.isotherms_cb, self.maturity_vr_cb, self.shade_lith_cb):
            left.addWidget(cb)
        left.addStretch()
        main.addLayout(left)

        # Right column: Event name multi-select list + key numeric/combo options
        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(QLabel("选择绘制层位 (Event name，可多选)："))
        self.event_list = QListWidget()
        self.event_list.setStyleSheet(COMPACT_LIST_QSS)
        self.event_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.event_list.setMinimumHeight(180)
        for name in self._formation_names:
            self.event_list.addItem(name)
        right.addWidget(self.event_list, 1)

        form = QFormLayout()
        form.setSpacing(6)
        self.iso_interval_spin = QDoubleSpinBox()
        self.iso_interval_spin.setRange(2.0, 100.0)
        self.iso_interval_spin.setDecimals(1)
        self.iso_interval_spin.setSuffix(" °C")
        form.addRow("等温线间隔 (Isotherm interval)", self.iso_interval_spin)

        self.contour_combo = QComboBox()
        for key, label in BURIAL_CONTOUR_FIELDS:
            self.contour_combo.addItem(label, key)
        form.addRow("云图背景属性 (Contour field)", self.contour_combo)
        right.addLayout(form)
        main.addLayout(right, 1)
        root.addLayout(main, 1)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #CBD5E1;")
        root.addWidget(sep)

        footer = QHBoxLayout()
        footer.addStretch()
        self.draw_btn = QPushButton("绘制图件 (Draw Graph)")
        self.draw_btn.setProperty("role", "primary")
        self.reset_btn = QPushButton("重置 (Reset)")
        self.cancel_btn = QPushButton("取消 (Cancel)")
        for btn in (self.draw_btn, self.reset_btn, self.cancel_btn):
            footer.addWidget(btn)
        root.addLayout(footer)

        self.maturity_vr_cb.toggled.connect(self._sync_vr_contour)
        self.draw_btn.clicked.connect(self.accept)
        self.reset_btn.clicked.connect(self.reset_defaults)
        self.cancel_btn.clicked.connect(self.reject)

        self.apply_options(initial or {})
        self.screen_guard = WindowBoundsGuard(self)

    def _sync_vr_contour(self, checked: bool) -> None:
        if checked and self.contour_combo.currentData() == "none":
            self.contour_combo.setCurrentIndex(self.contour_combo.findData("ro"))
        elif not checked and self.contour_combo.currentData() == "ro":
            self.contour_combo.setCurrentIndex(self.contour_combo.findData("none"))

    def reset_defaults(self) -> None:
        self.apply_options({})

    def apply_options(self, opts: dict[str, Any]) -> None:
        self.burial_curve_cb.setChecked(bool(opts.get("show_burial_curve", True)))
        self.isotherms_cb.setChecked(bool(opts.get("show_isotherms", True)))
        self.maturity_vr_cb.setChecked(bool(opts.get("show_maturity_windows", True)))
        self.shade_lith_cb.setChecked(bool(opts.get("shade_lithology", False)))
        self.iso_interval_spin.setValue(float(opts.get("isotherm_interval_c", 20.0)))
        cf = str(opts.get("contour_field", "ro" if self.maturity_vr_cb.isChecked() else "none"))
        idx = self.contour_combo.findData(cf)
        self.contour_combo.setCurrentIndex(max(0, idx))

        selected = set(opts.get("selected_formations") or self._formation_names)
        for i in range(self.event_list.count()):
            it = self.event_list.item(i)
            it.setSelected(it.text() in selected)

    def options(self) -> dict[str, Any]:
        selected = [self.event_list.item(i).text() for i in range(self.event_list.count()) if self.event_list.item(i).isSelected()]
        return {
            "show_burial_curve": self.burial_curve_cb.isChecked(),
            "show_isotherms": self.isotherms_cb.isChecked(),
            "isotherm_interval_c": self.iso_interval_spin.value(),
            "show_maturity_windows": self.maturity_vr_cb.isChecked(),
            "contour_field": self.contour_combo.currentData() or "none",
            "shade_lithology": self.shade_lith_cb.isChecked(),
            "selected_formations": selected or list(self._formation_names),
        }


class XvsTimeDialog(QDialog):
    """BasinMod 1-D X vs. Time graph setup dialog supporting layer or present-day depth tracking."""

    def __init__(
        self,
        formation_names: list[str],
        default_formation: str | None = None,
        initial: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        *,
        formation_depths: dict[str, tuple[float, float]] | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("参数随时间变化绘图设置 (X vs. Time)")
        self.resize(740, 560)
        self._formation_names = list(formation_names)
        self._default_formation = default_formation or (formation_names[-1] if formation_names else "")
        self._formation_depths: dict[str, tuple[float, float]] = dict(formation_depths or {})

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        # Explicit, unmissable tracking mode switch (Formation vs Present-Day Depth)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(12)
        self.mode_fm_radio = QRadioButton("按层位追踪 (Formation)")
        self.mode_depth_radio = QRadioButton("按现今深度追踪 (Present TVD)：")
        self.mode_fm_radio.setChecked(True)
        self.spec_depth_spin = QDoubleSpinBox()
        self.spec_depth_spin.setRange(0.0, 15000.0)
        self.spec_depth_spin.setDecimals(1)
        self.spec_depth_spin.setSuffix(" m")
        self.spec_depth_spin.setMinimumWidth(110)
        self.spec_depth_spin.setValue(3000.0)
        self.depth_match_label = QLabel("")
        self.depth_match_label.setStyleSheet("color: #2563EB; font-size: 12px;")
        mode_row.addWidget(self.mode_fm_radio)
        mode_row.addWidget(self.mode_depth_radio)
        mode_row.addWidget(self.spec_depth_spin)
        mode_row.addWidget(self.depth_match_label, 1)
        root.addLayout(mode_row)

        self.fm_list = QListWidget()
        self.fm_list.setStyleSheet(COMPACT_LIST_QSS)
        self.fm_list.setMaximumHeight(140)
        for name in self._formation_names:
            rng = self._formation_depths.get(name)
            label = f"{name}  ({rng[0]:g} ~ {rng[1]:g} m)" if rng is not None else name
            it = QListWidgetItem(label)
            it.setData(Qt.ItemDataRole.UserRole, name)
            self.fm_list.addItem(it)
        root.addWidget(self.fm_list)

        # Dual parameter lists
        lists_row = QHBoxLayout()
        lists_row.setSpacing(10)

        left_box = QVBoxLayout()
        left_box.addWidget(QLabel("可选参数 (All X vs. Time，按 Ctrl/Shift 多选)："))
        self.all_vars_list = QListWidget()
        self.all_vars_list.setStyleSheet(COMPACT_LIST_QSS)
        self.all_vars_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for key, lbl, unit in X_VS_TIME_VARS:
            it = QListWidgetItem(f"{lbl} ({unit})")
            it.setData(Qt.ItemDataRole.UserRole, key)
            self.all_vars_list.addItem(it)
        left_box.addWidget(self.all_vars_list, 1)
        lists_row.addLayout(left_box, 1)

        right_box = QVBoxLayout()
        right_box.addWidget(QLabel("待绘制参数 (Values to plot)："))
        self.selected_vars_list = QListWidget()
        self.selected_vars_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.selected_vars_list.setStyleSheet(PREVIEW_LIST_QSS)
        right_box.addWidget(self.selected_vars_list, 1)
        lists_row.addLayout(right_box, 1)
        root.addLayout(lists_row, 1)

        # Bottom key options
        opt_row1 = QHBoxLayout()
        opt_row1.addWidget(QLabel("层位内位置 (Show formation)："))
        self.pos_combo = QComboBox()
        for label, key in (("顶界 Top", "top"), ("中部 Middle", "middle"), ("底界 Bottom", "bottom")):
            self.pos_combo.addItem(label, key)
        opt_row1.addWidget(self.pos_combo)
        opt_row1.addStretch()
        root.addLayout(opt_row1)

        opt_row2 = QHBoxLayout()
        self.overlay_cb = QCheckBox("叠加绘制在同一图框 (Overlay)")
        self.mat_win_cb = QCheckBox("叠加成熟度窗口线 (Maturity windows)")
        self.fm_label_cb = QCheckBox("显示层位标注 (Draw formation labels)")
        opt_row2.addWidget(self.overlay_cb)
        opt_row2.addWidget(self.mat_win_cb)
        opt_row2.addWidget(self.fm_label_cb)
        opt_row2.addStretch()
        root.addLayout(opt_row2)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #CBD5E1;")
        root.addWidget(sep)

        footer = QHBoxLayout()
        footer.addStretch()
        self.draw_btn = QPushButton("绘制图件 (Draw Graph)")
        self.draw_btn.setProperty("role", "primary")
        self.reset_btn = QPushButton("重置 (Reset)")
        self.cancel_btn = QPushButton("取消 (Cancel)")
        for btn in (self.draw_btn, self.reset_btn, self.cancel_btn):
            footer.addWidget(btn)
        root.addLayout(footer)

        self.all_vars_list.itemSelectionChanged.connect(self._sync_selected_preview)
        self.mode_fm_radio.toggled.connect(self._sync_depth_enable)
        self.mode_depth_radio.toggled.connect(self._sync_depth_enable)
        self.spec_depth_spin.valueChanged.connect(self._update_depth_match_hint)
        self.draw_btn.clicked.connect(self._on_accept)
        self.reset_btn.clicked.connect(self.reset_defaults)
        self.cancel_btn.clicked.connect(self.reject)

        self.apply_options(initial or {})
        self.screen_guard = WindowBoundsGuard(self)

    def _sync_selected_preview(self) -> None:
        self.selected_vars_list.clear()
        for it in self.all_vars_list.selectedItems():
            self.selected_vars_list.addItem(it.text())

    def _update_depth_match_hint(self) -> None:
        if not self._formation_depths:
            self.depth_match_label.setText("")
            return
        z = self.spec_depth_spin.value()
        for fm_n, (z0, z1) in self._formation_depths.items():
            if z0 - 1e-6 <= z <= z1 + 1e-6:
                self.depth_match_label.setText(f"→ 位于 {fm_n} ({z0:g}~{z1:g} m)")
                return
        max_z = max((z1 for _, z1 in self._formation_depths.values()), default=0.0)
        self.depth_match_label.setText(f"（超出井底 {max_z:g} m）" if z > max_z else "")

    def _sync_depth_enable(self, *_args) -> None:
        is_spec = self.mode_depth_radio.isChecked()
        self.spec_depth_spin.setEnabled(is_spec)
        self.fm_list.setEnabled(not is_spec)
        self.pos_combo.setEnabled(not is_spec)
        self.depth_match_label.setVisible(is_spec)
        if is_spec:
            self._update_depth_match_hint()

    def reset_defaults(self) -> None:
        self.apply_options({})

    def apply_options(self, opts: dict[str, Any]) -> None:
        target_fm = str(opts.get("formation") or self._default_formation)
        is_spec = target_fm == "__SPECIFIED_DEPTH__"
        self.mode_depth_radio.setChecked(is_spec)
        self.mode_fm_radio.setChecked(not is_spec)

        found = False
        match_name = self._default_formation if is_spec else target_fm
        for i in range(self.fm_list.count()):
            it = self.fm_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == match_name:
                self.fm_list.setCurrentRow(i)
                found = True
                break
        if not found and self.fm_list.count() > 0:
            self.fm_list.setCurrentRow(self.fm_list.count() - 1)

        chosen_vars = set(opts.get("variables") or ["oil_gen_rate", "gas_gen_rate", "ro"])
        self.all_vars_list.clearSelection()
        for i in range(self.all_vars_list.count()):
            it = self.all_vars_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) in chosen_vars:
                it.setSelected(True)
        self._sync_selected_preview()

        pos = str(opts.get("position", "middle")).lower()
        self.pos_combo.setCurrentIndex(max(0, self.pos_combo.findData(pos)))
        default_z = 3000.0
        if self._default_formation in self._formation_depths:
            z0, z1 = self._formation_depths[self._default_formation]
            default_z = round(0.5 * (z0 + z1), 1)
        self.spec_depth_spin.setValue(float(opts.get("specified_depth_m") or default_z))
        self.overlay_cb.setChecked(bool(opts.get("overlay_curves", True)))
        self.mat_win_cb.setChecked(bool(opts.get("show_maturity_windows", True)))
        self.fm_label_cb.setChecked(bool(opts.get("show_formation_labels", True)))
        self._sync_depth_enable()

    def options(self) -> dict[str, Any]:
        if self.mode_depth_radio.isChecked():
            fm = "__SPECIFIED_DEPTH__"
        else:
            cur = self.fm_list.currentItem()
            fm = cur.data(Qt.ItemDataRole.UserRole) if cur is not None else self._default_formation
        variables = [it.data(Qt.ItemDataRole.UserRole) for it in self.all_vars_list.selectedItems()]
        return {
            "formation": fm,
            "position": self.pos_combo.currentData() or "middle",
            "specified_depth_m": self.spec_depth_spin.value(),
            "variables": variables,
            "overlay_curves": self.overlay_cb.isChecked(),
            "show_maturity_windows": self.mat_win_cb.isChecked(),
            "show_formation_labels": self.fm_label_cb.isChecked(),
        }

    def _on_accept(self) -> None:
        if not self.all_vars_list.selectedItems():
            QMessageBox.information(self, "请选择参数", "请至少选择 1 个待绘制参数。")
            return
        self.accept()


class XvsDepthDialog(QDialog):
    """BasinMod 1-D X vs. Depth graph setup dialog (Image 5 style)."""

    def __init__(
        self,
        max_age_ma: float = 65.0,
        initial: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("参数随深度变化绘图设置 (X vs. Depth)")
        self.resize(760, 420)
        self._max_age = max(float(max_age_ma), 1.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        main = QHBoxLayout()
        main.setSpacing(14)

        # Left column: core checkboxes
        left = QVBoxLayout()
        left.setSpacing(8)
        self.overlay_cb = QCheckBox("叠加绘制在同一图框 (Overlay)")
        self.ro_log_cb = QCheckBox("Ro 横轴对数刻度 (Log Ro)")
        self.grid_cb = QCheckBox("地层界线网格 (Formation grid)")
        self.bht_cb = QCheckBox("叠加实测地温 BHT (Draw BHTs)")
        self.ro_cb = QCheckBox("叠加实测 Ro 标定点 (Measured Ro)")
        self.nosek_cb = QCheckBox("叠加无温度校正对照曲线")
        self.mat_win_cb = QCheckBox("叠加成熟度窗口带 (Maturity windows)")
        for cb in (self.overlay_cb, self.ro_log_cb, self.grid_cb, self.bht_cb, self.ro_cb, self.nosek_cb, self.mat_win_cb):
            left.addWidget(cb)
        left.addStretch()
        main.addLayout(left)

        # Right side: dual parameter lists + time slice
        right = QVBoxLayout()
        right.setSpacing(8)
        lists_row = QHBoxLayout()
        lists_row.setSpacing(8)

        col1 = QVBoxLayout()
        col1.addWidget(QLabel("可选参数 (All X vs. Depth)："))
        self.all_vars_list = QListWidget()
        self.all_vars_list.setStyleSheet(COMPACT_LIST_QSS)
        self.all_vars_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        for key, lbl, unit in X_VS_DEPTH_VARS:
            it = QListWidgetItem(f"{lbl} ({unit})")
            it.setData(Qt.ItemDataRole.UserRole, key)
            self.all_vars_list.addItem(it)
        col1.addWidget(self.all_vars_list, 1)
        lists_row.addLayout(col1, 1)

        col2 = QVBoxLayout()
        col2.addWidget(QLabel("待绘制参数 (Values to plot)："))
        self.selected_vars_list = QListWidget()
        self.selected_vars_list.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.selected_vars_list.setStyleSheet(PREVIEW_LIST_QSS)
        col2.addWidget(self.selected_vars_list, 1)
        lists_row.addLayout(col2, 1)
        right.addLayout(lists_row, 1)

        ts_row = QHBoxLayout()
        ts_row.addStretch()
        ts_row.addWidget(QLabel("时间切片 Time slice (Ma)："))
        self.time_slice_spin = QDoubleSpinBox()
        self.time_slice_spin.setRange(0.0, self._max_age)
        self.time_slice_spin.setDecimals(2)
        self.time_slice_spin.setSingleStep(1.0)
        self.time_slice_spin.setSuffix(" Ma")
        ts_row.addWidget(self.time_slice_spin)
        right.addLayout(ts_row)
        main.addLayout(right, 1)
        root.addLayout(main, 1)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #CBD5E1;")
        root.addWidget(sep)

        footer = QHBoxLayout()
        footer.addStretch()
        self.draw_btn = QPushButton("绘制图件 (Draw Graph)")
        self.draw_btn.setProperty("role", "primary")
        self.reset_btn = QPushButton("重置 (Reset)")
        self.cancel_btn = QPushButton("取消 (Cancel)")
        for btn in (self.draw_btn, self.reset_btn, self.cancel_btn):
            footer.addWidget(btn)
        root.addLayout(footer)

        self.all_vars_list.itemSelectionChanged.connect(self._sync_selected_preview)
        self.draw_btn.clicked.connect(self._on_accept)
        self.reset_btn.clicked.connect(self.reset_defaults)
        self.cancel_btn.clicked.connect(self.reject)

        self.apply_options(initial or {})
        self.screen_guard = WindowBoundsGuard(self)

    def _sync_selected_preview(self) -> None:
        self.selected_vars_list.clear()
        for it in self.all_vars_list.selectedItems():
            self.selected_vars_list.addItem(it.text())

    def reset_defaults(self) -> None:
        self.apply_options({})

    def apply_options(self, opts: dict[str, Any]) -> None:
        self.overlay_cb.setChecked(bool(opts.get("overlay_curves", True)))
        self.ro_log_cb.setChecked(bool(opts.get("ro_log_scale", True)))
        self.grid_cb.setChecked(bool(opts.get("show_formation_grid", True)))
        self.bht_cb.setChecked(bool(opts.get("draw_bhts", True)))
        self.ro_cb.setChecked(bool(opts.get("draw_measured_ro", True)))
        self.nosek_cb.setChecked(bool(opts.get("draw_no_sekiguchi", False)))
        self.mat_win_cb.setChecked(bool(opts.get("show_maturity_windows", True)))
        self.time_slice_spin.setValue(float(opts.get("time_slice_ma", 0.0)))

        chosen_vars = set(opts.get("variables") or ["temp_c", "ro"])
        self.all_vars_list.clearSelection()
        for i in range(self.all_vars_list.count()):
            it = self.all_vars_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) in chosen_vars:
                it.setSelected(True)
        self._sync_selected_preview()

    def options(self) -> dict[str, Any]:
        variables = [it.data(Qt.ItemDataRole.UserRole) for it in self.all_vars_list.selectedItems()]
        return {
            "variables": variables,
            "time_slice_ma": self.time_slice_spin.value(),
            "overlay_curves": self.overlay_cb.isChecked(),
            "ro_log_scale": self.ro_log_cb.isChecked(),
            "show_formation_grid": self.grid_cb.isChecked(),
            "draw_bhts": self.bht_cb.isChecked(),
            "draw_measured_ro": self.ro_cb.isChecked(),
            "draw_no_sekiguchi": self.nosek_cb.isChecked(),
            "show_maturity_windows": self.mat_win_cb.isChecked(),
        }

    def _on_accept(self) -> None:
        if not self.all_vars_list.selectedItems():
            QMessageBox.information(self, "请选择参数", "请至少选择 1 个待绘制参数。")
            return
        self.accept()


class BasinCustomGraphView(QWidget):
    """Central MDI document widget displaying a BasinMod-configured StdBhist / XvTime / XvDepth figure."""

    def __init__(
        self,
        graph_kind: str,
        graph_options: dict[str, Any],
        run_dir: Path,
        result,
        *,
        events: list[dict[str, Any]] | None = None,
        obs_ro_tvd=None,
        obs_ro_val=None,
        obs_bht_tvd=None,
        obs_bht_temp=None,
        result_no_sekiguchi=None,
        on_reconfigure: Callable[["BasinCustomGraphView"], None] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.graph_kind = graph_kind
        self.graph_options = deepcopy(graph_options)
        self.run_dir = Path(run_dir).resolve()
        self.result = result
        self.events = events or []
        self.obs_ro_tvd = obs_ro_tvd
        self.obs_ro_val = obs_ro_val
        self.obs_bht_tvd = obs_bht_tvd
        self.obs_bht_temp = obs_bht_temp
        self.result_no_sekiguchi = result_no_sekiguchi
        self.current_figure: Figure | None = None
        self.plot_style = default_basin_figure_style(width_cm=24.0, height_cm=15.0, dpi=300)
        self._default_size_cm: tuple[float, float] = (24.0, 15.0)
        self._style_customized = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(4)

        self.canvas = FigureCanvasQTAgg(Figure(facecolor="#FFFFFF"))
        self.canvas.setMinimumSize(0, 0)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        top.addWidget(self.toolbar, 1)
        if on_reconfigure is not None:
            cfg_btn = QPushButton("绘图设置…")
            cfg_btn.setMinimumHeight(24)
            cfg_btn.clicked.connect(lambda: on_reconfigure(self))
            top.addWidget(cfg_btn)
        self.style_btn = QPushButton("字体/样式…")
        self.style_btn.setMinimumHeight(24)
        self.style_btn.clicked.connect(self.choose_plot_style)
        top.addWidget(self.style_btn)
        self.copy_btn = QPushButton("复制图片")
        self.copy_btn.setMinimumHeight(24)
        self.copy_btn.setToolTip("复制当前高清图件到剪贴板（≥300 DPI）")
        self.copy_btn.clicked.connect(self.copy_to_clipboard)
        top.addWidget(self.copy_btn)
        export_btn = QPushButton("导出图件…")
        export_btn.setMinimumHeight(24)
        export_btn.clicked.connect(self.choose_export_figure)
        top.addWidget(export_btn)
        self.export_data_btn = QPushButton("导出数据…")
        self.export_data_btn.setMinimumHeight(24)
        self.export_data_btn.clicked.connect(self.choose_export_data)
        top.addWidget(self.export_data_btn)
        dir_btn = QPushButton("打开成果目录")
        dir_btn.setMinimumHeight(24)
        dir_btn.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir))))
        top.addWidget(dir_btn)
        layout.addLayout(top)

        self.aspect_preview = AspectPreview(self.canvas)
        self.preview_controls = PlotResizeControls(self.aspect_preview, "basin_custom", self)
        layout.addWidget(self.preview_controls)

        self.preview_scroll = QScrollArea()
        self.preview_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.preview_scroll.setMinimumSize(0, 0)
        self.preview_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview_scroll.setWidget(self.aspect_preview)
        layout.addWidget(self.preview_scroll, 1)

        self.status_label = QLabel("")
        self.status_label.setObjectName("statusMessage")
        self.status_label.setStyleSheet("color: #475569; font-size: 11px;")
        layout.addWidget(self.status_label)

        from ..plot_settings import install_hover_cursor, register_plot_style_target
        install_hover_cursor(self.canvas, value_provider=self._hover_readout)
        register_plot_style_target(self, "apply_plot_style_inplace")

        self.redraw()

    def _hover_readout(self, ax, x: float, y: float) -> str | None:
        from .widgets import format_basin_burial_hover
        if self.graph_kind == "burial" and self.canvas.figure.axes and ax is self.canvas.figure.axes[0]:
            return format_basin_burial_hover(self.result, x, y)
        return None

    def copy_to_clipboard(self) -> None:
        from ..plot_settings import copy_figure_to_clipboard
        try:
            w, h, dpi = copy_figure_to_clipboard(self.canvas, self.plot_style)
            self.status_label.setText(f"已复制高清图件到剪贴板（{w} × {h} px，{dpi} DPI），可直接 Ctrl+V 粘贴。")
        except Exception as exc:
            QMessageBox.warning(self, "复制图片失败", str(exc))

    def build_figure(self, dpi: int = 110) -> Figure:
        if self.graph_kind == "burial":
            return build_custom_burial_figure(self.result, self.graph_options, events=self.events, dpi=dpi)
        if self.graph_kind == "x_vs_time":
            return build_x_vs_time_figure(self.result, self.graph_options, dpi=dpi)
        if self.graph_kind == "x_vs_depth":
            return build_x_vs_depth_figure(
                self.result,
                self.graph_options,
                obs_ro_tvd=self.obs_ro_tvd,
                obs_ro_val=self.obs_ro_val,
                obs_bht_tvd=self.obs_bht_tvd,
                obs_bht_temp=self.obs_bht_temp,
                result_no_sekiguchi=self.result_no_sekiguchi,
                dpi=dpi,
            )
        raise ValueError(f"Unknown graph kind: {self.graph_kind}")

    def apply_plot_style_inplace(self, new_style: FigureStyle) -> None:
        self.plot_style = apply_basin_style_inplace(
            self.canvas,
            self.aspect_preview,
            self.plot_style,
            new_style,
        )
        self._style_customized = True

    def choose_plot_style(self) -> None:
        updated = open_basin_style_dialog(
            self,
            self.plot_style,
            on_apply=self.apply_plot_style_inplace,
            default_style=default_basin_figure_style(*self._default_size_cm, dpi=300),
        )
        if updated is not None:
            self.apply_plot_style_inplace(updated)

    def redraw(self) -> None:
        fig = self.build_figure(dpi=108)
        apply_figure_style(fig, self.plot_style)
        w_in, h_in = fig.get_size_inches()
        self._default_size_cm = (round(w_in * 2.54, 1), round(h_in * 2.54, 1))
        if self._style_customized:
            w_cm, h_cm = self.plot_style.width_cm, self.plot_style.height_cm
        else:
            w_cm, h_cm = w_in * 2.54, h_in * 2.54
            self.plot_style.width_cm = round(w_cm, 1)
            self.plot_style.height_cm = round(h_cm, 1)
        reset_toolbar_dialogs(self.toolbar)
        self.canvas.figure.clear()
        self.canvas.figure = fig
        fig.set_canvas(self.canvas)
        self.current_figure = fig
        self.toolbar.update()
        self.aspect_preview.set_plot_size(w_cm, h_cm)
        self.canvas.draw_idle()
        self.status_label.setText(f"成果目录：{self.run_dir}（可拖动图框边缘调整纵横比，或点击「字体/样式…」实时调整坐标轴字体字号）")

    def export_figure(self, target_path: str | Path, dpi: int | None = None) -> Path:
        path = Path(target_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out_dpi = int(dpi or self.plot_style.dpi or 300)
        fig = self.canvas.figure if (self.current_figure is not None and self.canvas.figure.axes) else self.build_figure(dpi=out_dpi)
        old_dpi = fig.dpi
        old_size = tuple(fig.get_size_inches())
        try:
            w_cm = float(getattr(self.plot_style, "width_cm", 0) or 0)
            h_cm = float(getattr(self.plot_style, "height_cm", 0) or 0)
            if w_cm > 0 and h_cm > 0:
                fig.set_size_inches(w_cm / 2.54, h_cm / 2.54, forward=False)
            fig.savefig(path, dpi=out_dpi)
        finally:
            fig.set_size_inches(old_size[0], old_size[1], forward=False)
            fig.set_dpi(old_dpi)
            self.canvas.draw_idle()
        return path

    def choose_export_figure(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 1D 盆地模拟图件",
            str(self.run_dir / f"{self.graph_kind}.png"),
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
        )
        if not path:
            return
        try:
            saved = self.export_figure(path)
            self.status_label.setText(f"已导出图件：{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def export_data(self, target_path: str | Path) -> Path:
        return export_custom_graph_data(
            target_path,
            self.graph_kind,
            self.graph_options,
            self.result,
            obs_ro_tvd=self.obs_ro_tvd,
            obs_ro_val=self.obs_ro_val,
            obs_bht_tvd=self.obs_bht_tvd,
            obs_bht_temp=self.obs_bht_temp,
            result_no_sekiguchi=self.result_no_sekiguchi,
        )

    def choose_export_data(self) -> None:
        default_name = {
            "burial": "burial_history_data.xlsx",
            "x_vs_time": "x_vs_time_data.xlsx",
            "x_vs_depth": "x_vs_depth_data.xlsx",
        }.get(self.graph_kind, "basin_graph_data.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出当前图件数据",
            str(self.run_dir / default_name),
            "Excel 工作簿 (*.xlsx);;CSV 文件 (*.csv)",
        )
        if not path:
            return
        try:
            saved = self.export_data(path)
            self.status_label.setText(f"已导出图件数据：{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "导出数据失败", str(exc))
