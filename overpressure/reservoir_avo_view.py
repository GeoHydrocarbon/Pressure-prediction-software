"""Interactive 4-tab Reservoir & AVO Rock Physics Analysis Workbench.

Provides:
1. Fluid Substitution Comparison Log Panel (In-situ / Brine / Oil / Gas + CSV & WellLibrary export)
2. Rock Physics Template (RPT: Ip-Vp/Vs & LambdaRho-MuRho + 1D fluid separation KDE PDFs)
3. AVO Forward Modeling Diagnostics (Exact Zoeppritz Rpp(theta) + R0-G crossplot & Class I-IV)
4. Backus-upscaled Synthetic AVO Angle Gathers & Near/Mid/Far Angle Stacks
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import re
from typing import Any

import numpy as np
from PySide6.QtCore import QCoreApplication, QElapsedTimer, QObject, QRunnable, Qt, QThread, QThreadPool, QTimer, Signal
from shiboken6 import isValid
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

from .charts import FigureStyle, apply_typography, export_figure
from .flow_layout import FlowLayout
from .plot_settings import (
    UnifiedPlotToolbar,
    apply_style_to_canvas,
    copy_figure_to_clipboard,
    edit_figure_style,
    install_hover_cursor,
    register_plot_style_target,
    reset_toolbar_dialogs,
)
from .rock_physics.reservoir_avo import (
    SCENARIO_META,
    build_rpt_grid,
    compute_attribute_separation,
    compute_avo_analysis,
    compute_fluid_scenarios,
    compute_synthetic_gather,
    default_fluid_options,
    export_fluid_scenarios_csv,
)


def _compact_spin(low: float, high: float, value: float, step: float, decimals: int = 2, width: int = 78) -> QDoubleSpinBox:
    sb = QDoubleSpinBox()
    sb.setRange(low, high)
    sb.setDecimals(decimals)
    sb.setSingleStep(step)
    sb.setValue(value)
    sb.setFixedWidth(width)
    sb.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return sb


class _ComputeSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class _ComputeJob(QRunnable):
    def __init__(self, generation: int, fn):
        super().__init__()
        self.setAutoDelete(True)
        self.generation = generation
        self.fn = fn
        self.signals = _ComputeSignals()

    def run(self):
        try:
            out = self.fn()
        except Exception as exc:
            self.signals.failed.emit(self.generation, str(exc))
            return
        self.signals.finished.emit(self.generation, out)


class ReservoirAvoWorkbench(QWidget):
    """Reusable 4-tab Reservoir & AVO workbench usable both standalone and inside WellRockPhysicsResultView."""

    def __init__(self, owner=None, result: dict[str, Any] | None = None, result_path: Path | None = None, standalone: bool = False, live_provider=None):
        super().__init__()
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.owner = owner
        self.standalone = standalone
        self.live_provider = live_provider
        self.result: dict[str, Any] | None = None
        self.result_path: Path | None = Path(result_path).resolve() if result_path else None
        self.style = FigureStyle()
        self.fluid_result: dict[str, Any] | None = None
        self.rpt_result: dict[str, Any] | None = None
        self.avo_result: dict[str, Any] | None = None
        self.synth_result: dict[str, Any] | None = None
        self._busy = False
        self._last_live_id = None
        self._canvases: list[FigureCanvasQTAgg] = []
        self._init_compute_pipeline()

        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # Optional standalone data source bar (used in RockPhysicsPanel 3rd tab)
        if standalone:
            src_row = FlowLayout()
            src_row.addWidget(QLabel('分析数据源:'))
            self.source_combo = QComboBox()
            self.source_combo.setMinimumWidth(260)
            src_row.addWidget(self.source_combo)
            self.refresh_sources_btn = QPushButton('刷新列表')
            self.refresh_sources_btn.clicked.connect(self.refresh_available_sources)
            src_row.addWidget(self.refresh_sources_btn)
            self.load_source_btn = QPushButton('载入所选结果')
            self.load_source_btn.clicked.connect(self.load_selected_source)
            src_row.addWidget(self.load_source_btn)
            root.addLayout(src_row)

        # Shared Reservoir & Fluid control bar
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName('card')
        ctrl_box = QVBoxLayout(ctrl_frame)
        ctrl_box.setProperty('preserveMargins', True)
        ctrl_box.setContentsMargins(8, 6, 8, 6)
        ctrl_box.setSpacing(4)

        self.source_banner = QLabel('数据来源：尚未载入单井岩石物理建模结果。')
        self.source_banner.setWordWrap(True)
        self.source_banner.setStyleSheet('color: #334155; background: #f1f5f9; border-radius: 4px; padding: 4px 8px; font-size: 11px;')
        ctrl_box.addWidget(self.source_banner)

        # Hidden fluid-property controls (hosted inside the on-demand Fluid Properties dialog;
        # inherit from the calibrated modeling scheme unless explicitly overridden by the user).
        self._fluid_defaults = default_fluid_options(None)
        self._fluid_host = QWidget(self)
        self._fluid_host.hide()
        self.oil_den_spin = _compact_spin(0.55, 1.05, 0.82, 0.02, 2, 92)
        self.gas_grav_spin = _compact_spin(0.55, 1.50, 0.65, 0.05, 2, 92)
        self.sal_spin = _compact_spin(0.0, 300000.0, 50000.0, 5000.0, 0, 108)
        self.gor_spin = _compact_spin(0.0, 500.0, 0.0, 10.0, 1, 92)
        for sp in (self.oil_den_spin, self.gas_grav_spin, self.sal_spin, self.gor_spin):
            sp.setParent(self._fluid_host)
            sp.valueChanged.connect(self._on_fluid_prop_edited)

        row1 = FlowLayout()
        row1.addWidget(QLabel('目的层:'))
        self.formation_combo = QComboBox()
        self.formation_combo.setMinimumWidth(195)
        self.formation_combo.currentIndexChanged.connect(self._apply_formation_choice)
        row1.addWidget(self.formation_combo)
        row1.addWidget(QLabel('顶深(m):'))
        self.z_top_spin = _compact_spin(0.0, 20000.0, 1000.0, 10.0, 1, 82)
        self.z_top_spin.valueChanged.connect(lambda *_: self.schedule('fluid'))
        row1.addWidget(self.z_top_spin)
        row1.addWidget(QLabel('底深(m):'))
        self.z_base_spin = _compact_spin(0.0, 20000.0, 1200.0, 10.0, 1, 82)
        self.z_base_spin.valueChanged.connect(lambda *_: self.schedule('fluid'))
        row1.addWidget(self.z_base_spin)
        row1.addWidget(QLabel('Sw(油/气):'))
        self.sw_hc_spin = _compact_spin(0.0, 0.95, 0.20, 0.05, 2, 66)
        self.sw_hc_spin.setToolTip('油层/气层情景下的束缚水饱和度 Sw（其余 1-Sw 为油或气）')
        self.sw_hc_spin.valueChanged.connect(lambda *_: self.schedule('fluid'))
        row1.addWidget(self.sw_hc_spin)
        self.fluid_props_btn = QPushButton('流体物性（继承方案）…')
        self.fluid_props_btn.setToolTip('默认继承「测井岩石物理建模」方案中的油密度、气比重、矿化度与 GOR；点击可临时覆写')
        self.fluid_props_btn.clicked.connect(self.open_fluid_props_dialog)
        row1.addWidget(self.fluid_props_btn)
        self.run_btn = QPushButton('强制刷新')
        self.run_btn.setProperty('role', 'primary')
        self.run_btn.setToolTip('所有参数修改后会自动延迟刷新，也可点击此处立即强制重算全部 4 项图件')
        self.run_btn.clicked.connect(self.recompute_all)
        row1.addWidget(self.run_btn)
        self.cancel_btn = QPushButton('取消')
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_computation)
        row1.addWidget(self.cancel_btn)
        self.info_label = QLabel('请先完成单井岩石物理建模或载入已有建模成果。')
        self.info_label.setStyleSheet('color: #475569; font-size: 11px;')
        row1.addWidget(self.info_label)
        ctrl_box.addLayout(row1)
        root.addWidget(ctrl_frame)

        # 4 Sub-tabs
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_fluid_tab()
        self._build_rpt_tab()
        self._build_avo_tab()
        self._build_synth_tab()

        register_plot_style_target(self, '_apply_style_inplace')

        if result is not None:
            self.load_result(result, result_path)
        elif standalone:
            self.refresh_available_sources()

    # ------------------------------------------------------------------
    # Tab 1: Fluid Substitution Log Comparison
    # ------------------------------------------------------------------
    def _build_fluid_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        bar = FlowLayout()
        self.sc_checks: dict[str, QCheckBox] = {}
        for key, (label, _, _) in SCENARIO_META.items():
            cb = QCheckBox(label)
            cb.setChecked(True)
            cb.toggled.connect(self.draw_fluid_logs)
            self.sc_checks[key] = cb
            bar.addWidget(cb)
        self.show_obs_cb = QCheckBox('叠加实测曲线')
        self.show_obs_cb.setChecked(True)
        self.show_obs_cb.setToolTip('将导入的原始实测 Vp / Vs / 密度以浅灰点线叠加在道内，方便对比模型拟合度与流体替换幅度')
        self.show_obs_cb.toggled.connect(self.draw_fluid_logs)
        bar.addWidget(self.show_obs_cb)
        self.res_only_cb = QCheckBox('仅替换目的层')
        self.res_only_cb.setChecked(True)
        self.res_only_cb.setToolTip('勾选时仅在所选目的层 [顶深, 底深] 内做流体替换，围岩保持原位；取消则全井段替换')
        self.res_only_cb.toggled.connect(lambda *_: self.schedule('fluid'))
        bar.addWidget(self.res_only_cb)
        self.show_fm_cb = QCheckBox('显示地层分层')
        self.show_fm_cb.setChecked(True)
        self.show_fm_cb.toggled.connect(self.draw_fluid_logs)
        bar.addWidget(self.show_fm_cb)
        self.export_csv_btn = QPushButton('导出替换曲线 CSV…')
        self.export_csv_btn.clicked.connect(self.export_fluid_csv)
        bar.addWidget(self.export_csv_btn)
        self.attach_fluid_btn = QPushButton('保存替换曲线到井库…')
        self.attach_fluid_btn.clicked.connect(self.attach_fluid_curves_to_well)
        bar.addWidget(self.attach_fluid_btn)
        lay.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Vertical)
        plot_host = QWidget()
        pbox = QVBoxLayout(plot_host)
        pbox.setContentsMargins(0, 0, 0, 0)
        self.fluid_canvas = FigureCanvasQTAgg(Figure(figsize=(10.5, 5.6), layout='constrained'))
        self.fluid_toolbar = UnifiedPlotToolbar(self.fluid_canvas, self, on_style=self.edit_plot_style, on_copy=self.copy_current_plot, on_export=self.export_current_plot)
        pbox.addWidget(self.fluid_toolbar)
        pbox.addWidget(self.fluid_canvas, 1)
        install_hover_cursor(self.fluid_canvas)
        self._canvases.append(self.fluid_canvas)
        splitter.addWidget(plot_host)

        self.fluid_table = QTableWidget(0, 12)
        self.fluid_table.setHorizontalHeaderLabels([
            '情景', 'Vp (m/s)', 'ΔVp%', 'Vs (m/s)', 'ΔVs%', '密度 (g/cm³)',
            'Ip', 'ΔIp%', 'Vp/Vs', 'ΔVp/Vs%', 'λρ', 'Δλρ%',
        ])
        self.fluid_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.fluid_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.fluid_table.verticalHeader().setDefaultSectionSize(24)
        self.fluid_table.setMinimumHeight(80)
        self.fluid_table.setMaximumHeight(175)
        splitter.addWidget(self.fluid_table)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([480, 148])
        lay.addWidget(splitter, 1)
        self.tabs.addTab(tab, '1. 流体替换对比道')

    # ------------------------------------------------------------------
    # Tab 2: Rock Physics Template (RPT) & Fluid Sensitivity PDF
    # ------------------------------------------------------------------
    def _build_rpt_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        bar = FlowLayout()
        bar.addWidget(QLabel('图版:'))
        self.rpt_mode = QComboBox()
        self.rpt_mode.setMinimumWidth(195)
        self.rpt_mode.addItem('Ip vs Vp/Vs（标准 RPT）', 'ip_vpvs')
        self.rpt_mode.addItem('λρ vs μρ（Goodway 拉梅图版）', 'lame')
        self.rpt_mode.currentIndexChanged.connect(self.draw_rpt)
        bar.addWidget(self.rpt_mode)

        bar.addWidget(QLabel('模板烃类:'))
        self.rpt_hc = QComboBox()
        self.rpt_hc.setMinimumWidth(125)
        self.rpt_hc.addItem('天然气 (Gas)', 'gas')
        self.rpt_hc.addItem('原油 (Oil)', 'oil')
        self.rpt_hc.currentIndexChanged.connect(self._recompute_rpt_only)
        bar.addWidget(self.rpt_hc)

        bar.addWidget(QLabel('散点显示:'))
        self.rpt_scatter_mode = QComboBox()
        self.rpt_scatter_mode.setMinimumWidth(205)
        self.rpt_scatter_mode.addItem('流体情景对比（水 / 油 / 气）', 'scenarios')
        self.rpt_scatter_mode.addItem('原位井点（按深度着色）', 'depth')
        self.rpt_scatter_mode.addItem('原位井点（按孔隙度着色）', 'phi')
        self.rpt_scatter_mode.addItem('原位井点（按地层着色）', 'formation')
        self.rpt_scatter_mode.currentIndexChanged.connect(self.draw_rpt)
        bar.addWidget(self.rpt_scatter_mode)

        bar.addWidget(QLabel('PDF 敏感性属性:'))
        self.pdf_attr = QComboBox()
        self.pdf_attr.setMinimumWidth(125)
        for label, key in [('Vp/Vs', 'VPVS'), ('纵波阻抗 Ip', 'IP'), ('λρ', 'LAMBDA_RHO'), ('μρ', 'MU_RHO'), ('泊松比 σ', 'POISSON')]:
            self.pdf_attr.addItem(label, key)
        self.pdf_attr.currentIndexChanged.connect(self.draw_rpt)
        bar.addWidget(self.pdf_attr)

        self.rpt_mesh_cb = QCheckBox('显示 RPT 物理网格')
        self.rpt_mesh_cb.setChecked(True)
        self.rpt_mesh_cb.toggled.connect(self.draw_rpt)
        bar.addWidget(self.rpt_mesh_cb)

        self.rpt_zone_cb = QCheckBox('仅显示目的层井点')
        self.rpt_zone_cb.setChecked(True)
        self.rpt_zone_cb.toggled.connect(self.draw_rpt)
        bar.addWidget(self.rpt_zone_cb)
        lay.addLayout(bar)

        self.rpt_canvas = FigureCanvasQTAgg(Figure(figsize=(10.5, 5.4), layout='constrained'))
        self.rpt_toolbar = UnifiedPlotToolbar(self.rpt_canvas, self, on_style=self.edit_plot_style, on_copy=self.copy_current_plot, on_export=self.export_current_plot)
        lay.addWidget(self.rpt_toolbar)
        lay.addWidget(self.rpt_canvas, 1)
        install_hover_cursor(self.rpt_canvas)
        self._canvases.append(self.rpt_canvas)
        self.tabs.addTab(tab, '2. 岩石物理模板 (RPT)')

    # ------------------------------------------------------------------
    # Tab 3: AVO Forward Diagnostics (R(theta) + R0-G Crossplot)
    # ------------------------------------------------------------------
    def _build_avo_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        bar = FlowLayout()
        bar.addWidget(QLabel('反射界面:'))
        self.avo_interface = QComboBox()
        self.avo_interface.setMinimumWidth(215)
        self.avo_interface.addItem('储层顶界面（上覆盖层 → 储层）', 'top')
        self.avo_interface.addItem('储层底界面（储层 → 下伏底板）', 'base')
        self.avo_interface.currentIndexChanged.connect(self._recompute_avo_only)
        bar.addWidget(self.avo_interface)

        bar.addWidget(QLabel('围岩窗厚(m):'))
        self.cap_thick_spin = _compact_spin(5.0, 300.0, 30.0, 5.0, 0, 72)
        self.cap_thick_spin.valueChanged.connect(self._recompute_avo_only)
        bar.addWidget(self.cap_thick_spin)

        bar.addWidget(QLabel('最大入射角(°):'))
        self.avo_angle_spin = _compact_spin(20.0, 55.0, 45.0, 5.0, 0, 68)
        self.avo_angle_spin.valueChanged.connect(self._recompute_avo_only)
        bar.addWidget(self.avo_angle_spin)

        self.avo_bg_cb = QCheckBox('显示背景趋势线')
        self.avo_bg_cb.setChecked(True)
        self.avo_bg_cb.toggled.connect(self.draw_avo)
        bar.addWidget(self.avo_bg_cb)
        lay.addLayout(bar)

        splitter = QSplitter(Qt.Orientation.Vertical)
        plot_host = QWidget()
        pbox = QVBoxLayout(plot_host)
        pbox.setContentsMargins(0, 0, 0, 0)
        self.avo_canvas = FigureCanvasQTAgg(Figure(figsize=(10.5, 5.0), layout='constrained'))
        self.avo_toolbar = UnifiedPlotToolbar(self.avo_canvas, self, on_style=self.edit_plot_style, on_copy=self.copy_current_plot, on_export=self.export_current_plot)
        pbox.addWidget(self.avo_toolbar)
        pbox.addWidget(self.avo_canvas, 1)
        install_hover_cursor(self.avo_canvas)
        self._canvases.append(self.avo_canvas)
        splitter.addWidget(plot_host)

        self.avo_table = QTableWidget(0, 7)
        self.avo_table.setHorizontalHeaderLabels([
            '情景', '上层 Vp / Vs / ρ', '下层 Vp / Vs / ρ', '截距 R0', '梯度 G', '极性反转角', 'AVO 类别诊断',
        ])
        self.avo_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.avo_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.avo_table.verticalHeader().setDefaultSectionSize(24)
        self.avo_table.setMinimumHeight(80)
        self.avo_table.setMaximumHeight(175)
        splitter.addWidget(self.avo_table)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([480, 148])
        lay.addWidget(splitter, 1)
        self.tabs.addTab(tab, '3. AVO 正演诊断')

    # ------------------------------------------------------------------
    # Tab 4: Backus Upscaling + Synthetic AVO Angle Gathers
    # ------------------------------------------------------------------
    def _build_synth_tab(self):
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(4, 4, 4, 4)
        lay.setSpacing(4)

        bar = FlowLayout()
        bar.addWidget(QLabel('雷克子波主频(Hz):'))
        self.f0_spin = _compact_spin(10.0, 90.0, 30.0, 5.0, 0, 68)
        self.f0_spin.valueChanged.connect(self._recompute_synth_only)
        bar.addWidget(self.f0_spin)

        bar.addWidget(QLabel('相位(°):'))
        self.phase_spin = _compact_spin(-180.0, 180.0, 0.0, 15.0, 0, 68)
        self.phase_spin.valueChanged.connect(self._recompute_synth_only)
        bar.addWidget(self.phase_spin)

        bar.addWidget(QLabel('Backus 粗化窗(m):'))
        self.backus_spin = _compact_spin(0.0, 60.0, 10.0, 2.0, 1, 72)
        self.backus_spin.setToolTip('设为 0 表示不粗化（原始测井分辨率）；通常取地震主波长的 1/10（约 6~15 m）')
        self.backus_spin.valueChanged.connect(self._recompute_synth_only)
        bar.addWidget(self.backus_spin)

        bar.addWidget(QLabel('最大角度(°):'))
        self.synth_angle_spin = _compact_spin(20.0, 48.0, 40.0, 5.0, 0, 68)
        self.synth_angle_spin.valueChanged.connect(self._recompute_synth_only)
        bar.addWidget(self.synth_angle_spin)

        bar.addWidget(QLabel('显示:'))
        self.synth_display = QComboBox()
        self.synth_display.setMinimumWidth(155)
        self.synth_display.addItem('变密度 + 波形叠加', 'both')
        self.synth_display.addItem('变密度 (VD)', 'vd')
        self.synth_display.addItem('纯波形 (Wiggle)', 'wiggle')
        self.synth_display.currentIndexChanged.connect(self.draw_synth)
        bar.addWidget(self.synth_display)

        self.shared_scale_cb = QCheckBox('共享振幅标尺')
        self.shared_scale_cb.setChecked(True)
        self.shared_scale_cb.setToolTip('四个情景统一色标与振幅比例，方便直接对比亮点/暗点')
        self.shared_scale_cb.toggled.connect(self.draw_synth)
        bar.addWidget(self.shared_scale_cb)

        self.align_time_cb = QCheckBox('对齐时间(忽略下推)')
        self.align_time_cb.setChecked(False)
        self.align_time_cb.setToolTip('取消勾选时保留含气低速引起的时间下推 (Velocity Push-down)')
        self.align_time_cb.toggled.connect(self._recompute_synth_only)
        bar.addWidget(self.align_time_cb)
        lay.addLayout(bar)

        self.synth_canvas = FigureCanvasQTAgg(Figure(figsize=(11.0, 5.6), layout='constrained'))
        self.synth_toolbar = UnifiedPlotToolbar(self.synth_canvas, self, on_style=self.edit_plot_style, on_copy=self.copy_current_plot, on_export=self.export_current_plot)
        lay.addWidget(self.synth_toolbar)
        lay.addWidget(self.synth_canvas, 1)
        install_hover_cursor(self.synth_canvas)
        self._canvases.append(self.synth_canvas)
        self.tabs.addTab(tab, '4. 合成角道集对比')

    # ------------------------------------------------------------------
    # Data source management
    # ------------------------------------------------------------------
    def _well_formations(self) -> list[dict[str, Any]]:
        if self.owner is None or not self.result:
            return []
        well_name = str(self.result.get('well', ''))
        wells = getattr(getattr(self.owner, 'library', None), 'wells', []) or []
        rec = next((w for w in wells if w.get('name') == well_name), None)
        return list((rec or {}).get('formations') or [])

    def _rock_physics_output_dir(self) -> Path | None:
        """Same location the rock physics worker saves to: <project output_dir>/rock_physics."""
        proj = getattr(self.owner, 'project', None)
        if proj is None or not hasattr(proj, 'resolve'):
            return None
        settings = getattr(self.owner, 'settings', None) or getattr(proj, 'settings', None) or {}
        try:
            return Path(proj.resolve(settings.get('output_dir', 'outputs'))) / 'rock_physics'
        except Exception:
            return None

    def refresh_available_sources(self):
        if not hasattr(self, 'source_combo'):
            return
        current = self.source_combo.currentData()
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        self.source_combo.addItem('当前实时预览建模结果（自动同步）', ('live', None))
        # Discover saved well rock physics results in the project's output folder
        rp_dir = self._rock_physics_output_dir()
        if rp_dir is not None and rp_dir.is_dir():
            for rjson in sorted(rp_dir.glob('*/result.json'), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    meta = json.loads(rjson.read_text(encoding='utf-8'))
                except Exception:
                    continue
                if meta.get('kind') != 'well_log' or meta.get('preview') is not None or 'table' not in meta:
                    continue
                title = meta.get('title') or f"{meta.get('well', '')} · {meta.get('scheme_name', rjson.parent.name)}"
                self.source_combo.addItem(f'已保存: {title}', ('file', str(rjson.parent)))
        if current is not None:
            idx = self.source_combo.findData(current)
            if idx >= 0:
                self.source_combo.setCurrentIndex(idx)
        self.source_combo.blockSignals(False)

    def load_selected_source(self):
        if not hasattr(self, 'source_combo'):
            return
        data = self.source_combo.currentData()
        if not data:
            return
        kind, payload = data
        if kind == 'live':
            res = None
            if callable(self.live_provider):
                try:
                    res = self.live_provider()
                except Exception:
                    res = None
            if res is None:
                panel = getattr(self.owner, 'rock_physics', None)
                live = getattr(getattr(panel, 'workflow', None), 'live', None)
                res = getattr(getattr(live, 'result', None), 'result', None)
            if not res:
                self.info_label.setText('当前实时预览尚未产出建模结果，请先在「测井岩石物理建模」中选井并生成预览，或载入已保存成果。')
                return
            self._last_live_id = id(res)
            self.load_result(deepcopy(res), None)
        elif kind == 'file' and payload:
            p = Path(payload)
            rjson = p / 'result.json'
            if not rjson.is_file():
                QMessageBox.warning(self, '载入失败', f'未找到结果文件：{rjson}')
                return
            res = json.loads(rjson.read_text(encoding='utf-8'))
            self.load_result(res, p)

    def sync_if_live_updated(self):
        if not hasattr(self, 'source_combo'):
            return
        data = self.source_combo.currentData()
        if not data or data[0] != 'live':
            return
        res = self.live_provider() if callable(self.live_provider) else None
        if res is not None and (self.result is None or id(res) != self._last_live_id):
            self._last_live_id = id(res)
            self.load_result(deepcopy(res), None)

    def load_result(self, result: dict[str, Any], result_path: Path | None = None):
        self.result = result
        self.result_path = Path(result_path).resolve() if result_path else None
        scheme = (result.get('parameters') or {}).get('adopted_scheme') or result.get('scheme') or {}
        opts = default_fluid_options(scheme)

        # Populate fluid spinboxes from calibrated scheme (inherited baseline)
        self._fluid_defaults = dict(opts)
        self._busy = True
        try:
            self.oil_den_spin.setValue(float(opts['oil_density']))
            self.gas_grav_spin.setValue(float(opts['gas_gravity']))
            self.sal_spin.setValue(float(opts['salinity_ppm']))
            self.gor_spin.setValue(float(opts['gor']))
            self._update_fluid_override_badge()

            # Extract depth bounds and formations
            tbl = result.get('table') or {}
            cols = tbl.get('columns') or []
            rows = tbl.get('rows') or []
            z_lo, z_hi = 0.0, 1000.0
            if 'Depth' in cols and rows:
                zi = cols.index('Depth')
                zs = np.array([r[zi] for r in rows], dtype=float)
                zs = zs[np.isfinite(zs)]
                if len(zs):
                    z_lo, z_hi = float(zs.min()), float(zs.max())
            span = max(z_hi - z_lo, 10.0)
            # Default target zone: middle 40% of modeled interval (so upper caprock exists for AVO!)
            def_top = z_lo + 0.30 * span
            def_base = z_lo + 0.70 * span

            self.formation_combo.blockSignals(True)
            self.formation_combo.clear()
            self.formation_combo.addItem(f'自定义 / 中部靶区 ({def_top:.1f} ~ {def_base:.1f} m)', (def_top, def_base))
            self.formation_combo.addItem(f'全建模井段 ({z_lo:.1f} ~ {z_hi:.1f} m)', (z_lo, z_hi))
            fms = self._well_formations()
            chosen_idx = 0
            for fm in fms:
                a = max(float(fm['top_m']), z_lo)
                b = min(float(fm['base_m']), z_hi)
                if b > a:
                    self.formation_combo.addItem(f"{fm['name']} ({a:g} ~ {b:g} m)", (a, b))
                    if chosen_idx == 0 and a > z_lo + 5.0:
                        chosen_idx = self.formation_combo.count() - 1
            self.formation_combo.setCurrentIndex(chosen_idx)
            self.formation_combo.blockSignals(False)
            bounds = self.formation_combo.currentData() or (def_top, def_base)
            self.z_top_spin.setValue(float(bounds[0]))
            self.z_base_spin.setValue(float(bounds[1]))
        finally:
            self._busy = False

        self._update_source_banner()
        row_count = len((result.get('table') or {}).get('rows') or [])
        if row_count <= 2000:
            self._recompute_sync()
        else:
            self.schedule(*self.ALL_STAGES, immediate=True)

    def _update_source_banner(self):
        if not self.result:
            self.source_banner.setText('数据来源：尚未载入单井岩石物理建模结果。')
            self.source_banner.setStyleSheet('color: #334155; background: #f1f5f9; border-radius: 4px; padding: 4px 8px; font-size: 11px;')
            return
        well = self.result.get('well', '未知井')
        scheme_name = self.result.get('scheme_name') or self._active_scheme().get('name', '未命名方案')
        is_preview = self.result.get('preview') is not None or self.result_path is None
        src_tag = '实时预览（未保存）' if is_preview else '已保存成果'
        m_all = (self.result.get('metrics') or {}).get('all') or {}
        metric_parts = []
        poor_fit = False
        if 'vp' in m_all:
            rmse = float(m_all['vp'].get('rmse', 0.0))
            metric_parts.append(f'Vp RMSE={rmse:.0f} m/s')
            if rmse > 250.0:
                poor_fit = True
        if 'vs' in m_all:
            rmse = float(m_all['vs'].get('rmse', 0.0))
            metric_parts.append(f'Vs RMSE={rmse:.0f} m/s')
            if rmse > 200.0:
                poor_fit = True
        if 'rho' in m_all:
            rmse = float(m_all['rho'].get('rmse', 0.0))
            metric_parts.append(f'ρ RMSE={rmse:.3f} g/cm³')
            if rmse > 0.12:
                poor_fit = True
        unit_warnings = [str(w) for w in (self.result.get('warnings') or []) if str(w).startswith('单位检查：')]
        fit_txt = ' · '.join(metric_parts) if metric_parts else '无实测曲线对比'
        text = f'数据源：井「{well}」 · 方案「{scheme_name}」 · {src_tag} ｜ 拟合质量：{fit_txt}'
        if unit_warnings:
            text += f' ｜ ⚠ {unit_warnings[0]}'
            self.source_banner.setStyleSheet('color: #92400e; background: #fef3c7; border: 1px solid #f59e0b; border-radius: 4px; padding: 4px 8px; font-size: 11px; font-weight: 600;')
        elif poor_fit:
            text += ' ｜ ⚠ 模型拟合误差偏大，建议先回到「测井岩石物理建模」完成标定后再解读流体与 AVO 结果'
            self.source_banner.setStyleSheet('color: #92400e; background: #fffbeb; border: 1px solid #fbbf24; border-radius: 4px; padding: 4px 8px; font-size: 11px;')
        else:
            self.source_banner.setStyleSheet('color: #1e3a5f; background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 4px; padding: 4px 8px; font-size: 11px;')
        self.source_banner.setText(text)

    def _apply_formation_choice(self, *_):
        if self._busy:
            return
        bounds = self.formation_combo.currentData()
        if bounds is None:
            return
        self._busy = True
        try:
            self.z_top_spin.setValue(float(bounds[0]))
            self.z_base_spin.setValue(float(bounds[1]))
        finally:
            self._busy = False
        self.schedule('fluid')

    def fluid_props_overridden(self) -> bool:
        d = self._fluid_defaults
        return any(
            abs(val - float(d[key])) > tol
            for key, val, tol in (
                ('oil_density', float(self.oil_den_spin.value()), 1e-4),
                ('gas_gravity', float(self.gas_grav_spin.value()), 1e-4),
                ('salinity_ppm', float(self.sal_spin.value()), 1.0),
                ('gor', float(self.gor_spin.value()), 1e-3),
            )
        )

    def _update_fluid_override_badge(self):
        if not hasattr(self, 'fluid_props_btn'):
            return
        if self.fluid_props_overridden():
            self.fluid_props_btn.setText('流体物性（已覆盖）…')
            self.fluid_props_btn.setStyleSheet('color: #92400e; background: #fffbeb; border: 1px solid #f59e0b;')
        else:
            self.fluid_props_btn.setText('流体物性（继承方案）…')
            self.fluid_props_btn.setStyleSheet('')

    def _on_fluid_prop_edited(self, *_):
        self._update_fluid_override_badge()
        self.schedule('fluid')

    def reset_fluid_props_to_scheme(self):
        d = self._fluid_defaults
        self._busy = True
        try:
            self.oil_den_spin.setValue(float(d['oil_density']))
            self.gas_grav_spin.setValue(float(d['gas_gravity']))
            self.sal_spin.setValue(float(d['salinity_ppm']))
            self.gor_spin.setValue(float(d['gor']))
        finally:
            self._busy = False
        self._update_fluid_override_badge()
        self.schedule('fluid')

    def open_fluid_props_dialog(self):
        from PySide6.QtWidgets import QFormLayout
        dlg = QDialog(self)
        dlg.setWindowTitle('流体物性参数（默认继承岩石物理建模方案）')
        dlg.resize(400, 250)
        lay = QVBoxLayout(dlg)
        note = QLabel('以下参数默认继承当前建模方案；在此修改仅作用于本次储层与 AVO 分析，不改动原建模方案。')
        note.setWordWrap(True)
        note.setStyleSheet('color: #475569; font-size: 11px;')
        lay.addWidget(note)
        form = QFormLayout()
        fields = [
            ('原油参考密度 (g/cm³)', self.oil_den_spin),
            ('天然气相对比重', self.gas_grav_spin),
            ('地层水矿化度 (ppm)', self.sal_spin),
            ('气油比 GOR (L/L)', self.gor_spin),
        ]
        for label, widget in fields:
            widget.setParent(dlg)
            widget.show()
            form.addRow(label, widget)
        lay.addLayout(form)
        row = QHBoxLayout()
        reset_btn = QPushButton('恢复继承建模方案')
        reset_btn.clicked.connect(self.reset_fluid_props_to_scheme)
        row.addWidget(reset_btn)
        row.addStretch()
        close_btn = QPushButton('完成')
        close_btn.clicked.connect(dlg.accept)
        row.addWidget(close_btn)
        lay.addLayout(row)
        try:
            dlg.exec()
        finally:
            for _, widget in fields:
                widget.setParent(self._fluid_host)
                widget.hide()
            dlg.deleteLater()

    def _current_fluid_opts(self) -> dict[str, float]:
        sw_hc = float(self.sw_hc_spin.value())
        return {
            'salinity_ppm': float(self.sal_spin.value()),
            'oil_density': float(self.oil_den_spin.value()),
            'gas_gravity': float(self.gas_grav_spin.value()),
            'gor': float(self.gor_spin.value()),
            'sw_oil': sw_hc,
            'sw_gas': sw_hc,
        }

    def _active_scheme(self) -> dict[str, Any]:
        if not self.result:
            return {}
        return (self.result.get('parameters') or {}).get('adopted_scheme') or self.result.get('scheme') or {}

    # ------------------------------------------------------------------
    # Computation dispatch: debounced & run on a background thread pool.
    # Every control change schedules only the stages it affects; stale jobs
    # are discarded automatically and users can cancel at any time.
    # ------------------------------------------------------------------
    ALL_STAGES = frozenset({'fluid', 'rpt', 'avo', 'synth'})

    def _init_compute_pipeline(self):
        self._pending_stages: set[str] = set()
        self._generation = 0
        self._job_running = False
        self._jobs: set = set()
        self._debounce = QTimer(self)
        self._debounce.setSingleShot(True)
        self._debounce.setInterval(350)
        self._debounce.timeout.connect(self._launch_job)

    def closeEvent(self, event):
        self.cancel_computation(quiet=True)
        super().closeEvent(event)

    def schedule(self, *stages: str, immediate: bool = False):
        if self._busy or self.result is None:
            return
        self._pending_stages |= set(stages) or set(self.ALL_STAGES)
        if immediate:
            self._debounce.stop()
            self._launch_job()
        else:
            self._debounce.start()

    def cancel_computation(self, *, quiet: bool = False):
        self._debounce.stop()
        self._pending_stages.clear()
        self._generation += 1
        self._job_running = False
        if hasattr(self, 'cancel_btn'):
            self.cancel_btn.setEnabled(False)
        if not quiet and hasattr(self, 'info_label'):
            self.info_label.setText('已取消本次储层 / AVO 后台计算。')

    def recompute_all(self, *_):
        """Force immediate recomputation of all 4 stages."""
        self.schedule(*self.ALL_STAGES, immediate=True)

    def _recompute_sync(self):
        """Fast synchronous path used on initial load of small well tables."""
        if self.result is None:
            return
        self._debounce.stop()
        self._pending_stages.clear()
        self._generation += 1
        try:
            out = self._run_stages(self.result, None, set(self.ALL_STAGES), self._snapshot_params())
            self._apply_stage_output(out)
        except Exception as exc:
            self.info_label.setText(f'储层/AVO 计算提示：{exc}')

    def _recompute_rpt_only(self, *_, draw: bool = True):
        self.schedule('rpt')

    def _recompute_avo_only(self, *_, draw: bool = True):
        self.schedule('avo')

    def _recompute_synth_only(self, *_, draw: bool = True):
        self.schedule('synth')

    def is_computing(self) -> bool:
        return self._job_running or self._debounce.isActive() or bool(self._pending_stages)

    def wait_until_idle(self, timeout_ms: int = 60000) -> bool:
        """Process events until all scheduled background computations finish."""
        timer = QElapsedTimer()
        timer.start()
        while self.is_computing() and timer.elapsed() < timeout_ms:
            if self._debounce.isActive() and not self._job_running:
                self._debounce.stop()
                self._launch_job()
            QCoreApplication.processEvents()
            QThread.msleep(5)
        QCoreApplication.processEvents()
        return not self.is_computing()

    def _snapshot_params(self) -> dict[str, Any]:
        return dict(
            scheme=deepcopy(self._active_scheme()),
            fluid_opts=self._current_fluid_opts(),
            z_top=float(self.z_top_spin.value()),
            z_base=float(self.z_base_spin.value()),
            reservoir_only=self.res_only_cb.isChecked(),
            hc_fluid=self.rpt_hc.currentData() or 'gas',
            interface=self.avo_interface.currentData() or 'top',
            cap_thickness_m=float(self.cap_thick_spin.value()),
            max_angle=float(self.avo_angle_spin.value()),
            f0_hz=float(self.f0_spin.value()),
            phase_deg=float(self.phase_spin.value()),
            backus_window_m=float(self.backus_spin.value()),
            synth_max_angle=float(self.synth_angle_spin.value()),
            align_time=self.align_time_cb.isChecked(),
        )

    @staticmethod
    def _run_stages(result, cached_fluid, stages: set[str], p: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        fluid = cached_fluid
        if 'fluid' in stages or fluid is None:
            fluid = compute_fluid_scenarios(
                result, p['scheme'], fluid_opts=p['fluid_opts'],
                z_top=p['z_top'], z_base=p['z_base'], reservoir_only=p['reservoir_only'],
            )
            stages = set(stages) | {'fluid', 'rpt', 'avo', 'synth'}
        out['fluid'] = fluid
        if 'rpt' in stages:
            mask = fluid['in_zone']
            t_arr, p_arr = fluid['temperature'], fluid['pressure']
            t_med = float(np.nanmedian(t_arr[mask])) if mask.any() and np.isfinite(t_arr[mask]).any() else 80.0
            p_med = float(np.nanmedian(p_arr[mask])) if mask.any() and np.isfinite(p_arr[mask]).any() else 30.0
            out['rpt'] = build_rpt_grid(
                p['scheme'], temperature=t_med, pressure=p_med,
                fluid_opts=p['fluid_opts'], hc_fluid=p['hc_fluid'],
            )
        if 'avo' in stages:
            out['avo'] = compute_avo_analysis(
                fluid, interface=p['interface'],
                cap_thickness_m=p['cap_thickness_m'], max_angle=p['max_angle'],
            )
        if 'synth' in stages:
            try:
                out['synth'] = compute_synthetic_gather(
                    fluid, f0_hz=p['f0_hz'], phase_deg=p['phase_deg'],
                    backus_window_m=p['backus_window_m'],
                    max_angle=p['synth_max_angle'], align_time=p['align_time'],
                )
            except Exception as exc:
                out['synth'] = None
                out['synth_error'] = str(exc)
        out['stages'] = stages
        return out

    def _launch_job(self):
        if self.result is None or not self._pending_stages:
            return
        if self._job_running:
            return
        stages = set(self._pending_stages)
        self._pending_stages.clear()
        self._generation += 1
        generation = self._generation
        params = self._snapshot_params()
        result = self.result
        cached = None if 'fluid' in stages else self.fluid_result
        self._job_running = True
        if hasattr(self, 'cancel_btn'):
            self.cancel_btn.setEnabled(True)
        self.info_label.setText('后台计算储层 / AVO 图件中…')
        job = _ComputeJob(generation, lambda: self._run_stages(result, cached, stages, params))
        job.signals.finished.connect(self._on_job_finished)
        job.signals.failed.connect(self._on_job_failed)
        self._jobs.add(job.signals)
        QThreadPool.globalInstance().start(job)

    def _job_done(self, signals_obj):
        self._jobs.discard(signals_obj)
        if not isValid(self):
            return
        self._job_running = False
        if hasattr(self, 'cancel_btn'):
            self.cancel_btn.setEnabled(False)
        if self._pending_stages:
            self._launch_job()

    def _on_job_failed(self, generation: int, message: str):
        sender = self.sender()
        if isValid(self) and generation == self._generation:
            self.info_label.setText(f'储层/AVO 计算提示：{message}')
        self._job_done(sender)

    def _on_job_finished(self, generation: int, out: dict[str, Any]):
        sender = self.sender()
        if not isValid(self):
            self._jobs.discard(sender)
            return
        if generation != self._generation or self._pending_stages:
            self._job_done(sender)
            return
        self._apply_stage_output(out)
        self._job_done(sender)

    def _apply_stage_output(self, out: dict[str, Any]):
        stages = out['stages']
        self.fluid_result = out['fluid']
        if 'rpt' in out:
            self.rpt_result = out['rpt']
        if 'avo' in out:
            self.avo_result = out['avo']
        if 'synth' in out:
            self.synth_result = out['synth']
        if 'fluid' in stages:
            self.draw_fluid_logs()
        if 'rpt' in stages:
            self.draw_rpt()
        if 'avo' in stages:
            self.draw_avo()
        if 'synth' in stages:
            self.draw_synth()
        well = (self.result or {}).get('well', '当前井')
        fr = self.fluid_result
        text = f'已更新 [{well}] 目的层 {fr["z_top"]:.1f} ~ {fr["z_base"]:.1f} m（{int(fr["in_zone"].sum())} 采样点）。'
        if out.get('synth_error'):
            text += f' 合成角道集提示：{out["synth_error"]}'
        self.info_label.setText(text)

    # ------------------------------------------------------------------
    # Drawing routines (all unified with apply_typography + reset_toolbar_dialogs)
    # ------------------------------------------------------------------
    def draw_fluid_logs(self, *_):
        reset_toolbar_dialogs(self.fluid_toolbar)
        fig = self.fluid_canvas.figure
        fig.clear()
        if self.fluid_result is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, '请先完成测井岩石物理建模或载入建模结果', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            apply_typography(fig, self.style)
            self.fluid_canvas.draw_idle()
            return

        fr = self.fluid_result
        z = fr['depth']
        z_top, z_base = fr['z_top'], fr['z_base']
        active_keys = [k for k, cb in self.sc_checks.items() if cb.isChecked()]
        if not active_keys:
            active_keys = ['insitu']

        axes = fig.subplots(1, 5, sharey=True)
        # Track 1: Porosity on auto-scaled bottom axis + In-situ Sw on twin top axis (0~1)
        ax0 = axes[0]
        phi_arr = fr['phi']
        phi_fin = phi_arr[np.isfinite(phi_arr)]
        phi_max = max(0.05, float(np.nanmax(phi_fin)) * 1.25) if len(phi_fin) else 0.40
        phi_max = min(1.0, phi_max)
        l_phi = ax0.plot(phi_arr, z, color='#0f766e', lw=1.4, label='孔隙度 φ (底轴)')
        ax0.set_xlim(0.0, phi_max)
        ax0.set_xlabel('孔隙度 φ (v/v)', color='#0f766e')
        ax0.tick_params(axis='x', colors='#0f766e')
        ax0.set_ylabel('深度 (m)')
        ax0_top = ax0.twiny()
        l_sw = ax0_top.plot(fr['sw'], z, color='#0284c7', lw=1.0, ls='--', label='原位 Sw (顶轴)')
        ax0_top.set_xlim(0.0, 1.0)
        ax0_top.set_xlabel('原位 Sw (v/v)', color='#0284c7', fontsize=8.5)
        ax0_top.tick_params(axis='x', colors='#0284c7', labelsize=8)
        lines = l_phi + l_sw
        ax0.legend(lines, [l.get_label() for l in lines], loc='upper right', fontsize=7.5, framealpha=0.85)

        measured = fr.get('measured') or {}
        show_obs = getattr(self, 'show_obs_cb', None) is not None and self.show_obs_cb.isChecked()
        track_specs = [
            (axes[1], 'VP', 'Vp (m/s)', '纵波速度 Vp'),
            (axes[2], 'VS', 'Vs (m/s)', '横波速度 Vs'),
            (axes[3], 'DEN', '密度 (g/cm³)', '体积密度 ρ'),
            (axes[4], 'VPVS', 'Vp / Vs', '纵横波速比 Vp/Vs'),
        ]
        for ax, attr, xlabel, title in track_specs:
            if show_obs and attr in measured and np.isfinite(measured[attr]).any():
                ax.plot(measured[attr], z, color='#64748b', lw=1.1, ls=':', alpha=0.85, label='实测曲线 (导入)')
            for key in active_keys:
                label, color, ls = SCENARIO_META[key]
                lw = 1.5 if key == 'gas' else 1.2
                if key == 'insitu':
                    ls = '--'
                ax.plot(fr['scenarios'][key][attr], z, color=color, lw=lw, ls=ls, label=label)
            ax.set_xlabel(xlabel)
            ax.set_title(title)

        axes[1].legend(loc='upper right', fontsize=8, framealpha=0.85)

        # Target reservoir shading + formation markers
        fms = self._well_formations() if self.show_fm_cb.isChecked() else []
        z_lo, z_hi = float(np.nanmin(z)), float(np.nanmax(z))
        for i, ax in enumerate(axes):
            ax.axhspan(z_top, z_base, color='#fef3c7', alpha=0.45, zorder=0)
            ax.axhline(z_top, color='#d97706', lw=0.9, ls=':')
            ax.axhline(z_base, color='#d97706', lw=0.9, ls=':')
            ax.grid(alpha=0.22)
            for fm in fms:
                t_m = float(fm['top_m'])
                if z_lo <= t_m <= z_hi:
                    ax.axhline(t_m, color='#64748b', lw=0.7, ls='-.', alpha=0.7)
                    if i == 0:
                        ax.text(0.03, t_m, f" {fm['name']}", va='bottom', ha='left', fontsize=8, color='#334155',
                                bbox=dict(facecolor='white', alpha=0.65, edgecolor='none', pad=1))
        axes[0].invert_yaxis()
        apply_typography(fig, self.style)
        self.fluid_canvas.draw_idle()

        # Populate summary table
        summary = fr['zone_summary']
        keys = [k for k in ('insitu', 'brine', 'oil', 'gas') if summary.get(k)]
        self.fluid_table.setRowCount(len(keys))
        for r, k in enumerate(keys):
            s = summary[k]
            vals = [
                SCENARIO_META[k][0],
                f"{s['VP']:.1f}", f"{s['dVP_pct']:+.2f}%",
                f"{s['VS']:.1f}", f"{s['dVS_pct']:+.2f}%",
                f"{s['DEN']:.3f}",
                f"{s['IP']:.0f}", f"{s['dIP_pct']:+.2f}%",
                f"{s['VPVS']:.3f}", f"{s['dVPVS_pct']:+.2f}%",
                f"{s['LAMBDA_RHO']:.2f}", f"{s['dLAMBDA_RHO_pct']:+.2f}%",
            ]
            for c, text in enumerate(vals):
                self.fluid_table.setItem(r, c, QTableWidgetItem(text))

    def draw_rpt(self, *_):
        reset_toolbar_dialogs(self.rpt_toolbar)
        fig = self.rpt_canvas.figure
        fig.clear()
        if self.fluid_result is None or self.rpt_result is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, '请先计算储层情景以生成岩石物理模板 (RPT)', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            apply_typography(fig, self.style)
            self.rpt_canvas.draw_idle()
            return

        fr = self.fluid_result
        rpt = self.rpt_result
        mode = self.rpt_mode.currentData() or 'ip_vpvs'
        x_key, y_key = ('IP', 'VPVS') if mode == 'ip_vpvs' else ('LAMBDA_RHO', 'MU_RHO')
        x_lbl, y_lbl = ('纵波阻抗 Ip (g/cm³·m/s)', '纵横波速比 Vp / Vs') if mode == 'ip_vpvs' else ('λρ (GPa·g/cm³)', 'μρ (GPa·g/cm³)')

        gs = GridSpec(1, 2, width_ratios=[1.85, 1.0], figure=fig)
        ax = fig.add_subplot(gs[0, 0])
        ax_pdf = fig.add_subplot(gs[0, 1])

        # 1) RPT physical mesh overlay
        if self.rpt_mesh_cb.isChecked():
            sb = rpt['sand_brine']
            sh = rpt['shale_brine']
            shc = rpt['sand_hc']
            hc_cn = '含气' if rpt['hc_fluid'] == 'gas' else '含油'
            ax.plot(sb[x_key], sb[y_key], color='#1d4ed8', lw=2.0, label=f'饱水砂岩趋势 ({rpt["stiff_name"]}主导)')
            ax.plot(sh[x_key], sh[y_key], color='#475569', lw=1.8, ls='--', label=f'泥岩压实趋势 ({rpt["clay_name"]}主导)')
            ax.plot(shc[x_key], shc[y_key], color='#dc2626', lw=2.0, ls='-', label=f'{hc_cn}砂岩趋势 (Sw={rpt["sw_hc"]:.2f})')
            for iso in rpt['iso_phi_lines']:
                valid = np.isfinite(iso[x_key]) & np.isfinite(iso[y_key])
                if valid.sum() >= 2:
                    ax.plot(iso[x_key][valid], iso[y_key][valid], color='#94a3b8', lw=0.95, ls=':')
                    ax.text(iso[x_key][valid][0], iso[y_key][valid][0], f" {iso['label']}", fontsize=8, color='#334155', va='center')

        # 2) Scatter points
        mask = fr['in_zone'] if self.rpt_zone_cb.isChecked() else np.ones(len(fr['depth']), dtype=bool)
        if not mask.any():
            mask = np.ones(len(fr['depth']), dtype=bool)
        smode = self.rpt_scatter_mode.currentData() or 'scenarios'
        if smode == 'scenarios':
            for key in ('brine', 'oil', 'gas'):
                label, color, _ = SCENARIO_META[key]
                xv = fr['scenarios'][key][x_key][mask]
                yv = fr['scenarios'][key][y_key][mask]
                v = np.isfinite(xv) & np.isfinite(yv)
                if v.any():
                    ax.scatter(xv[v], yv[v], s=18, alpha=0.58, color=color, edgecolors='none', label=f'井点-{label}')
        elif smode == 'formation':
            xv = fr['scenarios']['insitu'][x_key][mask]
            yv = fr['scenarios']['insitu'][y_key][mask]
            zv = fr['depth'][mask]
            fms = self._well_formations()
            plotted = np.zeros(len(zv), dtype=bool)
            palette = ['#2563eb', '#16a34a', '#d97706', '#9333ea', '#0891b2', '#e11d48']
            for idx, fm in enumerate(fms):
                m_fm = (zv >= float(fm['top_m'])) & (zv <= float(fm['base_m'])) & np.isfinite(xv) & np.isfinite(yv)
                if m_fm.any():
                    ax.scatter(xv[m_fm], yv[m_fm], s=18, alpha=0.72, color=palette[idx % len(palette)], label=fm['name'])
                    plotted |= m_fm
            rest = (~plotted) & np.isfinite(xv) & np.isfinite(yv)
            if rest.any():
                ax.scatter(xv[rest], yv[rest], s=14, alpha=0.5, color='#64748b', label='其他层段')
        else:
            xv = fr['scenarios']['insitu'][x_key][mask]
            yv = fr['scenarios']['insitu'][y_key][mask]
            cv = fr['depth'][mask] if smode == 'depth' else fr['phi'][mask]
            clbl = '深度 (m)' if smode == 'depth' else '孔隙度 φ'
            v = np.isfinite(xv) & np.isfinite(yv) & np.isfinite(cv)
            if v.any():
                sc = ax.scatter(xv[v], yv[v], c=cv[v], cmap='viridis', s=18, alpha=0.75)
                fig.colorbar(sc, ax=ax, label=clbl)

        ax.set_xlabel(x_lbl)
        ax.set_ylabel(y_lbl)
        ax.set_title('岩石物理模板 (RPT)' if mode == 'ip_vpvs' else '拉梅参数交会图 (Goodway)')
        ax.grid(alpha=0.22)
        ax.legend(loc='best', fontsize=8, framealpha=0.85)

        # 3) Right subplot: 1D fluid separation PDF (KDE)
        attr = self.pdf_attr.currentData() or 'VPVS'
        sep = compute_attribute_separation(fr, attr=attr)
        grid = sep['grid']
        if len(grid) and sep['pdfs']:
            for key in ('brine', 'oil', 'gas'):
                if key in sep['pdfs']:
                    label, color, _ = SCENARIO_META[key]
                    y_pdf = sep['pdfs'][key]
                    ax_pdf.plot(grid, y_pdf, color=color, lw=1.8, label=label)
                    ax_pdf.fill_between(grid, 0.0, y_pdf, color=color, alpha=0.18)
            sep_bg = sep['separation_brine_gas']
            sep_bo = sep['separation_brine_oil']
            badge = f'水-气分离度: {sep_bg:.1f}%\n水-油分离度: {sep_bo:.1f}%' if np.isfinite(sep_bg) else ''
            if badge:
                ax_pdf.text(0.97, 0.96, badge, transform=ax_pdf.transAxes, ha='right', va='top', fontsize=9,
                            bbox=dict(facecolor='#f8fafc', edgecolor='#cbd5e1', boxstyle='round,pad=0.35'))
            ax_pdf.set_xlabel(self.pdf_attr.currentText())
            ax_pdf.set_ylabel('概率密度 (PDF)')
            ax_pdf.set_title(f'流体敏感性分布 ({self.pdf_attr.currentText()})')
            ax_pdf.grid(alpha=0.22)
            ax_pdf.legend(loc='upper left', fontsize=8, framealpha=0.85)
        else:
            ax_pdf.text(0.5, 0.5, '有效样本不足', ha='center', va='center', transform=ax_pdf.transAxes)

        apply_typography(fig, self.style)
        self.rpt_canvas.draw_idle()

    def draw_avo(self, *_):
        reset_toolbar_dialogs(self.avo_toolbar)
        fig = self.avo_canvas.figure
        fig.clear()
        if self.avo_result is None or not self.avo_result.get('curves'):
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, '请先载入建模结果以执行 AVO 正演诊断', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            apply_typography(fig, self.style)
            self.avo_canvas.draw_idle()
            return

        ar = self.avo_result
        angles = ar['angles']
        curves = ar['curves']
        iface_title = '储层顶界面 (盖层 → 储层)' if ar['interface'] == 'top' else '储层底界面 (储层 → 底板)'

        ax1, ax2 = fig.subplots(1, 2)

        # Left: Exact Zoeppritz Rpp(theta)
        ax1.axhline(0.0, color='#334155', lw=0.9, ls='-')
        for key in ('insitu', 'brine', 'oil', 'gas'):
            if key not in curves:
                continue
            c = curves[key]
            label, color, ls = SCENARIO_META[key]
            if key == 'insitu':
                ls = '--'
            ax1.plot(angles, c['rpp'], color=color, lw=2.0 if key == 'gas' else 1.5, ls=ls, label=f"{label} (R0={c['r0']:+.3f})")
            if np.isfinite(c['reversal_angle']):
                ax1.scatter([c['reversal_angle']], [0.0], color=color, marker='x', s=55, zorder=5)
        ax1.set_xlabel('入射角 θ (°)')
        ax1.set_ylabel('PP 反射系数 Rpp(θ)')
        ax1.set_title(f'精确 Zoeppritz AVO 曲线 · {iface_title}')
        ax1.grid(alpha=0.25)
        ax1.legend(loc='best', fontsize=8.5, framealpha=0.88)

        # Right: R0 - G Intercept-Gradient crossplot with Class I-IV & Fluid arrows
        r0s = [curves[k]['r0'] for k in curves]
        gs = [curves[k]['gradient'] for k in curves]
        max_r = max(0.12, max(abs(x) for x in r0s) * 1.45)
        max_g = max(0.25, max(abs(x) for x in gs) * 1.45)

        ax2.axhline(0.0, color='#475569', lw=0.9)
        ax2.axvline(0.0, color='#475569', lw=0.9)
        # Quadrant class labels
        ax2.text(0.88 * max_r, -0.88 * max_g, 'Class I', fontsize=9, color='#64748b', ha='right', va='bottom', fontweight='bold')
        ax2.text(0.0, -0.88 * max_g, 'Class II', fontsize=9, color='#64748b', ha='center', va='bottom', fontweight='bold')
        ax2.text(-0.88 * max_r, -0.88 * max_g, 'Class III', fontsize=9, color='#b91c1c', ha='left', va='bottom', fontweight='bold')
        ax2.text(-0.88 * max_r, 0.85 * max_g, 'Class IV', fontsize=9, color='#64748b', ha='left', va='top', fontweight='bold')

        if self.avo_bg_cb.isChecked():
            xs = np.linspace(-max_r, max_r, 50)
            ax2.plot(xs, ar['bg_slope'] * xs, color='#64748b', lw=1.2, ls='--', label=f'背景泥岩趋势 (斜率={ar["bg_slope"]:.2f})')

        for key in ('insitu', 'brine', 'oil', 'gas'):
            if key not in curves:
                continue
            c = curves[key]
            label, color, _ = SCENARIO_META[key]
            marker = 'D' if key == 'insitu' else 'o'
            ax2.scatter([c['r0']], [c['gradient']], color=color, s=75, marker=marker, zorder=5, label=label)

        # Fluid substitution trajectory arrows: Brine -> Oil -> Gas
        if 'brine' in curves and 'oil' in curves:
            ax2.annotate('', xy=(curves['oil']['r0'], curves['oil']['gradient']),
                         xytext=(curves['brine']['r0'], curves['brine']['gradient']),
                         arrowprops=dict(arrowstyle='->', color='#16a34a', lw=1.5, shrinkA=6, shrinkB=6))
        if 'oil' in curves and 'gas' in curves:
            ax2.annotate('', xy=(curves['gas']['r0'], curves['gas']['gradient']),
                         xytext=(curves['oil']['r0'], curves['oil']['gradient']),
                         arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.6, shrinkA=6, shrinkB=6))

        ax2.set_xlim(-max_r, max_r)
        ax2.set_ylim(-max_g, max_g)
        ax2.set_xlabel('截距 Intercept (R0)')
        ax2.set_ylabel('梯度 Gradient (G)')
        ax2.set_title('AVO 截距–梯度交会图 (R0 vs G)')
        ax2.grid(alpha=0.25)
        ax2.legend(loc='upper right', fontsize=8, framealpha=0.88)

        apply_typography(fig, self.style)
        self.avo_canvas.draw_idle()

        # Populate AVO summary table
        order = [k for k in ('insitu', 'brine', 'oil', 'gas') if k in curves]
        self.avo_table.setRowCount(len(order))
        for r, k in enumerate(order):
            c = curves[k]
            rev_txt = f"{c['reversal_angle']:.1f}°" if np.isfinite(c['reversal_angle']) else '无'
            row_vals = [
                SCENARIO_META[k][0],
                f"{c['vp1']:.0f} / {c['vs1']:.0f} / {c['rho1']:.2f}",
                f"{c['vp2']:.0f} / {c['vs2']:.0f} / {c['rho2']:.2f}",
                f"{c['r0']:+.4f}",
                f"{c['gradient']:+.4f}",
                rev_txt,
                c['avo_class'],
            ]
            for col, text in enumerate(row_vals):
                self.avo_table.setItem(r, col, QTableWidgetItem(text))

    def draw_synth(self, *_):
        reset_toolbar_dialogs(self.synth_toolbar)
        fig = self.synth_canvas.figure
        fig.clear()
        if self.synth_result is None:
            ax = fig.add_subplot(111)
            ax.text(0.5, 0.5, '请先完成单井建模并选择有效目的层段以生成合成角道集', ha='center', va='center', transform=ax.transAxes)
            ax.axis('off')
            apply_typography(fig, self.style)
            self.synth_canvas.draw_idle()
            return

        sr = self.synth_result
        t_ms = sr['t_ms']
        angles = sr['angles']
        dmode = self.synth_display.currentData() or 'both'
        shared = self.shared_scale_cb.isChecked()
        gmax = max(float(sr['global_max']), 1e-6)

        axes = fig.subplots(1, 5, sharey=True)
        for idx, key in enumerate(('insitu', 'brine', 'oil', 'gas')):
            ax = axes[idx]
            g = sr['gathers'][key]
            vmax = gmax if shared else max(float(np.nanmax(np.abs(g))), 1e-6)
            if dmode in ('both', 'vd'):
                ax.imshow(
                    g,
                    aspect='auto',
                    cmap='RdBu_r',
                    vmin=-vmax,
                    vmax=vmax,
                    extent=[angles[0], angles[-1], t_ms[-1], t_ms[0]],
                    interpolation='bilinear',
                )
            if dmode in ('both', 'wiggle'):
                step_a = (angles[-1] - angles[0]) / max(len(angles) - 1, 1)
                stride = max(1, len(angles) // 11)
                scale = 0.85 * step_a * stride / vmax
                for j in range(0, len(angles), stride):
                    tr = angles[j] + g[:, j] * scale
                    ax.plot(tr, t_ms, color='#0f172a', lw=0.65)
                    if dmode == 'wiggle':
                        ax.fill_betweenx(t_ms, angles[j], tr, where=(tr > angles[j]), color='#1e293b', alpha=0.65)
            t1, t2 = sr['twt_markers'][key]
            ax.axhline(t1, color='#eab308', lw=1.2, ls='--')
            ax.axhline(t2, color='#22c55e', lw=1.2, ls='--')
            ax.set_title(SCENARIO_META[key][0])
            ax.set_xlabel('入射角 (°)')
            ax.set_xlim(angles[0] - 1.5, angles[-1] + 1.5)
            if idx == 0:
                ax.set_ylabel('相对双程时间 TWT (ms)')

        # 5th panel: Near / Far angle stack overlay (Brine vs Gas vs Oil)
        ax_s = axes[4]
        offset = gmax * 1.4
        band_xs = []
        band_labels = []
        for band_idx, (band, b_lbl) in enumerate([('near', '近道'), ('far', '远道')]):
            base_x = band_idx * 2.2 * offset
            band_xs.append(base_x)
            band_labels.append(b_lbl)
            ax_s.axvline(base_x, color='#cbd5e1', lw=0.7)
            for key in ('brine', 'oil', 'gas'):
                label, color, _ = SCENARIO_META[key]
                tr = sr['stacks'][key][band]
                ax_s.plot(base_x + tr, t_ms, color=color, lw=1.4 if key == 'gas' else 1.1,
                          label=label if band_idx == 0 else None)
        ax_s.axhline(sr['t_top_ms'], color='#eab308', lw=1.2, ls='--')
        ax_s.axhline(sr['t_base_ms'], color='#22c55e', lw=1.2, ls='--')
        ax_s.set_title('近/远道叠加对比')
        ax_s.set_xlabel('角度叠加对比')
        ax_s.set_xticks(band_xs)
        ax_s.set_xticklabels(band_labels)
        ax_s.legend(loc='lower right', fontsize=7.5, framealpha=0.85)
        axes[0].set_ylim(t_ms[-1], t_ms[0])

        fig.suptitle(
            f"合成 AVO 角道集对比（Ricker {sr['f0_hz']:.0f} Hz · 相位 {sr['phase_deg']:.0f}° · Backus {sr['backus_window_m']:.1f} m · 黄=顶 / 绿=底）",
            fontsize=10.5,
        )
        apply_typography(fig, self.style)
        self.synth_canvas.draw_idle()

    # ------------------------------------------------------------------
    # Unified plotting style, clipboard copy (>=300 DPI), export, & WellLibrary attach
    # ------------------------------------------------------------------
    def active_canvas(self) -> FigureCanvasQTAgg:
        idx = self.tabs.currentIndex()
        return [self.fluid_canvas, self.rpt_canvas, self.avo_canvas, self.synth_canvas][max(0, min(idx, 3))]

    def _apply_style_inplace(self, new_style: FigureStyle):
        for cv in self._canvases:
            self.style = apply_style_to_canvas(cv, self.style, new_style)

    def edit_plot_style(self):
        updated = edit_figure_style(self, self.style, on_apply=self._apply_style_inplace, title='储层与 AVO 图件字体与样式设置')
        if updated is not None:
            self._apply_style_inplace(updated)

    def copy_current_plot(self):
        try:
            w, h, dpi = copy_figure_to_clipboard(self.active_canvas(), self.style)
            self.info_label.setText(f'已复制高清图件到剪贴板（{w} × {h} px，{dpi} DPI）。')
        except Exception as exc:
            QMessageBox.warning(self, '复制图片失败', str(exc))

    def export_current_plot(self):
        names = ['fluid_substitution.png', 'rpt_template.png', 'avo_diagnostics.png', 'synthetic_avo_gather.png']
        default_dir = str(self.result_path) if self.result_path else str(Path.cwd())
        path, _ = QFileDialog.getSaveFileName(
            self,
            '导出当前储层/AVO图件',
            str(Path(default_dir) / names[max(0, min(self.tabs.currentIndex(), 3))]),
            'PNG (*.png);;PDF (*.pdf);;SVG (*.svg)',
        )
        if not path:
            return
        try:
            export_figure(self.active_canvas().figure, path, self.style)
            self.info_label.setText(f'已导出图件：{path}')
        except Exception as exc:
            QMessageBox.warning(self, '导出失败', str(exc))

    def export_fluid_csv(self):
        if self.fluid_result is None:
            return
        default_dir = str(self.result_path) if self.result_path else str(Path.cwd())
        well = re.sub(r'[^\w\u4e00-\u9fff-]+', '_', str((self.result or {}).get('well', 'well')))
        path, _ = QFileDialog.getSaveFileName(self, '导出流体替换曲线 CSV', str(Path(default_dir) / f'{well}_fluid_substitution.csv'), 'CSV (*.csv)')
        if not path:
            return
        try:
            export_fluid_scenarios_csv(self.fluid_result, path)
            self.info_label.setText(f'已导出流体替换曲线表：{path}')
        except Exception as exc:
            QMessageBox.warning(self, '导出 CSV 失败', str(exc))

    def attach_fluid_curves_to_well(self):
        if self.fluid_result is None or self.owner is None or not self.result:
            QMessageBox.information(self, '提示', '请先在项目窗口中加载单井建模成果。')
            return
        well_name = str(self.result.get('well', ''))
        wells = getattr(getattr(self.owner, 'library', None), 'wells', []) or []
        target_well = next((w for w in wells if w.get('name') == well_name), None)
        if target_well is None:
            QMessageBox.warning(self, '保存失败', f'项目井库中未找到井「{well_name}」。')
            return

        candidates = [
            ('VP_brine', 'm/s', True), ('VS_brine', 'm/s', False), ('DEN_brine', 'g/cc', False), ('IP_brine', 'g/cc*m/s', False), ('VPVS_brine', 'fraction', False),
            ('VP_oil', 'm/s', True), ('VS_oil', 'm/s', False), ('DEN_oil', 'g/cc', False), ('IP_oil', 'g/cc*m/s', False), ('VPVS_oil', 'fraction', False),
            ('VP_gas', 'm/s', True), ('VS_gas', 'm/s', True), ('DEN_gas', 'g/cc', True), ('IP_gas', 'g/cc*m/s', True), ('VPVS_gas', 'fraction', True),
        ]
        existing = {c['name'] for c in target_well.get('curves', [])}
        dlg = QDialog(self)
        dlg.setWindowTitle(f'保存流体替换曲线到井「{well_name}」')
        dlg.resize(540, 420)
        box = QVBoxLayout(dlg)
        tbl = QTableWidget(len(candidates), 2)
        tbl.setHorizontalHeaderLabels(['替换曲线', '井库曲线名称'])
        tbl.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        for r, (col, unit, checked) in enumerate(candidates):
            it = QTableWidgetItem(col)
            it.setFlags((it.flags() | Qt.ItemFlag.ItemIsUserCheckable) & ~Qt.ItemFlag.ItemIsEditable)
            it.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            it.setData(Qt.ItemDataRole.UserRole, unit)
            tbl.setItem(r, 0, it)
            nm = col
            idx = 2
            while nm in existing:
                nm = f'{col}_{idx}'
                idx += 1
            tbl.setItem(r, 1, QTableWidgetItem(nm))
        box.addWidget(tbl)
        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(dlg.accept)
        btns.rejected.connect(dlg.reject)
        box.addWidget(btns)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return

        selected = []
        for r in range(tbl.rowCount()):
            it = tbl.item(r, 0)
            if it.checkState() == Qt.CheckState.Checked:
                col = it.text()
                unit = it.data(Qt.ItemDataRole.UserRole) or ''
                name = tbl.item(r, 1).text().strip()
                if not name:
                    continue
                if name in existing or name in {s[1] for s in selected}:
                    QMessageBox.warning(self, '名称冲突', f'曲线名称「{name}」已存在或重复，请更换名称。')
                    return
                selected.append((col, name, unit))
        if not selected:
            return
        try:
            self.save_fluid_curves(selected)
        except Exception as exc:
            QMessageBox.warning(self, '保存失败', str(exc))

    def save_fluid_curves(self, selected: list[tuple[str, str, str]]) -> Path:
        """Write a new CSV (never overwriting earlier ones) and register curves on the well.

        Raises on failure and leaves the well library unchanged.
        """
        if self.fluid_result is None or self.owner is None or not self.result:
            raise ValueError('请先加载单井建模成果。')
        well_name = str(self.result.get('well', ''))
        library = self.owner.library
        before = deepcopy(library.wells)
        target_well = next((w for w in library.wells if w.get('name') == well_name), None)
        if target_well is None:
            raise ValueError(f'项目井库中未找到井「{well_name}」。')
        existing = {c['name'] for c in target_well.get('curves', [])}
        names = [name for _, name, _ in selected]
        if len(set(names)) != len(names) or existing & set(names):
            raise ValueError('曲线名称已存在或重复，请更换名称。')
        base_dir = self._rock_physics_output_dir() or (self.result_path.parent if self.result_path else None)
        if base_dir is None:
            raise ValueError('无法确定项目成果目录，请先保存项目。')
        from datetime import datetime
        safe_well = re.sub(r'[^\w\u4e00-\u9fff-]+', '_', well_name)
        out_dir = base_dir / 'fluid_substitution'
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
            csv_path = out_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{safe_well}.csv"
            export_fluid_scenarios_csv(self.fluid_result, csv_path)
            depth = self.fluid_result['depth']
            for col, name, unit in selected:
                target_well['curves'].append({
                    'name': name,
                    'column': col,
                    'unit': unit,
                    'path': str(csv_path.resolve()),
                    'well_column': '',
                    'well_value': well_name,
                    'depth_column': 'Depth',
                    'depth_unit': 'm',
                    'depth_min': float(np.nanmin(depth)),
                    'depth_max': float(np.nanmax(depth)),
                    'rows': int(len(depth)),
                    'role': 'derived',
                    'method': 'fluid_substitution',
                })
            shell = getattr(self.owner, 'shell', None)
            if shell is not None and hasattr(shell, 'persist_workspace'):
                shell.persist_workspace()
            library.refresh()
        except Exception:
            library.wells = before
            raise
        self.info_label.setText(f'已保存 {len(selected)} 条流体替换曲线到井「{well_name}」。')
        return csv_path
