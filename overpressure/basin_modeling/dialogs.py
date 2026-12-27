"""Industrial dialogs for 1D Basin Modeling default physical parameters and model principles/equations."""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QListWidget,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..ui_style import WindowBoundsGuard
from .editors import SpreadsheetTable
from .guo_overpressure import (
    GUO_EXPULSION_MODE_CHOICES,
    GUO_MODEL_MODE_CHOICES,
    GUO_POROSITY_SOURCE_CHOICES,
    GUO_RECLOSING_MODE_CHOICES,
    GuoOverpressureParams,
)
from .kinetics import (
    EASY_RO_A_SEC,
    EASY_RO_E_KCAL,
    EASY_RO_WEIGHTS,
    KINETIC_PRESETS,
    build_kinetic_presets,
)
from .lithology import (
    BASINMOD_LITHOLOGIES,
    FluidRockConstants,
    LITHOLOGY_CN_NAMES,
    LITHOLOGY_COLORS,
    LITHOLOGY_ORDER,
    build_lithology_library,
)
from .plotting import build_conductivity_preview_figure
from .service import default_global_defaults


LITH_PROP_COLUMNS = (
    ("name", "岩性端元"),
    ("phi0", "初始孔隙度 φ0"),
    ("compaction_k", "压实因子 k (1/km)"),
    ("rho_matrix", "骨架密度 (kg/m³)"),
    ("k_matrix_20", "20°C热导率 W/(m·K)"),
    ("heat_capacity", "比热容 J/(kg·K)"),
    ("radiogenic_heat", "生热率 (W/m³)"),
    ("log10_k_ref", "log10(k_ref m²)"),
    ("phi_ref", "参考孔隙度 φ_ref"),
    ("perm_slope", "孔渗斜率"),
    ("k_min", "最小渗透率 (m²)"),
    ("k_max", "最大渗透率 (m²)"),
)


class DefaultParametersDialog(QDialog):
    """Editable catalog of all BasinMod 1D default physical, thermal, kinetic, and solver parameters."""

    def __init__(
        self,
        well_name: str,
        lithology_library: dict[str, dict[str, Any]],
        fluid_constants: dict[str, Any],
        kinetic_presets: dict[str, dict[str, Any]],
        options: dict[str, Any],
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"默认物理参数与模型设置 · 当前井：{well_name}")
        self.resize(1160, 740)
        self.apply_scope: str = "cancel"  # 'well' | 'global' | 'cancel'
        self._kinetics_data: dict[str, dict[str, Any]] = deepcopy(kinetic_presets)
        self._current_kin_name: str | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        banner = QLabel(
            f"当前作用域：默认仅修改「{well_name}」的物理常数与求解设置；"
            "如需后续新建井统一继承，请点击右下角「设为项目全局默认并应用」。"
        )
        banner.setWordWrap(True)
        banner.setStyleSheet(
            "background: #EDF5FA; border: 1px solid #C8DFEE; border-radius: 3px; padding: 6px 10px; color: #1E425E;"
        )
        root.addWidget(banner)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self._build_lithology_tab()
        self._build_fluid_tab()
        self._build_kinetics_tab()
        self._build_thermal_solver_tab()
        self._build_guo_overpressure_tab()

        # Bottom action bar
        footer = QHBoxLayout()
        self.reset_btn = QPushButton("恢复 BasinMod 标准默认")
        self.apply_global_btn = QPushButton("设为项目全局默认并应用")
        self.apply_well_btn = QPushButton("仅应用到当前井")
        self.apply_well_btn.setProperty("role", "primary")
        self.cancel_btn = QPushButton("取消")

        footer.addWidget(self.reset_btn)
        footer.addStretch()
        footer.addWidget(self.apply_global_btn)
        footer.addWidget(self.apply_well_btn)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

        self.reset_btn.clicked.connect(self._restore_basinmod_defaults)
        self.apply_global_btn.clicked.connect(lambda: self._accept_with_scope("global"))
        self.apply_well_btn.clicked.connect(lambda: self._accept_with_scope("well"))
        self.cancel_btn.clicked.connect(self.reject)

        self._load_all(lithology_library, fluid_constants, kinetic_presets, options)
        self.screen_guard = WindowBoundsGuard(self)

    def _build_lithology_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        splitter = QSplitter(Qt.Orientation.Vertical)
        layout.addWidget(splitter, 1)

        top = QWidget()
        top_layout = QVBoxLayout(top)
        top_layout.setContentsMargins(0, 0, 0, 0)
        self.lith_table = SpreadsheetTable(len(LITHOLOGY_ORDER), len(LITH_PROP_COLUMNS), readonly_cols={0}, parent=self)
        self.lith_table.setHorizontalHeaderLabels([label for _, label in LITH_PROP_COLUMNS])
        self.lith_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.lith_table.verticalHeader().setDefaultSectionSize(26)
        top_layout.addWidget(self.lith_table, 1)

        bar = QHBoxLayout()
        bar.addWidget(QLabel("双击任意数值格可直接修改各类岩石热导率、压实因子、密度、比热容及渗透率参数。"))
        bar.addStretch()
        self.refresh_k_btn = QPushButton("刷新热导率 k(T) 预览曲线")
        bar.addWidget(self.refresh_k_btn)
        top_layout.addLayout(bar)
        splitter.addWidget(top)

        self.k_canvas = FigureCanvasQTAgg(Figure())
        self.k_canvas.setMinimumHeight(210)
        self.k_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        splitter.addWidget(self.k_canvas)
        splitter.setSizes([310, 260])

        self.refresh_k_btn.clicked.connect(self._refresh_conductivity_preview)
        self.tabs.addTab(tab, "8 端元岩性物性库")

    def _build_fluid_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        form = QFormLayout(body)
        form.setSpacing(8)

        def make_spin(lo: float, hi: float, dec: int, step: float, suffix: str = "") -> QDoubleSpinBox:
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            if suffix:
                sp.setSuffix(suffix)
            return sp

        self.rho_water_spin = make_spin(900.0, 1300.0, 1, 5.0, " kg/m³")
        self.water_comp_spin = make_spin(1.0e-11, 5.0e-9, 12, 5.0e-11, " Pa⁻¹")
        self.cp_water_spin = make_spin(3000.0, 5000.0, 1, 10.0, " J/(kg·K)")
        self.water_k_const_spin = make_spin(0.30, 1.20, 3, 0.02, " W/(m·K)")
        self.salinity_spin = make_spin(0.0, 0.30, 4, 0.005)
        self.gravity_spin = make_spin(9.70, 9.90, 5, 0.001, " m/s²")
        self.frac_ratio_spin = make_spin(0.50, 1.00, 3, 0.01)
        self.unload_ratio_spin = make_spin(0.0, 0.50, 3, 0.01)
        self.frac_mult_spin = make_spin(1.0, 1000.0, 1, 5.0, " ×")

        form.addRow("地层水参考密度 ρ_w", self.rho_water_spin)
        form.addRow("孔隙水压缩系数 c_w", self.water_comp_spin)
        form.addRow("孔隙水比热容 c_pw", self.cp_water_spin)
        form.addRow("无温度校正时的孔隙水热导率 k_w0", self.water_k_const_spin)
        form.addRow("地层水矿化度（质量分数，用于 Batzle-Wang 粘度）", self.salinity_spin)
        form.addRow("重力加速度 g", self.gravity_spin)
        form.addRow("水力破裂压力上限（占上覆应力 σ_v 比例）", self.frac_ratio_spin)
        form.addRow("剥蚀回弹期弹性卸载压缩比", self.unload_ratio_spin)
        form.addRow("水力微破裂增渗倍数", self.frac_mult_spin)

        scroll.setWidget(body)
        self.tabs.addTab(scroll, "流体与岩石力学常数")

    def _build_kinetics_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        top_bar = QHBoxLayout()
        top_bar.addWidget(QLabel("选择动力学方案"))
        self.kin_combo = QComboBox()
        self.kin_combo.setMinimumWidth(220)
        top_bar.addWidget(self.kin_combo)
        self.add_kin_btn = QPushButton("新建自定义动力学方案…")
        top_bar.addWidget(self.add_kin_btn)
        top_bar.addStretch()
        layout.addLayout(top_bar)

        form = QFormLayout()
        self.kin_a_spin = QDoubleSpinBox()
        self.kin_a_spin.setRange(1e10, 1e18)
        self.kin_a_spin.setDecimals(3)
        self.kin_a_spin.setSingleStep(1e12)
        self.kin_a_spin.setSuffix(" s⁻¹")

        self.kin_hi_spin = QDoubleSpinBox()
        self.kin_hi_spin.setRange(10.0, 1200.0)
        self.kin_hi_spin.setDecimals(1)
        self.kin_hi_spin.setSuffix(" mg HC/g TOC")

        self.kin_oil_spin = QDoubleSpinBox()
        self.kin_oil_spin.setRange(0.0, 1.0)
        self.kin_oil_spin.setDecimals(2)
        self.kin_oil_spin.setSingleStep(0.05)

        self.kin_rho_k_spin = QDoubleSpinBox()
        self.kin_rho_k_spin.setRange(900.0, 1800.0)
        self.kin_rho_k_spin.setDecimals(1)
        self.kin_rho_k_spin.setSuffix(" kg/m³")

        self.kin_rho_hc_spin = QDoubleSpinBox()
        self.kin_rho_hc_spin.setRange(200.0, 1100.0)
        self.kin_rho_hc_spin.setDecimals(1)
        self.kin_rho_hc_spin.setSuffix(" kg/m³")

        form.addRow("频率指前因子 A", self.kin_a_spin)
        form.addRow("默认初始氢指数 HI", self.kin_hi_spin)
        form.addRow("液态油占比 (0~1)", self.kin_oil_spin)
        form.addRow("固体干酪根密度 ρ_kerogen", self.kin_rho_k_spin)
        form.addRow("生成烃流体密度 ρ_hc（用于生烃增压体积膨胀）", self.kin_rho_hc_spin)
        layout.addLayout(form)

        self.kin_table = SpreadsheetTable(0, 2, parent=self)
        self.kin_table.setHorizontalHeaderLabels(["活化能 E (kcal/mol)", "平行反应权重 w"])
        self.kin_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.kin_table.verticalHeader().setDefaultSectionSize(24)
        layout.addWidget(self.kin_table, 1)

        btn_row = QHBoxLayout()
        self.kin_add_row_btn = QPushButton("新增反应通道")
        self.kin_del_row_btn = QPushButton("删除选中通道")
        self.kin_norm_btn = QPushButton("权重归一化至 1.0")
        btn_row.addWidget(self.kin_add_row_btn)
        btn_row.addWidget(self.kin_del_row_btn)
        btn_row.addWidget(self.kin_norm_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)

        self.kin_combo.currentIndexChanged.connect(self._on_kin_changed)
        self.add_kin_btn.clicked.connect(self._add_custom_kinetic)
        self.kin_add_row_btn.clicked.connect(self._add_kin_row)
        self.kin_del_row_btn.clicked.connect(self._del_kin_row)
        self.kin_norm_btn.clicked.connect(self._normalize_kin_weights)
        self.tabs.addTab(tab, "干酪根动力学参数库")

    def _build_thermal_solver_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        form = QFormLayout(body)
        form.setSpacing(8)

        self.thermal_mix_combo = QComboBox()
        for label, key in (
            ("几何平均 (geometric，BasinMod 推荐)", "geometric"),
            ("调和平均 (harmonic)", "harmonic"),
            ("算术平均 (arithmetic)", "arithmetic"),
        ):
            self.thermal_mix_combo.addItem(label, key)
        form.addRow("多岩性骨架热导率混合法则", self.thermal_mix_combo)

        self.sekiguchi_check = QCheckBox("开启 Sekiguchi (1984) 骨架热导率温度校正")
        self.water_k_corr_check = QCheckBox("开启 Deming & Chapman (1988) 孔隙水热导率温度校正")
        self.compare_nosek_check = QCheckBox("同步计算无温度校正对照组（叠加在 Ro 标定图中）")
        self.rad_heat_check = QCheckBox("包含沉积层内部放射性生热")
        self.hc_op_check = QCheckBox("耦合烃源岩生烃增压体积膨胀源项 Q_hc")
        self.oil_crack_check = QCheckBox("开启滞留原油高温二次裂解生气 (Oil-to-Gas Cracking)")
        self.couple_comp_check = QCheckBox("耦合超压抑制机械压实（有效应力不可逆压实）")
        self.calib_thick_check = QCheckBox("自动迭代标定 0 Ma 现今地层厚度")
        for cb in (
            self.sekiguchi_check,
            self.water_k_corr_check,
            self.compare_nosek_check,
            self.rad_heat_check,
            self.hc_op_check,
            self.oil_crack_check,
            self.couple_comp_check,
            self.calib_thick_check,
        ):
            form.addRow(cb)

        self.sek_t0_spin = QDoubleSpinBox()
        self.sek_t0_spin.setRange(250.0, 350.0)
        self.sek_t0_spin.setDecimals(2)
        self.sek_t0_spin.setSuffix(" K")
        self.sek_tm_spin = QDoubleSpinBox()
        self.sek_tm_spin.setRange(800.0, 2500.0)
        self.sek_tm_spin.setDecimals(1)
        self.sek_tm_spin.setSuffix(" K")
        self.sek_km_spin = QDoubleSpinBox()
        self.sek_km_spin.setRange(0.5, 4.0)
        self.sek_km_spin.setDecimals(4)
        self.sek_km_spin.setSuffix(" W/(m·K)")
        form.addRow("Sekiguchi 锚定温度 T0 (默认 293.15 K = 20°C)", self.sek_t0_spin)
        form.addRow("Sekiguchi 高温汇聚温度 Tm (默认 1473 K)", self.sek_tm_spin)
        form.addRow("Sekiguchi 高温汇聚热导率 km (默认 1.8418)", self.sek_km_spin)

        self.max_dt_spin = QDoubleSpinBox()
        self.max_dt_spin.setRange(0.02, 2.0)
        self.max_dt_spin.setDecimals(2)
        self.max_dt_spin.setSuffix(" Ma")
        self.sublayer_spin = QDoubleSpinBox()
        self.sublayer_spin.setRange(5.0, 200.0)
        self.sublayer_spin.setDecimals(1)
        self.sublayer_spin.setSuffix(" m")
        self.min_sublayers_spin = QSpinBox()
        self.min_sublayers_spin.setRange(1, 50)
        self.calib_tol_spin = QDoubleSpinBox()
        self.calib_tol_spin.setRange(0.01, 5.0)
        self.calib_tol_spin.setDecimals(2)
        self.calib_tol_spin.setSuffix(" m")
        self.calib_iter_spin = QSpinBox()
        self.calib_iter_spin.setRange(1, 10)
        self.picard_iter_spin = QSpinBox()
        self.picard_iter_spin.setRange(1, 10)

        form.addRow("最大时间步长 Δt_max", self.max_dt_spin)
        form.addRow("目标子层网格厚度", self.sublayer_spin)
        form.addRow("单层最少子层数", self.min_sublayers_spin)
        form.addRow("0 Ma 厚度标定容差", self.calib_tol_spin)
        form.addRow("厚度标定最大迭代次数", self.calib_iter_spin)
        form.addRow("热导率非线性 Picard 迭代次数", self.picard_iter_spin)

        scroll.setWidget(body)
        self.tabs.addTab(scroll, "热导率校正与求解器")

    def _build_guo_overpressure_tab(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        form = QFormLayout(body)
        form.setSpacing(8)

        intro = QLabel(
            "基于郭小文教授《生油增压定量化评价模型》(第二章，Ⅰ型干酪根) 与《生气增压定量化评价模型》(第四章，Ⅲ型/含油裂解统一模型)。\n"
            "与现有达西渗流耦合超压并行输出；如需录入方解石脉包裹体古压力或构造排烃泄压事件，请前往菜单「输入 → 古压力与构造排烃约束点…」。"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet(
            "background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 3px; padding: 6px 10px; color: #334155;"
        )
        form.addRow(intro)

        self.guo_enabled_check = QCheckBox("启用郭小文生烃增压解析模型计算")
        form.addRow(self.guo_enabled_check)

        self.guo_mode_combo = QComboBox()
        for key, label in GUO_MODEL_MODE_CHOICES:
            self.guo_mode_combo.addItem(label, key)
        form.addRow("生烃增压模型路由", self.guo_mode_combo)

        def make_spin(lo: float, hi: float, dec: int, step: float, suffix: str = "") -> QDoubleSpinBox:
            sp = QDoubleSpinBox()
            sp.setRange(lo, hi)
            sp.setDecimals(dec)
            sp.setSingleStep(step)
            if suffix:
                sp.setSuffix(suffix)
            return sp

        self.guo_alpha_spin = make_spin(0.01, 1.0, 3, 0.05)
        self.guo_beta_spin = make_spin(0.01, 1.0, 3, 0.05)
        form.addRow("石油残留系数 α（生油封闭能力，0~1）", self.guo_alpha_spin)
        form.addRow("天然气残留系数 β（生气封闭能力，0~1）", self.guo_beta_spin)

        exp_group = QGroupBox("幕式水力破裂排烃与再封闭界限设置")
        exp_form = QFormLayout(exp_group)
        exp_form.setSpacing(6)
        exp_form.setContentsMargins(10, 10, 10, 10)

        self.guo_expulsion_combo = QComboBox()
        for key, label in GUO_EXPULSION_MODE_CHOICES:
            self.guo_expulsion_combo.addItem(label, key)
        exp_form.addRow("幕式破裂排烃模式", self.guo_expulsion_combo)

        self.guo_frac_pc_spin = make_spin(1.05, 4.0, 2, 0.05)
        self.guo_frac_pc_spin.setToolTip("当生烃孔隙压力系数 PC 达到此界限时，自动触发水力破裂排烃泄压（默认 2.00）")
        exp_form.addRow("破裂排烃触发压力系数界限 PC_破裂", self.guo_frac_pc_spin)

        self.guo_reclosing_mode_combo = QComboBox()
        for key, label in GUO_RECLOSING_MODE_CHOICES:
            self.guo_reclosing_mode_combo.addItem(label, key)
        exp_form.addRow("排烃后泄压界限方式", self.guo_reclosing_mode_combo)

        self.guo_reclosing_pc_spin = make_spin(1.00, 3.50, 2, 0.05)
        self.guo_reclosing_pc_spin.setToolTip(
            "裂缝排烃后重新闭合时的压力系数界限（默认 1.20，必须小于 PC_破裂；对应 ΔP_再封闭 = (PC_再封闭 - 1) × P_h）"
        )
        exp_form.addRow("排烃后再封闭压力系数界限 PC_再封闭", self.guo_reclosing_pc_spin)

        self.guo_post_dp_spin = make_spin(0.0, 80.0, 2, 1.0, " MPa")
        self.guo_post_dp_spin.setToolTip("仅当选择「按固定残余超压」时生效；设为 0 表示排烃后直接泄至静水压")
        exp_form.addRow("排烃后固定残余超压界限 ΔP_排", self.guo_post_dp_spin)

        self.guo_expulsion_hint_label = QLabel("")
        self.guo_expulsion_hint_label.setWordWrap(True)
        self.guo_expulsion_hint_label.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 3px; "
            "padding: 5px 8px; color: #1E40AF; font-size: 11px;"
        )
        exp_form.addRow(self.guo_expulsion_hint_label)
        form.addRow(exp_group)

        self.guo_expulsion_combo.currentIndexChanged.connect(self._sync_guo_expulsion_controls)
        self.guo_reclosing_mode_combo.currentIndexChanged.connect(self._sync_guo_expulsion_controls)
        self.guo_frac_pc_spin.valueChanged.connect(self._sync_guo_expulsion_controls)
        self.guo_reclosing_pc_spin.valueChanged.connect(self._sync_guo_expulsion_controls)
        self.guo_post_dp_spin.valueChanged.connect(self._sync_guo_expulsion_controls)

        self.guo_phi_source_combo = QComboBox()
        for key, label in GUO_POROSITY_SOURCE_CHOICES:
            self.guo_phi_source_combo.addItem(label, key)
        form.addRow("正常压实孔隙度来源 φ_1", self.guo_phi_source_combo)

        self.guo_om_toc_spin = make_spin(0.5, 2.0, 3, 0.05)
        self.guo_oil_ph_check = QCheckBox("第二章生油公式包含静水压力原油压缩项 (1 - P_h · C_o)")
        form.addRow("干酪根/TOC 换算系数 k_OM (M_k = (1-φ)·ρ_m·TOC·k_OM)", self.guo_om_toc_spin)
        form.addRow(self.guo_oil_ph_check)

        # Physical constants from Chapter 2 & Chapter 4
        self.guo_rho_k1_spin = make_spin(900.0, 1800.0, 1, 10.0, " kg/m³")
        self.guo_rho_k2_spin = make_spin(900.0, 1800.0, 1, 10.0, " kg/m³")
        self.guo_rho_k3_spin = make_spin(900.0, 1800.0, 1, 10.0, " kg/m³")
        self.guo_ck_spin = make_spin(1e-5, 0.05, 5, 1e-4, " MPa⁻¹")
        self.guo_rho_o_spin = make_spin(600.0, 1100.0, 1, 10.0, " kg/m³")
        self.guo_co_spin = make_spin(1e-5, 0.05, 5, 1e-4, " MPa⁻¹")
        self.guo_rho_w_spin = make_spin(950.0, 1250.0, 1, 5.0, " kg/m³")
        self.guo_cw_spin = make_spin(1e-5, 0.02, 5, 5e-5, " MPa⁻¹")
        self.guo_rho_g_spin = make_spin(0.3, 2.0, 4, 0.01, " kg/m³")
        self.guo_tc_spin = make_spin(150.0, 350.0, 1, 1.0, " K")
        self.guo_sgo_spin = make_spin(0.0, 0.5, 4, 0.01, " g/g")
        self.guo_sgw_spin = make_spin(0.0, 0.05, 5, 0.0005, " g/g")

        form.addRow("Ⅰ型干酪根密度 ρ_k1（默认 1200）", self.guo_rho_k1_spin)
        form.addRow("Ⅱ型干酪根密度 ρ_k2（默认 1350）", self.guo_rho_k2_spin)
        form.addRow("Ⅲ型干酪根密度 ρ_k3（默认 1550）", self.guo_rho_k3_spin)
        form.addRow("干酪根压缩系数 C_k（默认 0.0014）", self.guo_ck_spin)
        form.addRow("地面原油密度 ρ_o（默认 900）", self.guo_rho_o_spin)
        form.addRow("原油压缩系数 C_o（默认 0.0022）", self.guo_co_spin)
        form.addRow("地层水密度 ρ_w（默认 1030）", self.guo_rho_w_spin)
        form.addRow("地层水压缩系数 C_w（默认 0.00044）", self.guo_cw_spin)
        form.addRow("标况天然气密度 ρ_g（默认 0.6773）", self.guo_rho_g_spin)
        form.addRow("天然气临界温度 T_c（默认 190.4 K）", self.guo_tc_spin)
        form.addRow("甲烷在油中溶解度 S_go（默认 0.102 g/g）", self.guo_sgo_spin)
        form.addRow("甲烷在水中溶解度 S_gw（默认 0.0026 g/g）", self.guo_sgw_spin)

        scroll.setWidget(body)
        self.tabs.addTab(scroll, "郭小文生烃增压模型")

    def _sync_guo_expulsion_controls(self) -> None:
        exp_mode = self.guo_expulsion_combo.currentData() or "keep_porosity"
        recl_mode = self.guo_reclosing_mode_combo.currentData() or "pressure_coeff"
        is_active = exp_mode != "none"
        self.guo_frac_pc_spin.setEnabled(is_active)
        self.guo_reclosing_mode_combo.setEnabled(is_active)
        self.guo_reclosing_pc_spin.setEnabled(is_active and recl_mode == "pressure_coeff")
        self.guo_post_dp_spin.setEnabled(is_active and recl_mode == "fixed_dp")

        if not is_active:
            self.guo_expulsion_hint_label.setText(
                "当前已关闭自动水力破裂排烃：仅通过残留系数 α/β 及已录入的构造排烃点控制泄压，超压可能持续累积。"
            )
            return

        case_lbl = "情形 A（排烃后孔隙度不变）" if exp_mode == "keep_porosity" else "情形 B（排烃后上覆压实闭合）"
        frac_pc = self.guo_frac_pc_spin.value()
        if recl_mode == "pressure_coeff":
            recl_pc = self.guo_reclosing_pc_spin.value()
            if recl_pc >= frac_pc:
                self.guo_expulsion_hint_label.setText(
                    f"⚠ 界限冲突：再封闭压力系数 ({recl_pc:.2f}) 必须小于破裂触发压力系数 ({frac_pc:.2f})。"
                )
            else:
                self.guo_expulsion_hint_label.setText(
                    f"当前策略（{case_lbl}）：当 PC ≥ {frac_pc:.2f} 时触发水力破裂排烃，"
                    f"自动泄压至再封闭压力系数 PC = {recl_pc:.2f} 后继续生烃增压。"
                )
        else:
            dp_res = self.guo_post_dp_spin.value()
            self.guo_expulsion_hint_label.setText(
                f"当前策略（{case_lbl}）：当 PC ≥ {frac_pc:.2f} 时触发水力破裂排烃，"
                f"泄压至固定残余超压 ΔP = {dp_res:.2f} MPa 后继续生烃增压。"
            )

    # ---- Load & Collect ----
    def _load_all(
        self,
        lith_lib: dict[str, dict[str, Any]],
        fluid_consts: dict[str, Any],
        kin_presets: dict[str, dict[str, Any]],
        options: dict[str, Any],
    ) -> None:
        lib = build_lithology_library(lith_lib)
        self.lith_table.blockSignals(True)
        for row, name in enumerate(LITHOLOGY_ORDER):
            prop = lib[name]
            pix = QPixmap(12, 12)
            pix.fill(QColor(LITHOLOGY_COLORS[name]))
            name_item = QTableWidgetItem(f"{name} ({LITHOLOGY_CN_NAMES[name]})")
            name_item.setData(Qt.ItemDataRole.DecorationRole, pix)
            name_item.setData(Qt.ItemDataRole.UserRole, name)
            name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.lith_table.setItem(row, 0, name_item)
            vals = (
                prop.phi0,
                prop.compaction_k,
                prop.rho_matrix,
                prop.k_matrix_20,
                prop.heat_capacity,
                prop.radiogenic_heat,
                prop.log10_k_ref,
                prop.phi_ref,
                prop.perm_slope,
                prop.k_min,
                prop.k_max,
            )
            for col, val in enumerate(vals, start=1):
                item = QTableWidgetItem(f"{val:g}")
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.lith_table.setItem(row, col, item)
        self.lith_table.blockSignals(False)
        self.lith_table.reset_undo_history()

        fc = FluidRockConstants.from_dict(fluid_consts)
        self.rho_water_spin.setValue(fc.rho_water_ref)
        self.water_comp_spin.setValue(fc.water_compressibility)
        self.cp_water_spin.setValue(fc.cp_water)
        self.water_k_const_spin.setValue(fc.water_k_const)
        self.salinity_spin.setValue(float(options.get("salinity_frac", 0.035)))
        self.gravity_spin.setValue(fc.gravity)
        self.frac_ratio_spin.setValue(float(options.get("fracture_grad_ratio", 0.85)))
        self.unload_ratio_spin.setValue(fc.unload_compaction_ratio)
        self.frac_mult_spin.setValue(fc.fracture_perm_multiplier)

        self.sek_t0_spin.setValue(fc.sekiguchi_t0_k)
        self.sek_tm_spin.setValue(fc.sekiguchi_tm_k)
        self.sek_km_spin.setValue(fc.sekiguchi_km)

        tm_idx = self.thermal_mix_combo.findData(str(options.get("thermal_mixing", "geometric")))
        self.thermal_mix_combo.setCurrentIndex(max(0, tm_idx))
        self.sekiguchi_check.setChecked(bool(options.get("apply_sekiguchi_temp_corr", True)))
        self.water_k_corr_check.setChecked(bool(options.get("apply_water_k_temp_corr", True)))
        self.compare_nosek_check.setChecked(bool(options.get("compare_without_sekiguchi", True)))
        self.rad_heat_check.setChecked(bool(options.get("include_radiogenic_heat", False)))
        self.hc_op_check.setChecked(bool(options.get("include_hc_overpressure", True)))
        self.oil_crack_check.setChecked(bool(options.get("enable_oil_cracking", True)))
        self.couple_comp_check.setChecked(bool(options.get("couple_compaction_overpressure", True)))
        self.calib_thick_check.setChecked(bool(options.get("calibrate_present_thickness", True)))
        self.max_dt_spin.setValue(float(options.get("max_dt_ma", 0.20)))
        self.sublayer_spin.setValue(float(options.get("target_sublayer_m", 35.0)))
        self.min_sublayers_spin.setValue(int(options.get("min_sublayers_per_fm", 4)))
        self.calib_tol_spin.setValue(float(options.get("thickness_calib_tol_m", 0.15)))
        self.calib_iter_spin.setValue(int(options.get("thickness_calib_max_iter", 3)))
        self.picard_iter_spin.setValue(int(options.get("thermal_picard_iters", 3)))

        gp = GuoOverpressureParams.from_dict(options.get("guo_overpressure"))
        self.guo_enabled_check.setChecked(gp.enabled)
        self.guo_mode_combo.setCurrentIndex(max(0, self.guo_mode_combo.findData(gp.mode)))
        self.guo_alpha_spin.setValue(gp.oil_retention_alpha)
        self.guo_beta_spin.setValue(gp.gas_retention_beta)
        self.guo_expulsion_combo.setCurrentIndex(max(0, self.guo_expulsion_combo.findData(gp.expulsion_mode)))
        self.guo_frac_pc_spin.setValue(gp.fracture_pressure_coeff)
        self.guo_reclosing_mode_combo.setCurrentIndex(
            max(0, self.guo_reclosing_mode_combo.findData(gp.reclosing_mode))
        )
        self.guo_reclosing_pc_spin.setValue(gp.reclosing_pressure_coeff)
        self.guo_post_dp_spin.setValue(gp.post_expulsion_dp_mpa)
        self._sync_guo_expulsion_controls()
        self.guo_phi_source_combo.setCurrentIndex(max(0, self.guo_phi_source_combo.findData(gp.porosity_source)))
        self.guo_om_toc_spin.setValue(gp.om_toc_factor)
        self.guo_oil_ph_check.setChecked(gp.use_oil_hydrostatic_compression)
        self.guo_rho_k1_spin.setValue(gp.kerogen_density_type1)
        self.guo_rho_k2_spin.setValue(gp.kerogen_density_type2)
        self.guo_rho_k3_spin.setValue(gp.kerogen_density_type3)
        self.guo_ck_spin.setValue(gp.kerogen_compressibility)
        self.guo_rho_o_spin.setValue(gp.oil_density)
        self.guo_co_spin.setValue(gp.oil_compressibility)
        self.guo_rho_w_spin.setValue(gp.water_density)
        self.guo_cw_spin.setValue(gp.water_compressibility)
        self.guo_rho_g_spin.setValue(gp.gas_density_std)
        self.guo_tc_spin.setValue(gp.gas_critical_temp_k)
        self.guo_sgo_spin.setValue(gp.gas_solubility_oil)
        self.guo_sgw_spin.setValue(gp.gas_solubility_water)

        self._kinetics_data = {k: v.to_dict() for k, v in build_kinetic_presets(kin_presets).items()}
        self._current_kin_name = None
        self.kin_combo.blockSignals(True)
        self.kin_combo.clear()
        for name in self._kinetics_data:
            self.kin_combo.addItem(name, name)
        self.kin_combo.blockSignals(False)
        if self.kin_combo.count():
            self.kin_combo.setCurrentIndex(0)
            self._on_kin_changed()

        self._refresh_conductivity_preview()

    def _save_current_kinetic(self) -> None:
        if not self._current_kin_name or self._current_kin_name not in self._kinetics_data:
            return
        e_vals, w_vals = [], []
        for r in range(self.kin_table.rowCount()):
            et = self.kin_table.item(r, 0)
            wt = self.kin_table.item(r, 1)
            if et is None or wt is None:
                continue
            try:
                e_vals.append(float(et.text().strip()))
                w_vals.append(float(wt.text().strip()))
            except ValueError:
                continue
        if e_vals and sum(w_vals) > 0:
            self._kinetics_data[self._current_kin_name] = {
                "name": self._current_kin_name,
                "e_kcal": e_vals,
                "weights": w_vals,
                "freq_a_sec": self.kin_a_spin.value(),
                "default_hi": self.kin_hi_spin.value(),
                "oil_fraction": self.kin_oil_spin.value(),
                "rho_kerogen": self.kin_rho_k_spin.value(),
                "rho_hc": self.kin_rho_hc_spin.value(),
            }

    def _on_kin_changed(self, *_) -> None:
        self._save_current_kinetic()
        name = self.kin_combo.currentData()
        self._current_kin_name = name
        if not name or name not in self._kinetics_data:
            return
        item = self._kinetics_data[name]
        self.kin_a_spin.setValue(float(item["freq_a_sec"]))
        self.kin_hi_spin.setValue(float(item["default_hi"]))
        self.kin_oil_spin.setValue(float(item["oil_fraction"]))
        self.kin_rho_k_spin.setValue(float(item.get("rho_kerogen", 1250.0)))
        self.kin_rho_hc_spin.setValue(float(item.get("rho_hc", 750.0)))
        self.kin_table.blockSignals(True)
        self.kin_table.setRowCount(len(item["e_kcal"]))
        for r, (e_val, w_val) in enumerate(zip(item["e_kcal"], item["weights"])):
            self.kin_table.setItem(r, 0, QTableWidgetItem(f"{float(e_val):g}"))
            self.kin_table.setItem(r, 1, QTableWidgetItem(f"{float(w_val):g}"))
        self.kin_table.blockSignals(False)
        self.kin_table.reset_undo_history()

    def _add_custom_kinetic(self) -> None:
        self._save_current_kinetic()
        name, ok = QInputDialog.getText(self, "新建动力学方案", "请输入自定义干酪根动力学名称：")
        name = name.strip()
        if not ok or not name:
            return
        if name in self._kinetics_data:
            QMessageBox.information(self, "名称重复", "该动力学方案已存在。")
            return
        base = deepcopy(self._kinetics_data.get(self._current_kin_name or "Type II (Burnham '89)"))
        base["name"] = name
        self._kinetics_data[name] = base
        self.kin_combo.addItem(name, name)
        self.kin_combo.setCurrentIndex(self.kin_combo.findData(name))

    def _add_kin_row(self) -> None:
        r = self.kin_table.rowCount()
        self.kin_table.insertRow(r)
        self.kin_table.setItem(r, 0, QTableWidgetItem("52"))
        self.kin_table.setItem(r, 1, QTableWidgetItem("0.1"))

    def _del_kin_row(self) -> None:
        rows = sorted({idx.row() for idx in self.kin_table.selectedIndexes()}, reverse=True)
        for r in rows:
            self.kin_table.removeRow(r)

    def _normalize_kin_weights(self) -> None:
        vals = []
        for r in range(self.kin_table.rowCount()):
            item = self.kin_table.item(r, 1)
            try:
                vals.append(max(float(item.text().strip()), 0.0) if item else 0.0)
            except ValueError:
                vals.append(0.0)
        total = sum(vals)
        if total <= 0:
            return
        for r, v in enumerate(vals):
            self.kin_table.setItem(r, 1, QTableWidgetItem(f"{v / total:.4f}"))

    def _collect_lithology_dict(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for r in range(self.lith_table.rowCount()):
            name = self.lith_table.item(r, 0).data(Qt.ItemDataRole.UserRole)
            row_dict: dict[str, Any] = {"name": name}
            for c, (key, label) in enumerate(LITH_PROP_COLUMNS[1:], start=1):
                raw = self.lith_table.item(r, c).text().strip()
                try:
                    val = float(raw)
                except ValueError as exc:
                    raise ValueError(f"岩性 '{name}' 的 {label} 必须为有效数值。") from exc
                row_dict[key] = val
            out[name] = row_dict
        return out

    def _collect_fluid_dict(self) -> dict[str, float]:
        return FluidRockConstants(
            gravity=self.gravity_spin.value(),
            rho_water_ref=self.rho_water_spin.value(),
            water_compressibility=self.water_comp_spin.value(),
            cp_water=self.cp_water_spin.value(),
            sekiguchi_t0_k=self.sek_t0_spin.value(),
            sekiguchi_tm_k=self.sek_tm_spin.value(),
            sekiguchi_km=self.sek_km_spin.value(),
            water_k_const=self.water_k_const_spin.value(),
            unload_compaction_ratio=self.unload_ratio_spin.value(),
            fracture_perm_multiplier=self.frac_mult_spin.value(),
        ).to_dict()

    def _refresh_conductivity_preview(self) -> None:
        try:
            lib = build_lithology_library(self._collect_lithology_dict())
            consts = FluidRockConstants.from_dict(self._collect_fluid_dict())
            fig = build_conductivity_preview_figure(lib, consts, dpi=100)
            self.k_canvas.figure.clear()
            self.k_canvas.figure = fig
            fig.set_canvas(self.k_canvas)
            self.k_canvas.draw_idle()
        except Exception:
            pass

    def _restore_basinmod_defaults(self) -> None:
        d = default_global_defaults()
        self._load_all(d["lithology_library"], d["fluid_constants"], d["kinetic_presets"], d["options"])

    def collect_result(self, base_options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._save_current_kinetic()
        lith_dict = self._collect_lithology_dict()
        # Validate via builder
        build_lithology_library(lith_dict)
        build_kinetic_presets(self._kinetics_data)
        fluid_dict = self._collect_fluid_dict()
        opts = deepcopy(base_options or {})
        exp_mode = self.guo_expulsion_combo.currentData() or "keep_porosity"
        recl_mode = self.guo_reclosing_mode_combo.currentData() or "pressure_coeff"
        frac_pc = self.guo_frac_pc_spin.value()
        recl_pc = self.guo_reclosing_pc_spin.value()
        if exp_mode != "none" and recl_mode == "pressure_coeff" and recl_pc >= frac_pc:
            raise ValueError(
                f"郭小文生烃增压参数冲突：再封闭压力系数 ({recl_pc:.2f}) 必须小于破裂排烃触发压力系数 ({frac_pc:.2f})。"
            )

        opts.update({
            "thermal_mixing": self.thermal_mix_combo.currentData() or "geometric",
            "apply_sekiguchi_temp_corr": self.sekiguchi_check.isChecked(),
            "apply_water_k_temp_corr": self.water_k_corr_check.isChecked(),
            "compare_without_sekiguchi": self.compare_nosek_check.isChecked(),
            "include_radiogenic_heat": self.rad_heat_check.isChecked(),
            "include_hc_overpressure": self.hc_op_check.isChecked(),
            "enable_oil_cracking": self.oil_crack_check.isChecked(),
            "couple_compaction_overpressure": self.couple_comp_check.isChecked(),
            "calibrate_present_thickness": self.calib_thick_check.isChecked(),
            "fracture_grad_ratio": self.frac_ratio_spin.value(),
            "salinity_frac": self.salinity_spin.value(),
            "max_dt_ma": self.max_dt_spin.value(),
            "target_sublayer_m": self.sublayer_spin.value(),
            "min_sublayers_per_fm": self.min_sublayers_spin.value(),
            "thickness_calib_tol_m": self.calib_tol_spin.value(),
            "thickness_calib_max_iter": self.calib_iter_spin.value(),
            "thermal_picard_iters": self.picard_iter_spin.value(),
            "guo_overpressure": GuoOverpressureParams(
                enabled=self.guo_enabled_check.isChecked(),
                mode=self.guo_mode_combo.currentData() or "auto",
                oil_retention_alpha=self.guo_alpha_spin.value(),
                gas_retention_beta=self.guo_beta_spin.value(),
                kerogen_density_type1=self.guo_rho_k1_spin.value(),
                kerogen_density_type2=self.guo_rho_k2_spin.value(),
                kerogen_density_type3=self.guo_rho_k3_spin.value(),
                kerogen_compressibility=self.guo_ck_spin.value(),
                oil_density=self.guo_rho_o_spin.value(),
                oil_compressibility=self.guo_co_spin.value(),
                water_density=self.guo_rho_w_spin.value(),
                water_compressibility=self.guo_cw_spin.value(),
                gas_density_std=self.guo_rho_g_spin.value(),
                gas_critical_temp_k=self.guo_tc_spin.value(),
                gas_solubility_oil=self.guo_sgo_spin.value(),
                gas_solubility_water=self.guo_sgw_spin.value(),
                om_toc_factor=self.guo_om_toc_spin.value(),
                porosity_source=self.guo_phi_source_combo.currentData() or "normal_compaction",
                expulsion_mode=exp_mode,
                fracture_pressure_coeff=frac_pc,
                reclosing_mode=recl_mode,
                reclosing_pressure_coeff=recl_pc,
                post_expulsion_dp_mpa=self.guo_post_dp_spin.value(),
                use_oil_hydrostatic_compression=self.guo_oil_ph_check.isChecked(),
            ).to_dict(),
        })
        return {
            "lithology_library": lith_dict,
            "fluid_constants": fluid_dict,
            "kinetic_presets": deepcopy(self._kinetics_data),
            "options": opts,
        }

    def _accept_with_scope(self, scope: str) -> None:
        try:
            self.collect_result()
        except Exception as exc:
            QMessageBox.warning(self, "参数校验未通过", str(exc))
            return
        self.apply_scope = scope
        self.accept()


class ModelPrinciplesDialog(QDialog):
    """Transparent engineering reference viewer explaining every physical equation, model, and constant."""

    def __init__(
        self,
        lithology_library: dict[str, dict[str, Any]] | None = None,
        fluid_constants: dict[str, Any] | None = None,
        kinetic_presets: dict[str, dict[str, Any]] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("1D 盆地模拟 · 模型原理与计算过程查看器")
        self.resize(1040, 700)
        self._lib = build_lithology_library(lithology_library)
        self._consts = FluidRockConstants.from_dict(fluid_constants)
        self._kinetics = build_kinetic_presets(kinetic_presets)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        self.nav = QListWidget()
        self.nav.setFixedWidth(230)
        self.nav.setStyleSheet(
            "QListWidget { background: #F8FAFC; border: 1px solid #CBD5E1; padding: 6px; }"
            "QListWidget::item { padding: 8px 10px; margin: 1px 0; }"
            "QListWidget::item:selected { background: #DCEBF7; color: #164E74; font-weight: 600; }"
        )
        self.nav.addItems([
            "1. 埋藏回剥与压实/孔隙度模型",
            "2. 瞬态热传导与热导率校正",
            "3. 成熟度模型 (Easy%Ro)",
            "4. 干酪根生排烃动力学",
            "5. 1D 古压力与水力破裂模型",
            "6. 郭小文生油/生气增压解析模型",
        ])
        splitter.addWidget(self.nav)

        self.stack = QStackedWidget()
        splitter.addWidget(self.stack)

        self.stack.addWidget(self._page_compaction())
        self.stack.addWidget(self._page_thermal())
        self.stack.addWidget(self._page_maturity())
        self.stack.addWidget(self._page_kinetics())
        self.stack.addWidget(self._page_overpressure())
        self.stack.addWidget(self._page_guo_overpressure())

        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)

        close_row = QHBoxLayout()
        close_row.addStretch()
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)
        self.screen_guard = WindowBoundsGuard(self)

    @staticmethod
    def _html_box(html: str) -> QTextBrowser:
        box = QTextBrowser()
        box.setOpenExternalLinks(False)
        box.setHtml(
            "<style>"
            "body { font-family: 'Microsoft YaHei UI', sans-serif; color: #1E293B; font-size: 13px; line-height: 1.55; }"
            "h2 { color: #1E3A5F; border-bottom: 1px solid #CBD5E1; padding-bottom: 4px; margin-top: 4px; }"
            "h3 { color: #2563EB; margin-top: 12px; }"
            ".eq { background: #F1F5F9; border-left: 3px solid #28648A; padding: 8px 12px; font-family: 'Consolas', monospace; margin: 6px 0; }"
            "table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 12px; }"
            "th, td { border: 1px solid #CBD5E1; padding: 4px 8px; text-align: right; }"
            "th { background: #E8EEF4; color: #1E3A5F; text-align: center; }"
            "td.left { text-align: left; }"
            "</style>" + html
        )
        return box

    def _page_compaction(self) -> QWidget:
        rows = "".join(
            f"<tr><td class='left'>{name} ({LITHOLOGY_CN_NAMES[name]})</td>"
            f"<td>{self._lib[name].phi0:.2f}</td>"
            f"<td>{self._lib[name].compaction_k:.2f}</td>"
            f"<td>{self._lib[name].rho_matrix:.0f}</td>"
            f"<td>{self._lib[name].beta_stress_for(self._consts.rho_water_ref, self._consts.gravity):.3e}</td></tr>"
            for name in LITHOLOGY_ORDER
        )
        html = f"""
        <h2>1. 埋藏回剥与不可逆有效应力压实模型</h2>
        <h3>1.1 固体骨架守恒与 0 Ma 厚度标定</h3>
        <p>采用 BasinMod 标准的固体颗粒厚度守恒方法。沉积事件 (F) 按起始年龄自老至新沉积，剥蚀事件 (E) 剥除上覆对应固体骨架厚度；
        初始固体骨架厚度由 Athy 深度压实解析积分估算，再通过 2~3 次不动点迭代标定，使 0 Ma 模拟厚度与现今钻遇厚度误差 &lt; 0.4 m。</p>
        <div class='eq'>h_solid = ∫(z_top → z_bot) [1 - φ0 · exp(-k · z)] dz = Δz + (φ0 / k) · (e^(-k·z_bot) - e^(-k·z_top))</div>
        <h3>1.2 不可逆最大有效应力压实（支持超压抑制与剥蚀不回弹）</h3>
        <p>压实由历史最大垂向有效应力 σ_eff,max 控制。当发生欠压实超压时，有效应力 σ_eff = σ_v - P_p 减小，孔隙度压实减缓；
        当发生抬升剥蚀时，σ_eff 下降但 σ_eff,max 保持不变，保证机械压实的不可逆性。</p>
        <div class='eq'>σ_eff = max(σ_v - P_p, 0)<br>σ_eff,max(t) = max(σ_eff,max(t - Δt), σ_eff(t))<br>φ(t) = φ0 · exp(-β · σ_eff,max(t))</div>
        <p>有效应力压缩系数 β 与 Athy 深度压实系数 k 的静水压一致换算关系：</p>
        <div class='eq'>β = (k / 1000) / [(1 - 0.5·φ0) · (ρ_m - ρ_w) · g]</div>
        <h3>1.3 当前 8 端元岩性压实参数</h3>
        <table><tr><th>岩性端元</th><th>φ0</th><th>Athy k (1/km)</th><th>骨架密度 (kg/m³)</th><th>有效应力 β (Pa⁻¹)</th></tr>{rows}</table>
        """
        return self._html_box(html)

    def _page_thermal(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        c = self._consts
        html = f"""
        <h2>2. 瞬态 1D 热传导与 Sekiguchi 热导率校正</h2>
        <h3>2.1 瞬态有限体积热传导方程</h3>
        <div class='eq'>[(1 - φ)·ρ_m·c_pm + φ·ρ_w·c_pw] · ∂T/∂t = ∂/∂z (k_bulk(φ, T) · ∂T/∂z) + Q_rad</div>
        <p>采用全隐式三对角求解（<code>scipy.linalg.solve_banded</code>）加 Picard 非线性迭代；顶界为古地表温度 Dirichlet 边界 T(0,t)=SWIT(t)，底界为基底热流 Neumann 边界。</p>
        <h3>2.2 Sekiguchi (1984) 骨架热导率温度校正与 Deming &amp; Chapman 孔隙水校正</h3>
        <div class='eq'>k_m(T) = k_m_inf + (k_20 - k_m_inf) · (1/T_K - 1/T_m) / (1/T_0 - 1/T_m)<br>
        当前常数：T_0 = {c.sekiguchi_t0_k:.2f} K, T_m = {c.sekiguchi_tm_k:.1f} K, k_m_inf = {c.sekiguchi_km:.4f} W/(m·K)<br>
        k_w(T) = 0.5648 + 1.878×10<sup>-3</sup>·T_C - 7.231×10<sup>-6</sup>·T_C<sup>2</sup><br>
        k_bulk = k_m(T)<sup>(1 - φ)</sup> · k_w(T)<sup>φ</sup></div>
        """
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.addWidget(self._html_box(html))
        canvas = FigureCanvasQTAgg(build_conductivity_preview_figure(self._lib, self._consts, dpi=100))
        canvas.setMinimumHeight(250)
        splitter.addWidget(canvas)
        splitter.setSizes([310, 280])
        layout.addWidget(splitter)
        return w

    def _page_maturity(self) -> QWidget:
        rows = "".join(
            f"<tr><td>{i + 1}</td><td>{e:.0f}</td><td>{w:.2f}</td></tr>"
            for i, (e, w) in enumerate(zip(EASY_RO_E_KCAL, EASY_RO_WEIGHTS))
        )
        html = f"""
        <h2>3. 有机质成熟度模型：Sweeney &amp; Burnham (1990) Easy%Ro</h2>
        <p>本模块内置国际通用标准 <b>Easy%Ro</b>（20 组平行一级 Arrhenius 化学动力学反应），每个时间步内采用 8 子步中点积分，保证剧烈升温或冷却阶段无条件稳定。</p>
        <div class='eq'>dx_i / dt = -A · exp(-E_i / (R · T(t))) · x_i ,   A = {EASY_RO_A_SEC:.2e} s⁻¹<br>
        F(t) = Σ w_i · (1 - x_i(t))<br>
        Easy%Ro (%) = exp(-1.6 + 3.7 · F(t))</div>
        <p><b>成熟度划分参考：</b> &lt;0.5% 未熟 | 0.5~0.7% 早熟 | 0.7~1.0% 主生油窗 | 1.0~1.3% 晚生油 | 1.3~2.0% 湿气/凝析油 | &gt;2.0% 干气。</p>
        <p><i>说明：当前版本采用 Easy%Ro 作为标准成熟度标尺；架构上独立封装在 <code>kinetics.py</code> 中，可随时扩展 Easy%RoDL / Basin%Ro 等模型。</i></p>
        <h3>Easy%Ro 20 组平行反应活化能分布表</h3>
        <table><tr><th>通道 #</th><th>活化能 E (kcal/mol)</th><th>化学计量权重 w</th></tr>{rows}</table>
        """
        return self._html_box(html)

    def _page_kinetics(self) -> QWidget:
        blocks = []
        for name, preset in self._kinetics.items():
            pairs = "，".join(f"{e:g} ({w:.2f})" for e, w in zip(preset.e_kcal, preset.weights))
            blocks.append(
                f"<tr><td class='left'><b>{name}</b></td>"
                f"<td>{preset.freq_a_sec:.2e}</td>"
                f"<td>{preset.default_hi:g}</td>"
                f"<td>{preset.oil_fraction:.2f}</td>"
                f"<td>{preset.rho_kerogen:g} / {preset.rho_hc:g}</td>"
                f"<td class='left'>{pairs}</td></tr>"
            )
        html = f"""
        <h2>4. 干酪根生烃、排烃与生烃增压源项 (Burnham '89)</h2>
        <h3>4.1 转化率 TR 与累计生烃量</h3>
        <div class='eq'>TR(t) = Σ w_i · (1 - x_i(t))<br>
        Gen(t) = TR(t) · HI  [mg HC / g TOC]<br>
        Rate(t) = (ΔTR · HI) / Δt  [mg HC / (g TOC · Ma)]</div>
        <h3>4.2 孔隙饱和度阈值排烃模型</h3>
        <p>先将生成烃换算为每立方米岩石中的流体体积 V_hc，当超过孔隙排烃饱和度阈值 S_exp·φ 时发生排烃：</p>
        <div class='eq'>m_hc = (1 - φ)·ρ_m · (TOC/100) · (Gen × 10⁻³)  [kg HC / m³ rock]<br>
        V_expelled = max(m_hc / ρ_hc - φ · S_exp, 0)</div>
        <h3>4.3 生烃增压流体体积膨胀源项 Q_hc</h3>
        <p>固体干酪根（密度 ρ_k）裂解为低密度流体烃（密度 ρ_hc）产生的净体积膨胀率直接耦合进入 1D 古压力扩散方程：</p>
        <div class='eq'>Q_hc = (Δm_hc / Δt_sec) · (1 / ρ_hc - 1 / ρ_kerogen)  [s⁻¹]</div>
        <h3>当前已加载动力学方案参数表</h3>
        <table>
        <tr><th>方案名称</th><th>指前因子 A (s⁻¹)</th><th>默认 HI</th><th>油气比</th><th>ρ_k / ρ_hc</th><th>活化能 E (权重)</th></tr>
        {''.join(blocks)}
        </table>
        """
        return self._html_box(html)

    def _page_overpressure(self) -> QWidget:
        c = self._consts
        html = f"""
        <h2>5. 1D 古压力扩散、水力破裂与成因分解模型</h2>
        <h3>5.1 隐式 1D 剩余孔隙压力（超压）扩散方程</h3>
        <div class='eq'>S_total · ∂(ΔP)/∂t = ∂/∂z [ (k(φ) / μ(T, S)) · ∂(ΔP)/∂z ] + S_comp · ∂σ_hydro/∂t + Q_hc</div>
        <p>其中：</p>
        <ul>
          <li>总储水率 <code>S_total = φ·c_w + S_comp</code>，加载期 <code>S_comp = [φ/(1-φ)]·β</code>，剥蚀卸载期乘以弹性卸载比 <code>{c.unload_compaction_ratio:g}</code>；</li>
          <li>渗透率 <code>log10(k) = log10(k_ref) + slope · (φ - φ_ref)</code>，多岩性互层垂向有效渗透率采用<b>调和平均</b>（反映泥页岩/蒸发岩隔层串联封堵效应）；</li>
          <li>地层水粘度 <code>μ(T, S)</code> 采用 <b>Batzle &amp; Wang (1992)</b> 盐水经验式；</li>
          <li>顶界为自由排水边界 ΔP(0, t) = 0。</li>
        </ul>
        <h3>5.2 水力微破裂泄压上限</h3>
        <p>当计算超压超过水力破裂压力上限 <code>ΔP_max = f_frac · σ_v - P_hydro</code> 时，触发微破裂增渗迭代（渗透率放大 {c.fracture_perm_multiplier:g}×）并将超压钳位在破裂压力以内。</p>
        <h3>5.3 超压成因分解（总超压 vs 纯欠压实）</h3>
        <p>每个时间步并行求解两套压力场：<b>纯欠压实场</b>（Q_hc = 0）与<b>总耦合场</b>（含 Q_hc），两者之差即为生烃增压增量，在图 04 中直观对比。</p>
        """
        return self._html_box(html)

    def _page_guo_overpressure(self) -> QWidget:
        html = """
        <h2>6. 郭小文生油/生气增压定量化评价模型</h2>
        <p>在相同深度与正常压实状态对比基准下，基于<b>质量守恒、孔隙体积守恒与流体统一压力系统</b>建立的解析生烃增压模型，支持生油、生气（含原油二次裂解）及幕式排烃评价。</p>
        <h3>6.1 第二章：Ⅰ型干酪根生油增压模型</h3>
        <p>排烃前生油增压方程（式 2-23，其中 A = HI/1000，D = ρ_k / ρ_o，α 为石油残留系数）：</p>
        <div class='eq'>ΔP = [ A·F·M_k · (α·D·(1 - P_h·C_o) - 1) ] / [ C_w·V_w1·ρ_k + (1 - A·F)·C_k·M_k + α·A·F·M_k·D·C_o ]</div>
        <p>发生排烃后支持两种情景：<b>情形 A（式 2-27）</b>排烃后孔隙度保持不变；<b>情形 B（式 2-29）</b>上覆地层压实闭合前期消耗的干酪根空间。</p>
        <h3>6.2 第四章：Ⅲ型及含油裂解统一生气增压模型</h3>
        <p>先扣除甲烷在原油与地层水中的溶解量 M_gs = M_o·S_go + V_w1·ρ_w·S_gw，得到游离气残留质量 M_gr = β·(M_g - M_gs)；结合实际气体状态方程与 Standing (1952) 压缩因子 Z_D = 0.2173·a·(P_h + P) + b，得到闭式一元二次方程（式 4-20 ~ 4-24）：</p>
        <div class='eq'>A·(P_h + P)² - B·(P_h + P) - C = 0  ⇒  P = [ B + √(B² + 4·A·C) ] / (2·A) - P_h</div>
        <p>当游离气质量 M_gr = 0 时，C = 0，该方程严格退化为第二章生油增压公式。默认开启幕式水力破裂排烃（情形 A，可在「郭小文生烃增压模型」参数页自定义破裂触发压力系数 PC_破裂 与排烃后再封闭压力系数 PC_再封闭，默认 2.0 → 1.2，亦支持按固定残余超压 MPa 泄压），干酪根质量浓度 M_k 按干岩石骨架质量 (1 - φ)·ρ_m·TOC·k_OM 计算，排烃后按情形 A/B（式 4-25 ~ 4-49，含 R_o ≥ 2.0% 原油完全裂解判据）继续计算再生烃增压。</p>
        <h3>6.3 构造排烃与古压力包裹体单向泄压约束</h3>
        <p>支持按目标层位录入流体包裹体古压力或已知构造活动期（单点瞬时或起止时间窗口）：仅当该时刻计算压力 <b>大于</b> 目标古压力时触发单向构造泄压，按指定油气排出策略（默认气优先排出，可选按体积比例同排或仅排游离气）反算新的残留油气质量并继续演化；抬升剥蚀期自动强制按情形 A 保持孔隙度，避免虚假压实闭合；若计算压力低于实测古压力，则拒绝硬抬高压力并在诊断表中提示残差，同时保留无构造排烃理论曲线供双线对比。</p>
        """
        return self._html_box(html)
