"""Compact BasinMod 1-D style launcher/control bar for 1D Basin Modeling."""
from __future__ import annotations

import codecs
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from PySide6.QtCore import QPointF, QProcess, QProcessEnvironment, QSize, Qt, QTimer, QUrl, Signal
from shiboken6 import isValid
from PySide6.QtGui import QAction, QBrush, QColor, QDesktopServices, QFont, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMenu,
    QMenuBar,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..runtime import application_root, worker_command
from ..ui_style import cleanup_dialog
from .dialogs import DefaultParametersDialog, ModelPrinciplesDialog
from .editors import (
    LithologyMixDialog,
    PaleoPressureDialog,
    StratigraphyDialog,
    ThermalOptionsDialog,
    TwoColumnCalibrationDialog,
)
from .graph_dialogs import (
    BasinCustomGraphView,
    BurialHistoryDialog,
    XvsDepthDialog,
    XvsTimeDialog,
)
from .inversion_dialog import ThermalCalibrationInversionDialog
from .service import (
    benchmark_test_well_payload,
    blank_well_payload,
    build_model_config,
    default_global_defaults,
    export_blank_excel_template,
    export_excel_workbook,
    load_basin_excel,
    load_observed_bht,
    load_simulation_bundle,
    normalize_global_defaults,
    normalize_payload,
    normalize_project_state,
)


def _draw_tool_icon(kind: str) -> QIcon:
    """Draw crisp 30x26 BasinMod-inspired vector icons without external image assets."""
    pix = QPixmap(32, 28)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    if kind == "open":
        p.setBrush(QColor("#FACC15"))
        p.setPen(QPen(QColor("#854D0E"), 1.3))
        p.drawRoundedRect(3, 8, 24, 16, 2, 2)
        p.drawRoundedRect(3, 5, 11, 5, 1.5, 1.5)
        p.setBrush(QColor("#FEF08A"))
        p.drawPolygon(QPolygonF([QPointF(6, 12), QPointF(29, 12), QPointF(26, 24), QPointF(3, 24)]))
    elif kind == "save":
        p.setBrush(QColor("#2563EB"))
        p.setPen(QPen(QColor("#1E3A8A"), 1.3))
        p.drawRoundedRect(5, 3, 22, 22, 2, 2)
        p.setBrush(QColor("#F8FAFC"))
        p.drawRect(9, 4, 14, 8)
        p.setBrush(QColor("#DBEAFE"))
        p.drawRect(8, 15, 16, 9)
    elif kind == "strat":
        colors = ("#4ADE80", "#FACC15", "#60A5FA", "#F59E0B")
        p.setPen(QPen(QColor("#1E293B"), 1.0))
        for i, col in enumerate(colors):
            y0 = 4 + i * 5
            p.setBrush(QColor(col))
            poly = QPolygonF([
                QPointF(3, y0),
                QPointF(15, y0 + 1),
                QPointF(29, y0 + 5),
                QPointF(29, y0 + 10),
                QPointF(15, y0 + 6),
                QPointF(3, y0 + 5),
            ])
            p.drawPolygon(poly)
    elif kind == "lith_mix":
        p.setPen(QPen(QColor("#1E293B"), 1.0))
        p.setBrush(QColor("#F2CF59"))
        p.drawRect(3, 4, 12, 8)
        p.setBrush(QColor("#6C7D8C"))
        p.drawRect(15, 4, 14, 8)
        p.setBrush(QColor("#5AA9E6"))
        p.drawRect(3, 12, 16, 6)
        p.setBrush(QColor("#D99B52"))
        p.drawRect(19, 12, 10, 6)
        p.setBrush(QColor("#EF8A8B"))
        p.drawRect(3, 18, 10, 6)
        p.setBrush(QColor("#7F6CC4"))
        p.drawRect(13, 18, 16, 6)
    elif kind == "heat_flow":
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#64748B"), 1.1))
        p.drawRect(3, 3, 26, 22)
        p.setPen(QPen(QColor("#DC2626"), 2.0))
        p.drawPolyline(QPolygonF([QPointF(5, 20), QPointF(11, 10), QPointF(18, 8), QPointF(27, 13)]))
        p.setBrush(QColor("#DC2626"))
        for x, y in ((5, 20), (11, 10), (18, 8), (27, 13)):
            p.drawEllipse(QPointF(x, y), 2.0, 2.0)
    elif kind == "ro":
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#64748B"), 1.1))
        p.drawRect(3, 3, 26, 22)
        p.setPen(QPen(QColor("#0F766E"), 1.5))
        p.drawPolyline(QPolygonF([QPointF(7, 5), QPointF(12, 13), QPointF(21, 21), QPointF(26, 23)]))
        p.setBrush(QColor("#E11D48"))
        p.setPen(QPen(QColor("#0F172A"), 0.8))
        for x, y in ((9, 8), (13, 14), (19, 19), (24, 22)):
            p.drawEllipse(QPointF(x, y), 2.2, 2.2)
    elif kind == "bht":
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#64748B"), 1.1))
        p.drawRect(3, 3, 26, 22)
        p.setPen(QPen(QColor("#EA580C"), 1.6))
        p.drawLine(6, 5, 26, 23)
        p.setBrush(QColor("#DC2626"))
        p.setPen(QPen(QColor("#7F1D1D"), 0.8))
        for x, y in ((11, 10), (17, 15), (23, 21)):
            poly = QPolygonF([QPointF(x, y - 2.6), QPointF(x + 2.6, y), QPointF(x, y + 2.6), QPointF(x - 2.6, y)])
            p.drawPolygon(poly)
    elif kind == "stdbhist":
        p.setBrush(QColor("#E0F2FE"))
        p.setPen(QPen(QColor("#334155"), 1.1))
        p.drawRect(3, 3, 21, 22)
        p.setBrush(QColor("#86EFAC"))
        p.drawPolygon(QPolygonF([QPointF(3, 5), QPointF(15, 16), QPointF(24, 13), QPointF(24, 21), QPointF(15, 24), QPointF(3, 11)]))
        p.setBrush(QColor("#FDE047"))
        p.drawPolygon(QPolygonF([QPointF(3, 11), QPointF(15, 24), QPointF(24, 21), QPointF(24, 25), QPointF(3, 25)]))
        p.setPen(QPen(QColor("#1E3A5F"), 1.2))
        p.drawPolyline(QPolygonF([QPointF(3, 5), QPointF(15, 16), QPointF(24, 13)]))
        p.setBrush(QColor("#F97316"))
        p.drawRect(26, 3, 4, 22)
    elif kind == "xvtime":
        p.setBrush(QColor("#F8FAFC"))
        p.setPen(QPen(QColor("#334155"), 1.1))
        p.drawRect(3, 2, 26, 17)
        p.setPen(QPen(QColor("#DC2626"), 1.8))
        p.drawPolyline(QPolygonF([QPointF(5, 16), QPointF(10, 11), QPointF(17, 7), QPointF(27, 5)]))
        p.setPen(QColor("#B91C1C"))
        f = QFont("Consolas", 8, QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(3, 19, 26, 9, Qt.AlignmentFlag.AlignCenter, "T")
    elif kind == "calibrate":
        p.setBrush(QColor("#FFFFFF"))
        p.setPen(QPen(QColor("#64748B"), 1.1))
        p.drawRect(3, 3, 26, 22)
        p.setPen(QPen(QColor("#94A3B8"), 1.1, Qt.PenStyle.DashLine))
        p.drawPolyline(QPolygonF([QPointF(6, 7), QPointF(14, 15), QPointF(26, 22)]))
        p.setPen(QPen(QColor("#0F766E"), 2.0))
        p.drawPolyline(QPolygonF([QPointF(6, 5), QPointF(15, 13), QPointF(26, 19)]))
        p.setBrush(QColor("#E11D48"))
        p.setPen(QPen(QColor("#0F172A"), 0.8))
        for x, y in ((10, 9), (16, 14), (23, 18)):
            p.drawEllipse(QPointF(x, y), 2.1, 2.1)
    elif kind == "xvdepth":
        p.setBrush(QColor("#F8FAFC"))
        p.setPen(QPen(QColor("#334155"), 1.1))
        p.drawRect(3, 3, 20, 22)
        p.setPen(QPen(QColor("#DC2626"), 1.8))
        p.drawPolyline(QPolygonF([QPointF(6, 5), QPointF(10, 12), QPointF(17, 19), QPointF(21, 23)]))
        p.setPen(QColor("#B91C1C"))
        f = QFont("Consolas", 8, QFont.Weight.Bold)
        p.setFont(f)
        p.drawText(23, 3, 9, 22, Qt.AlignmentFlag.AlignCenter, "D")

    p.end()
    return QIcon(pix)


class BasinModelingPanel(QWidget):
    """BasinMod 1-D compact control strip window; spreadsheet editors & graph dialogs open on demand."""

    resultReady = Signal(str, dict)
    stateChanged = Signal()

    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.process: QProcess | None = None
        self.completed: dict[str, Any] | None = None
        self.cancelled = False
        self.worker_error = ""
        self.pending = ""
        self.stderr = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self.last_run_dir: Path | None = None
        self._last_run_signature: str = ""
        self._pending_graph_request: tuple[str, dict[str, Any]] | None = None
        self._last_graph_options: dict[str, dict[str, Any]] = {}

        # Multi-well project state + global defaults + active well payload
        self.global_defaults: dict[str, Any] = default_global_defaults()
        self.wells: dict[str, dict[str, Any]] = {}
        self.active_well_name: str = ""
        self._current_payload: dict[str, Any] = benchmark_test_well_payload(self.global_defaults)

        self.setMinimumSize(0, 0)
        root = QVBoxLayout(self)
        root.setProperty("preserveMargins", True)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # 1. Exact 6 top-level menus requested by user
        self.menubar = QMenuBar(self)
        self.menubar.setNativeMenuBar(False)
        self._build_menus()
        root.addWidget(self.menubar)

        # 2. Compact single-row BasinMod icon+text shortcut strip
        strip = QFrame()
        strip.setObjectName("basinStrip")
        strip.setStyleSheet(
            "#basinStrip { background: #F8FAFC; border-bottom: 1px solid #CBD5E1; }"
        )
        strip_layout = QHBoxLayout(strip)
        strip_layout.setProperty("preserveMargins", True)
        strip_layout.setContentsMargins(6, 4, 6, 4)
        strip_layout.setSpacing(3)

        self.tool_buttons: dict[str, QToolButton] = {}

        def add_tool(key: str, label: str, icon_kind: str, tooltip: str, callback) -> QToolButton:
            btn = QToolButton()
            btn.setText(label)
            btn.setIcon(_draw_tool_icon(icon_kind))
            btn.setIconSize(QSize(30, 26))
            btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            btn.setToolTip(tooltip)
            btn.setFixedSize(82, 66)
            btn.setStyleSheet(
                "QToolButton { background: transparent; border: 1px solid transparent; border-radius: 4px; "
                "padding: 3px 2px; font-size: 11px; color: #1E293B; }"
                "QToolButton:hover { background: #E2EEF8; border-color: #93C5FD; }"
                "QToolButton:pressed { background: #BFDBFE; }"
                "QToolButton:disabled { color: #94A3B8; }"
            )
            btn.clicked.connect(lambda checked=False: callback())
            strip_layout.addWidget(btn)
            self.tool_buttons[key] = btn
            return btn

        def add_sep() -> None:
            line = QFrame()
            line.setFrameShape(QFrame.Shape.VLine)
            line.setStyleSheet("color: #CBD5E1;")
            line.setFixedHeight(48)
            strip_layout.addWidget(line)

        # Input group (exact user order)
        add_tool("open", "导入/打开", "open", "导入 Excel（地层/Ro/BHT）或切换项目井", self.choose_excel_file)
        add_tool("save", "保存", "save", "保存当前井盆地模拟配置到项目对象树", self.save_current_well_to_project)
        add_sep()
        add_tool("strat", "地层表\n(Strat)", "strat", "编辑地层、剥蚀、岩性与烃源岩表（支持多行多列复制粘贴）", self.open_stratigraphy_dialog)
        add_tool("lith_mix", "岩性配比\n(Lith Mix)", "lith_mix", "编辑各层 BasinMod 8 端元岩性配比（支持多行多列复制粘贴）", self.open_lithology_mix_dialog)
        add_tool("heat_flow", "热流史/SWIT", "heat_flow", "编辑基底热流史与古地表温度 SWIT", self.open_heat_flow_dialog)
        add_tool("ro", "实测Ro", "ro", "编辑实测镜质体反射率 Ro 标定数据", self.open_measured_ro_dialog)
        add_tool("bht", "实测地温BHT", "bht", "编辑实测井底温度 BHT 标定数据", self.open_measured_bht_dialog)
        add_tool("paleo_p", "古压力/\n构造排烃", "bht", "录入包裹体古压力标定点与构造排烃泄压约束事件", self.open_paleo_pressure_dialog)
        add_sep()
        add_tool("calibrate", "标定反演", "calibrate", "根据实测 Ro / BHT 自动反算古热流史或剥蚀厚度（3 种约束模式）", self.open_inversion_dialog)
        add_sep()
        # Graph group (exact user order)
        add_tool("stdbhist", "标准埋藏史\n(StdBhist)", "stdbhist", "设置并绘制 1D 埋藏史、等温线、成熟度与云图", self.open_burial_history_dialog)
        add_tool("xvtime", "参数-时间\n(XvTime)", "xvtime", "设置并绘制一个或多个参数随地质时间演化曲线", self.open_x_vs_time_dialog)
        add_tool("xvdepth", "参数-深度\n(XvDepth)", "xvdepth", "设置并绘制一个或多个参数随深度剖面（含 Ro/BHT 标定）", self.open_x_vs_depth_dialog)
        strip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        strip.setFixedHeight(78)
        strip_layout.addStretch()
        root.addWidget(strip)

        # 3. Compact status bar
        status_frame = QFrame()
        status_frame.setObjectName("basinStatusBar")
        status_frame.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        status_frame.setFixedHeight(32)
        status_frame.setStyleSheet("#basinStatusBar { background: #EEF2F6; border-top: 1px solid #CBD5E1; }")
        status_row = QHBoxLayout(status_frame)
        status_row.setProperty("preserveMargins", True)
        status_row.setContentsMargins(10, 4, 10, 4)
        status_row.setSpacing(8)

        self.well_badge = QLabel("当前井：基准测试井")
        self.well_badge.setObjectName("statusMessage")
        self.well_badge.setStyleSheet("color: #1E3A5F; font-weight: 700; font-size: 11px;")
        status_row.addWidget(self.well_badge)

        self.status = QLabel("就绪：编辑数据后点击右侧绘图按钮将自动完成 1D 正演并出图。")
        self.status.setObjectName("statusMessage")
        self.status.setStyleSheet("color: #334155; font-size: 11px;")
        status_row.addWidget(self.status, 1)

        self.cancel_button = QPushButton("停止计算")
        self.cancel_button.setEnabled(False)
        self.cancel_button.setVisible(False)
        self.cancel_button.setMinimumHeight(20)
        self.cancel_button.clicked.connect(self.stop)
        status_row.addWidget(self.cancel_button)

        self.scope_badge = QLabel("默认参数：项目全局默认")
        self.scope_badge.setObjectName("statusMessage")
        self.scope_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.scope_badge.setStyleSheet(
            "background: #E2E8F0; color: #334155; border-radius: 3px; padding: 1px 7px; font-size: 11px;"
        )
        status_row.addWidget(self.scope_badge)
        root.addWidget(status_frame)
        root.addStretch(1)
        self.menubar.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.menubar.setFixedHeight(28)

        self._refresh_header_and_badges()

    # ---- Top Menu Bar (文件 / 输入 / 模型与默认参数 / 绘图 / 报告/导出 / 帮助) ----
    def _build_menus(self) -> None:
        # 1. 文件
        self.file_menu = self.menubar.addMenu("文件(&F)")
        self.well_select_menu = self.file_menu.addMenu("选择项目树中的井")
        self.well_select_menu.aboutToShow.connect(self._populate_well_select_menu)
        self._add_action(self.file_menu, "新建独立盆模井…", self.create_new_well_interactive)
        self._add_action(self.file_menu, "重命名当前盆模井…", self._rename_active_well_interactive)
        self.file_menu.addSeparator()
        self._add_action(self.file_menu, "导入 Excel (地层/Ro/BHT)…", self.choose_excel_file)
        self._add_action(self.file_menu, "从项目井同步地层分层…", self.choose_sync_formations_from_project_well)
        self._add_action(self.file_menu, "从项目井库导入实测 BHT / Ro…", self.import_calibration_from_well_library)
        self._add_action(self.file_menu, "导出空白 Excel 输入模板…", self.choose_export_template)
        self._add_action(self.file_menu, "载入基准测试井样例", self.load_benchmark_preset)
        self.file_menu.addSeparator()
        self._add_action(self.file_menu, "保存到项目树", self.save_current_well_to_project)

        # 2. 输入
        m_input = self.menubar.addMenu("输入(&I)")
        self._add_action(m_input, "地层表 (Strat)…", self.open_stratigraphy_dialog)
        self._add_action(m_input, "岩性配比 (Lith Mix)…", self.open_lithology_mix_dialog)
        self._add_action(m_input, "热流史与古地表温度 (Heat Flow / SWIT)…", self.open_heat_flow_dialog)
        self._add_action(m_input, "实测 Ro 标定数据 (Measured Ro)…", self.open_measured_ro_dialog)
        self._add_action(m_input, "实测地温 BHT (Measured BHT)…", self.open_measured_bht_dialog)
        self._add_action(m_input, "古压力与构造排烃约束点 (Paleo-Pressure)…", self.open_paleo_pressure_dialog)

        # 3. 模型与默认参数
        m_params = self.menubar.addMenu("模型与默认参数(&P)")
        self._add_action(m_params, "计算选项与热导率/求解器设置 (Calc Ops)…", lambda: self.open_default_parameters_dialog(3))
        self._add_action(m_params, "8 端元岩性物性库 (Mix Param)…", lambda: self.open_default_parameters_dialog(0))
        self._add_action(m_params, "流体与岩石力学常数…", lambda: self.open_default_parameters_dialog(1))
        self._add_action(m_params, "干酪根动力学参数库…", lambda: self.open_default_parameters_dialog(2))
        self._add_action(m_params, "郭小文生烃增压模型设置…", lambda: self.open_default_parameters_dialog(4))
        m_params.addSeparator()
        self._add_action(m_params, "将当前井参数设为项目全局默认", self.promote_current_to_global_defaults)
        self._add_action(m_params, "恢复 BasinMod 标准默认参数", self.reset_current_to_standard_defaults)
        m_params.addSeparator()
        self._add_action(m_params, "热史与剥蚀自动反演标定 (Ro / BHT)…", self.open_inversion_dialog)
        self._add_action(m_params, "立即运行 1D 耦合正演计算", self.start_simulation)
        self._add_action(m_params, "停止当前计算", self.stop)

        # 4. 绘图
        m_graph = self.menubar.addMenu("绘图(&G)")
        self._add_action(m_graph, "标准/云图埋藏史 (StdBhist)…", self.open_burial_history_dialog)
        self._add_action(m_graph, "参数随时间变化 (XvTime)…", self.open_x_vs_time_dialog)
        self._add_action(m_graph, "参数随深度变化 (XvDepth)…", self.open_x_vs_depth_dialog)
        m_graph.addSeparator()
        self._add_action(m_graph, "打开综合成果总览窗口（4图 + 校验表）", self.open_full_result_dashboard)

        # 5. 报告/导出
        m_report = self.menubar.addMenu("报告/导出(&R)")
        self._add_action(m_report, "查看 0 Ma 厚度与 Ro/BHT 校验报告", self.open_summary_report)
        self._add_action(m_report, "导出综合 Excel 成果簿 (.xlsx)…", self.choose_export_excel)
        self._add_action(m_report, "将地层分层写回项目井（测井成图）…", self.push_formations_to_project_well)
        self._add_action(m_report, "将模拟曲线写回项目井库对比…", self.register_last_run_to_well_library)
        self._add_action(m_report, "导出当前配置快照 (YAML/JSON)…", self.choose_export_config)
        m_report.addSeparator()
        self._add_action(m_report, "打开成果目录", self.open_last_output)

        # 6. 帮助
        m_help = self.menubar.addMenu("帮助(&H)")
        self._add_action(m_help, "模型原理与计算过程查看器（压实/热导率/Ro/生烃/超压）…", self.open_model_principles_dialog)

    def _add_action(self, menu: QMenu, text: str, callback) -> QAction:
        act = QAction(text, self)
        act.triggered.connect(lambda checked=False: callback())
        menu.addAction(act)
        return act

    def _populate_well_select_menu(self) -> None:
        self.well_select_menu.clear()
        lib_wells = [w["name"] for w in getattr(self.owner, "library", None).wells] if hasattr(self.owner, "library") else []
        standalone_wells = [name for name in self.wells if name not in lib_wells]

        if lib_wells:
            hdr = self.well_select_menu.addAction("— 项目测井库中的井 —")
            hdr.setEnabled(False)
            for name in lib_wells:
                suffix = "  [已建盆模]" if name in self.wells else ""
                act = self.well_select_menu.addAction(f"{name}{suffix}")
                act.setCheckable(True)
                act.setChecked(name == self._current_payload.get("well_name"))
                act.triggered.connect(lambda _c=False, wname=name: self.open_well(wname, create_if_missing=True))

        if standalone_wells:
            if lib_wells:
                self.well_select_menu.addSeparator()
            hdr2 = self.well_select_menu.addAction("— 1D盆地模拟独立井 —")
            hdr2.setEnabled(False)
            for name in standalone_wells:
                act = self.well_select_menu.addAction(name)
                act.setCheckable(True)
                act.setChecked(name == self._current_payload.get("well_name"))
                act.triggered.connect(lambda _c=False, wname=name: self.open_well(wname, create_if_missing=False))

        if not lib_wells and not standalone_wells:
            empty = self.well_select_menu.addAction("（项目中尚无井，请新建或导入 Excel）")
            empty.setEnabled(False)

    # ---- Payload / State Sync ----
    def _payload_signature(self, payload: dict[str, Any]) -> str:
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, allow_nan=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _refresh_header_and_badges(self) -> None:
        wname = self._current_payload.get("well_name", "未命名井")
        ev_n = len(self._current_payload.get("events", []))
        ro_n = len(self._current_payload.get("observed_ro", []))
        bht_n = len(self._current_payload.get("observed_bht", []))
        pp_n = len(self._current_payload.get("paleo_pressure_points", []))
        extra_pp = f" · {pp_n}古压" if pp_n else ""
        self.well_badge.setText(f"当前井：{wname} ({ev_n}层 · {ro_n}Ro · {bht_n}BHT{extra_pp})")

        # Update parent dialog title when hosted in module_dialogs[9]
        parent = self.parentWidget()
        if isinstance(parent, QDialog):
            parent.setWindowTitle(f"{wname} : 1D盆地模拟 (BasinMod 1-D)")

        is_default = (
            self._current_payload.get("lithology_library") == self.global_defaults["lithology_library"]
            and self._current_payload.get("fluid_constants") == self.global_defaults["fluid_constants"]
            and self._current_payload.get("kinetic_presets") == self.global_defaults["kinetic_presets"]
        )
        if is_default:
            self.scope_badge.setText("默认参数：项目全局默认")
            self.scope_badge.setStyleSheet(
                "background: #E2E8F0; color: #334155; border-radius: 3px; padding: 1px 7px; font-size: 11px;"
            )
        else:
            self.scope_badge.setText("默认参数：当前井已自定义")
            self.scope_badge.setStyleSheet(
                "background: #FEF3C7; color: #92400E; border: 1px solid #F59E0B; border-radius: 3px; padding: 1px 7px; font-size: 11px; font-weight: 600;"
            )

    def collect_well_payload(self, *, strict: bool = False) -> dict[str, Any]:
        payload = normalize_payload(self._current_payload, self.global_defaults)
        if strict:
            build_model_config(payload)
        return payload

    def populate(self, cfg: dict[str, Any] | None) -> None:
        if self.process is not None:
            return
        state = normalize_project_state(cfg)
        self.global_defaults = deepcopy(state["global_defaults"])
        self.wells = deepcopy(state["wells"])
        self.active_well_name = state["active_well"]
        if self.active_well_name and self.active_well_name in self.wells:
            self._current_payload = deepcopy(self.wells[self.active_well_name])
        else:
            self._current_payload = benchmark_test_well_payload(self.global_defaults)
        self._last_run_signature = ""
        self._refresh_header_and_badges()

    def collect_state(self) -> dict[str, Any]:
        wells_copy = deepcopy(self.wells)
        active = self.active_well_name
        if active and active in wells_copy:
            cur = deepcopy(self._current_payload)
            cur["well_name"] = active
            wells_copy[active] = cur
        return {
            "active_well": active,
            "global_defaults": deepcopy(self.global_defaults),
            "wells": wells_copy,
        }

    def save_current_well_to_project(self, *, emit_signal: bool = True) -> str:
        payload = self.collect_well_payload(strict=False)
        name = payload["well_name"]
        if self.active_well_name and self.active_well_name != name and self.active_well_name in self.wells and name not in self.wells:
            self.wells.pop(self.active_well_name, None)
        self.wells[name] = deepcopy(payload)
        self.active_well_name = name
        self._current_payload = deepcopy(payload)
        self._refresh_header_and_badges()
        self.status.setText(f"已保存「{name}」至项目对象树。")
        if emit_signal:
            self.stateChanged.emit()
        return name

    def set_well_name(self, new_name: str) -> None:
        name = new_name.strip()
        if not name:
            return
        old = self._current_payload.get("well_name", "")
        self._current_payload["well_name"] = name
        if self.active_well_name == old and old in self.wells and name not in self.wells:
            self.wells[name] = self.wells.pop(old)
            self.active_well_name = name
        self._refresh_header_and_badges()

    def open_well(self, well_name: str, section: str = "", *, create_if_missing: bool = True) -> None:
        if self.process is not None:
            QMessageBox.information(self, "正在计算", "请等待当前模拟完成或先停止计算，再切换井。")
            return
        name = well_name.strip()
        if not name:
            return
        if self.active_well_name and self.active_well_name in self.wells:
            cur = deepcopy(self._current_payload)
            cur["well_name"] = self.active_well_name
            self.wells[self.active_well_name] = cur

        if name not in self.wells:
            if not create_if_missing:
                return
            seeded = blank_well_payload(name, self.global_defaults)
            # If the project well already has imported/manual formation tops, seed stratigraphy automatically!
            lib = getattr(self.owner, "library", None)
            lib_well = lib.get_well(name) if lib is not None and hasattr(lib, "get_well") else None
            if lib_well is not None and lib_well.get("formations"):
                seeded = self._merge_formations_into_payload(seeded, lib_well["formations"])
            self.wells[name] = seeded
            self.active_well_name = name
            self._current_payload = deepcopy(self.wells[name])
            self._last_run_signature = ""
            self._refresh_header_and_badges()
            self.stateChanged.emit()
        else:
            self.active_well_name = name
            self._current_payload = deepcopy(self.wells[name])
            self._last_run_signature = ""
            self._refresh_header_and_badges()

        if section:
            self.select_section(section)

    def select_section(self, key: str) -> None:
        """Route Project Tree double-click section keys directly to the matching BasinMod table/dialog."""
        dispatch = {
            "stratigraphy": self.open_stratigraphy_dialog,
            "lith_mix": self.open_lithology_mix_dialog,
            "thermal": self.open_heat_flow_dialog,
            "source_rock": self.open_stratigraphy_dialog,
            "ro": self.open_measured_ro_dialog,
            "bht": self.open_measured_bht_dialog,
            "paleo_pressure": self.open_paleo_pressure_dialog,
        }
        fn = dispatch.get(key)
        if fn is not None:
            fn()

    def create_new_well_interactive(self) -> None:
        if self.process is not None:
            return
        name, ok = QInputDialog.getText(self, "新建独立 1D 盆模井", "请输入新盆模井名称：")
        name = name.strip()
        if not ok or not name:
            return
        if name in self.wells:
            self.open_well(name, create_if_missing=False)
            return
        self.wells[name] = blank_well_payload(name, self.global_defaults)
        self.active_well_name = name
        self._current_payload = deepcopy(self.wells[name])
        self._last_run_signature = ""
        self._refresh_header_and_badges()
        self.status.setText(f"已新建独立盆模井「{name}」（继承项目全局默认参数）。")
        self.stateChanged.emit()

    def _rename_active_well_interactive(self) -> None:
        old = self._current_payload.get("well_name", "")
        new_name, ok = QInputDialog.getText(self, "重命名当前盆模井", "新井名：", text=old)
        new_name = new_name.strip()
        if not ok or not new_name or new_name == old:
            return
        try:
            if old in self.wells:
                self.rename_well(old, new_name)
            else:
                self.set_well_name(new_name)
        except Exception as exc:
            QMessageBox.warning(self, "重命名失败", str(exc))

    def rename_well(self, old_name: str, new_name: str) -> None:
        new_name = new_name.strip()
        if not new_name or old_name not in self.wells or new_name == old_name:
            return
        if new_name in self.wells:
            raise ValueError(f"盆模井「{new_name}」已存在。")
        item = self.wells.pop(old_name)
        item["well_name"] = new_name
        self.wells[new_name] = item
        if self.active_well_name == old_name:
            self.active_well_name = new_name
            self._current_payload["well_name"] = new_name
        self._refresh_header_and_badges()
        self.stateChanged.emit()

    # ---- Data Spreadsheet Editor Popups ----
    def open_stratigraphy_dialog(self) -> None:
        if self.process is not None:
            return
        dlg = StratigraphyDialog(self._current_payload, parent=self)
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            existing_mix = deepcopy(self._current_payload.get("custom_lithologies") or {})
            for e in self._current_payload.get("events", []):
                if str(e.get("event_type", "F")).upper() == "F" and e.get("lithology_mix"):
                    existing_mix.setdefault(str(e.get("name", "")), deepcopy(e.get("lithology_mix") or {}))
            events, source_rocks = dlg.collect(existing_mix)
        finally:
            cleanup_dialog(dlg)
        self._current_payload["events"] = events
        self._current_payload["source_rocks"] = source_rocks
        self._refresh_header_and_badges()
        self.save_current_well_to_project(emit_signal=True)
        self.status.setText(f"已更新地层表（{len(events)} 行事件，{len(source_rocks)} 层烃源岩）。")

    def open_lithology_mix_dialog(self) -> None:
        if self.process is not None:
            return
        dlg = LithologyMixDialog(self._current_payload, parent=self)
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            mix_map = dlg.collect_mix_map()
            custom_liths = dlg.collect_custom_lithologies()
        finally:
            cleanup_dialog(dlg)
        self._current_payload["custom_lithologies"] = custom_liths
        for ev in self._current_payload.get("events", []):
            if str(ev.get("event_type", "F")).upper() == "F":
                l_key = str(ev.get("lithology_name") or ev.get("name") or "")
                if l_key in mix_map:
                    ev["lithology_mix"] = deepcopy(mix_map[l_key])
                elif ev.get("name") in mix_map:
                    ev["lithology_mix"] = deepcopy(mix_map[ev["name"]])
        self.save_current_well_to_project(emit_signal=True)
        self.status.setText(f"已更新岩性配比库（含 8 种纯岩性及 {len(self._current_payload['custom_lithologies'])} 种混合岩性）。")

    def open_heat_flow_dialog(self) -> None:
        if self.process is not None:
            return
        dlg = ThermalOptionsDialog(self._current_payload, parent=self)
        jump_inversion = False
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            th = dlg.collect_thermal_settings()
            jump_inversion = bool(getattr(dlg, "open_inversion_requested", False))
        finally:
            cleanup_dialog(dlg)
        self._current_payload["heat_flow_history"] = th["heat_flow_history"]
        self._current_payload["surface_temp_history"] = th["surface_temp_history"]
        self._current_payload["gradient_history"] = th["gradient_history"]
        self._current_payload["rifting_episodes"] = th["rifting_episodes"]
        opts = self._current_payload.setdefault("options", {})
        opts["thermal_model"] = th["thermal_model"]
        opts["surface_temp_c"] = th["surface_temp_c"]
        opts["gradient_c_per_100m"] = th["gradient_c_per_100m"]
        self.save_current_well_to_project(emit_signal=True)
        self.status.setText(
            f"已更新热史设置（模型：{th['thermal_model']}，SWIT={th['surface_temp_c']:.1f} °C）。"
        )
        if jump_inversion:
            self.open_inversion_dialog("paleo_hf")

    def open_measured_ro_dialog(self) -> None:
        if self.process is not None:
            return
        rows = [(float(r["tvd_m"]), float(r["ro"])) for r in self._current_payload.get("observed_ro", [])]
        dlg = TwoColumnCalibrationDialog(
            f"Measured Ro 实测镜质体反射率 · {self._current_payload.get('well_name', '')}",
            ("垂深 TVD (m)", "实测 Ro (%)"),
            rows,
            positive_second=True,
            plot_kind="ro",
            enable_inversion_jump=True,
            parent=self,
        )
        jump_inversion = False
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            pairs = dlg.collect_pairs()
            jump_inversion = bool(getattr(dlg, "open_inversion_requested", False))
        finally:
            cleanup_dialog(dlg)
        self._current_payload["observed_ro"] = [{"tvd_m": z, "ro": v} for z, v in pairs]
        self._refresh_header_and_badges()
        self.save_current_well_to_project(emit_signal=True)
        self.status.setText(f"已更新实测 Ro 标定数据（{len(pairs)} 点）。")
        if jump_inversion:
            self.open_inversion_dialog("paleo_hf")

    def open_measured_bht_dialog(self) -> None:
        if self.process is not None:
            return
        rows = [(float(r["tvd_m"]), float(r["temp_c"])) for r in self._current_payload.get("observed_bht", [])]
        dlg = TwoColumnCalibrationDialog(
            f"Measured BHT 实测地温 · {self._current_payload.get('well_name', '')}",
            ("垂深 TVD (m)", "实测地温 BHT (°C)"),
            rows,
            positive_second=False,
            plot_kind="bht",
            enable_inversion_jump=True,
            parent=self,
        )
        jump_inversion = False
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            pairs = dlg.collect_pairs()
            jump_inversion = bool(getattr(dlg, "open_inversion_requested", False))
        finally:
            cleanup_dialog(dlg)
        self._current_payload["observed_bht"] = [{"tvd_m": z, "temp_c": t} for z, t in pairs]
        self._refresh_header_and_badges()
        self.save_current_well_to_project(emit_signal=True)
        self.status.setText(f"已更新实测地温 BHT 数据（{len(pairs)} 点）。")
        if jump_inversion:
            self.open_inversion_dialog("joint_bht_ro")

    def _formation_depth_ranges(self) -> dict[str, tuple[float, float]]:
        out: dict[str, tuple[float, float]] = {}
        z_cur = 0.0
        for e in self._current_payload.get("events", []):
            if str(e.get("event_type", "F")).upper() != "F":
                continue
            name = str(e.get("name", "")).strip()
            if not name:
                continue
            top_v = float(e["top_depth_m"]) if e.get("top_depth_m") is not None else z_cur
            thick_v = float(e.get("present_thick_m") or 0.0)
            out[name] = (top_v, top_v + thick_v)
            z_cur = top_v + thick_v
        return out

    def open_paleo_pressure_dialog(self) -> None:
        if self.process is not None:
            return
        fm_events = [
            e
            for e in self._current_payload.get("events", [])
            if str(e.get("event_type", "F")).upper() == "F" and str(e.get("name", "")).strip()
        ]
        fm_names = [str(e.get("name", "")).strip() for e in fm_events]
        fm_ages = {
            str(e.get("name", "")).strip(): float(e["begin_age_ma"])
            for e in fm_events
            if e.get("begin_age_ma") is not None
        }
        src_fms = [
            str(sr.get("formation", "")).strip()
            for sr in self._current_payload.get("source_rocks", [])
            if str(sr.get("formation", "")).strip()
        ]
        dlg = PaleoPressureDialog(
            self._current_payload.get("well_name", ""),
            fm_names,
            self._current_payload.get("paleo_pressure_points", []),
            parent=self,
            source_formations=src_fms,
            formation_ages=fm_ages,
            formation_depths=self._formation_depth_ranges(),
        )
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            pts = dlg.collect_points()
        finally:
            cleanup_dialog(dlg)
        self._current_payload["paleo_pressure_points"] = pts
        self._refresh_header_and_badges()
        self.save_current_well_to_project(emit_signal=True)
        tec_n = sum(1 for p in pts if p.get("role") == "tectonic_expulsion")
        self.status.setText(f"已更新古压力与构造排烃约束点（共 {len(pts)} 点，其中构造泄压 {tec_n} 点）。")

    def open_inversion_dialog(self, initial_mode: str = "paleo_hf") -> None:
        if self.process is not None:
            return
        if initial_mode == "paleo_hf" and self._current_payload.get("observed_bht") and self._current_payload.get("observed_ro"):
            # Keep Mode 1 default unless explicitly requested, user can switch freely inside dialog
            pass
        dlg = ThermalCalibrationInversionDialog(
            self._current_payload,
            initial_mode=initial_mode,
            parent=self,
        )
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.applied_payload is None:
                return
            self._current_payload = deepcopy(dlg.applied_payload)
            self._last_run_signature = ""
            self._refresh_header_and_badges()
            self.save_current_well_to_project(emit_signal=True)
            res = dlg.last_result or {}
            after_m = res.get("after_metrics") or {}
            ro_txt = f"Ro RMSE = {after_m['ro_rmse']:.4f}%" if after_m.get("ro_rmse") is not None else ""
            bht_txt = f"，BHT RMSE = {after_m['bht_rmse']:.2f} °C" if after_m.get("bht_rmse") is not None else ""
            self.status.setText(f"已应用反演标定结果到当前井（{ro_txt}{bht_txt}）。")
        finally:
            cleanup_dialog(dlg)

    # ---- Default Parameters & Model Principles Dialogs ----
    def open_default_parameters_dialog(self, initial_tab: int = 0) -> None:
        if self.process is not None:
            return
        cur = self.collect_well_payload(strict=False)
        dlg = DefaultParametersDialog(
            well_name=cur["well_name"],
            lithology_library=cur["lithology_library"],
            fluid_constants=cur["fluid_constants"],
            kinetic_presets=cur["kinetic_presets"],
            options=cur["options"],
            parent=self,
        )
        try:
            dlg.tabs.setCurrentIndex(initial_tab)
            if dlg.exec() != QDialog.DialogCode.Accepted or dlg.apply_scope == "cancel":
                return
            updated = dlg.collect_result(cur["options"])
            apply_scope = dlg.apply_scope
        finally:
            cleanup_dialog(dlg)
        self._current_payload["lithology_library"] = deepcopy(updated["lithology_library"])
        self._current_payload["fluid_constants"] = deepcopy(updated["fluid_constants"])
        self._current_payload["kinetic_presets"] = deepcopy(updated["kinetic_presets"])
        self._current_payload["options"] = deepcopy(updated["options"])
        if apply_scope == "global":
            self.global_defaults = normalize_global_defaults(updated)
            self.status.setText("已将修改后的默认物理参数设为「项目全局默认」，并应用到当前井。")
        else:
            self.status.setText(f"已将默认参数修改仅应用到当前井「{cur['well_name']}」。")
        self._refresh_header_and_badges()
        if self.active_well_name and self.active_well_name in self.wells:
            self.save_current_well_to_project(emit_signal=True)
        else:
            self.stateChanged.emit()

    def promote_current_to_global_defaults(self) -> None:
        cur = self.collect_well_payload(strict=False)
        self.global_defaults = normalize_global_defaults({
            "lithology_library": cur["lithology_library"],
            "fluid_constants": cur["fluid_constants"],
            "kinetic_presets": cur["kinetic_presets"],
            "options": cur["options"],
        })
        self._refresh_header_and_badges()
        self.status.setText("已将当前井物理参数设为「项目全局默认」。")
        self.stateChanged.emit()

    def reset_current_to_standard_defaults(self) -> None:
        std = default_global_defaults()
        self._current_payload["lithology_library"] = deepcopy(std["lithology_library"])
        self._current_payload["fluid_constants"] = deepcopy(std["fluid_constants"])
        self._current_payload["kinetic_presets"] = deepcopy(std["kinetic_presets"])
        self._current_payload["options"].update(std["options"])
        self._refresh_header_and_badges()
        self.status.setText("当前井已恢复 BasinMod 1-D 标准默认参数。")

    def open_model_principles_dialog(self, initial_page: int = 0) -> None:
        cur = self.collect_well_payload(strict=False)
        dlg = ModelPrinciplesDialog(
            lithology_library=cur["lithology_library"],
            fluid_constants=cur["fluid_constants"],
            kinetic_presets=cur["kinetic_presets"],
            parent=self,
        )
        try:
            dlg.nav.setCurrentRow(initial_page)
            dlg.exec()
        finally:
            cleanup_dialog(dlg)

    # ---- Graph Setup Dialogs (StdBhist / XvTime / XvDepth) ----
    def _formation_names(self) -> list[str]:
        return [str(e["name"]) for e in self._current_payload.get("events", []) if str(e.get("event_type", "F")).upper() == "F"]

    def _primary_source_name(self) -> str:
        srcs = self._current_payload.get("source_rocks") or []
        if srcs and srcs[0].get("formation"):
            return str(srcs[0]["formation"])
        fms = self._formation_names()
        return fms[-1] if fms else ""

    def open_burial_history_dialog(self) -> None:
        if self.process is not None:
            return
        dlg = BurialHistoryDialog(self._formation_names(), self._last_graph_options.get("burial"), parent=self)
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            opts = dlg.options()
        finally:
            cleanup_dialog(dlg)
        self._last_graph_options["burial"] = deepcopy(opts)
        self.request_graph("burial", opts)

    def open_x_vs_time_dialog(self) -> None:
        if self.process is not None:
            return
        dlg = XvsTimeDialog(
            self._formation_names(),
            self._primary_source_name(),
            self._last_graph_options.get("x_vs_time"),
            parent=self,
            formation_depths=self._formation_depth_ranges(),
        )
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            opts = dlg.options()
        finally:
            cleanup_dialog(dlg)
        self._last_graph_options["x_vs_time"] = deepcopy(opts)
        self.request_graph("x_vs_time", opts)

    def open_x_vs_depth_dialog(self) -> None:
        if self.process is not None:
            return
        ages = [float(e["begin_age_ma"]) for e in self._current_payload.get("events", []) if e.get("begin_age_ma") is not None]
        max_age = max(ages) if ages else 65.0
        dlg = XvsDepthDialog(max_age, self._last_graph_options.get("x_vs_depth"), parent=self)
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
            opts = dlg.options()
        finally:
            cleanup_dialog(dlg)
        self._last_graph_options["x_vs_depth"] = deepcopy(opts)
        self.request_graph("x_vs_depth", opts)

    def request_graph(self, graph_kind: str, options: dict[str, Any]) -> None:
        """Draw requested BasinMod graph immediately if simulation is up-to-date, else run worker first."""
        payload = self.collect_well_payload(strict=False)
        sig = self._payload_signature(payload)
        if self.last_run_dir is not None and self.last_run_dir.is_dir() and sig == self._last_run_signature:
            self._open_custom_graph_in_mdi(graph_kind, options, self.last_run_dir)
            return
        self._pending_graph_request = (graph_kind, deepcopy(options))
        self.start_simulation()

    def _open_custom_graph_in_mdi(self, graph_kind: str, options: dict[str, Any], run_dir: Path) -> None:
        summary, result, obs_ro_z, obs_ro_v, res_nosek = load_simulation_bundle(run_dir)
        obs_bht_z, obs_bht_t = load_observed_bht(run_dir)
        wname = summary.get("well_name", "")
        title_map = {
            "burial": f"1D 埋藏史 · {wname}",
            "x_vs_time": f"参数-时间 (XvTime) · {wname}",
            "x_vs_depth": f"参数-深度 (XvDepth) · {wname}",
        }

        def reconfigure(view: BasinCustomGraphView) -> None:
            if view.graph_kind == "burial":
                d = BurialHistoryDialog(result.formation_names, view.graph_options, parent=self)
            elif view.graph_kind == "x_vs_time":
                d = XvsTimeDialog(
                    result.formation_names,
                    self._primary_source_name(),
                    view.graph_options,
                    parent=self,
                    formation_depths=self._formation_depth_ranges(),
                )
            else:
                d = XvsDepthDialog(float(result.ages_ma[0]) if len(result.ages_ma) else 65.0, view.graph_options, parent=self)
            try:
                if d.exec() == QDialog.DialogCode.Accepted:
                    view.graph_options = d.options()
                    self._last_graph_options[view.graph_kind] = deepcopy(view.graph_options)
                    view.redraw()
            finally:
                cleanup_dialog(d)

        view = BasinCustomGraphView(
            graph_kind,
            options,
            run_dir,
            result,
            events=summary.get("input_config", {}).get("events", []),
            obs_ro_tvd=obs_ro_z,
            obs_ro_val=obs_ro_v,
            obs_bht_tvd=obs_bht_z,
            obs_bht_temp=obs_bht_t,
            result_no_sekiguchi=res_nosek,
            on_reconfigure=reconfigure,
        )
        if hasattr(self.owner, "shell") and hasattr(self.owner.shell, "workspace"):
            self.owner.shell.workspace.open_basin_custom_graph(title_map.get(graph_kind, "1D盆地模拟图件"), view)
        self.status.setText(f"已绘制 {title_map.get(graph_kind, graph_kind)}。")

    def open_full_result_dashboard(self) -> None:
        if self.last_run_dir is not None and self.last_run_dir.is_dir():
            if hasattr(self.owner, "shell") and hasattr(self.owner.shell, "workspace"):
                self.owner.shell.workspace.open_basin_modeling(self.last_run_dir)
        else:
            self.start_simulation()

    def open_summary_report(self) -> None:
        if self.last_run_dir is not None and self.last_run_dir.is_dir():
            if hasattr(self.owner, "shell") and hasattr(self.owner.shell, "workspace"):
                view = self.owner.shell.workspace.open_basin_modeling(self.last_run_dir)
                view.show_summary_tables()
        else:
            QMessageBox.information(self, "暂无模拟成果", "请先运行 1D 盆地模拟或点击任意绘图按钮生成成果。")

    # ---- Import / Export / Preset ----
    def load_benchmark_preset(self) -> None:
        if self.process is not None:
            return
        self._current_payload = benchmark_test_well_payload(self.global_defaults)
        self._last_run_signature = ""
        self.save_current_well_to_project(emit_signal=True)
        self.status.setText("已载入基准测试井样例（10 套地层 + 2 次剥蚀 + Es4scs + 9 点 Ro）。")

    def import_excel(self, xlsx_path: str | Path, *, target_well: str | None = None) -> dict[str, Any]:
        existing_lith = {
            str(ev.get("name", "")): deepcopy(ev.get("lithology_mix") or {})
            for ev in self._current_payload.get("events", [])
            if str(ev.get("event_type", "F")).upper() == "F" and ev.get("lithology_mix")
        }
        imported = load_basin_excel(xlsx_path, existing_lithology_map=existing_lith)
        if target_well:
            self._current_payload["well_name"] = target_well
        self._current_payload["events"] = imported["events"]
        if imported["observed_ro"]:
            self._current_payload["observed_ro"] = imported["observed_ro"]
        if imported.get("observed_bht"):
            self._current_payload["observed_bht"] = imported["observed_bht"]
        self._last_run_signature = ""
        self._refresh_header_and_badges()
        msg = (
            f"已导入 Excel：{Path(xlsx_path).name}"
            f"（{len(imported['events'])} 条事件，{len(imported['observed_ro'])} Ro，{len(imported.get('observed_bht', []))} BHT）。"
        )
        if imported["warnings"]:
            msg += " " + imported["warnings"][0]
        self.status.setText(msg)
        return imported

    def choose_excel_file(self) -> None:
        if self.process is not None:
            return
        start_dir = str(self.owner.project.path.parent) if hasattr(self.owner, "project") else str(Path.cwd())
        path, _ = QFileDialog.getOpenFileName(self, "导入 1D 盆地模拟输入 Excel", start_dir, "Excel 文件 (*.xlsx *.xlsm)")
        if not path:
            return
        try:
            self.import_excel(path)
            self.save_current_well_to_project(emit_signal=True)
        except Exception as exc:
            QMessageBox.warning(self, "导入 Excel 失败", str(exc))

    def choose_export_template(self) -> None:
        start_dir = str(self.owner.project.path.parent) if hasattr(self.owner, "project") else str(Path.cwd())
        path, _ = QFileDialog.getSaveFileName(self, "导出空白 Excel 输入模板", str(Path(start_dir) / "1D盆地模拟输入模板.xlsx"), "Excel (*.xlsx)")
        if not path:
            return
        try:
            saved = export_blank_excel_template(path)
            self.status.setText(f"已导出 Excel 输入模板：{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "导出模板失败", str(exc))

    def choose_export_excel(self) -> None:
        if self.last_run_dir is None or not self.last_run_dir.is_dir():
            QMessageBox.information(self, "暂无模拟成果", "请先运行 1D 盆地模拟或绘制图件生成成果。")
            return
        wname = self._current_payload.get("well_name", "basin_model")
        path, _ = QFileDialog.getSaveFileName(self, "导出综合 Excel 成果簿", str(self.last_run_dir / f"{wname}_1D盆地模拟成果.xlsx"), "Excel (*.xlsx)")
        if not path:
            return
        try:
            saved = export_excel_workbook(self.last_run_dir, path)
            self.status.setText(f"已导出综合 Excel 成果簿：{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "导出 Excel 失败", str(exc))

    def choose_export_config(self) -> None:
        payload = self.collect_well_payload(strict=False)
        start_dir = str(self.last_run_dir or (self.owner.project.path.parent if hasattr(self.owner, "project") else Path.cwd()))
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 1D 盆地模拟配置快照",
            str(Path(start_dir) / f"{payload['well_name']}_basin_config.yaml"),
            "YAML (*.yaml);;JSON (*.json)",
        )
        if not path:
            return
        try:
            p = Path(path)
            if p.suffix.lower() == ".json":
                p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            else:
                p.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
            self.status.setText(f"已导出配置快照：{p}")
        except Exception as exc:
            QMessageBox.warning(self, "导出配置失败", str(exc))

    # ---- Isolated Background Worker ----
    def set_busy(self, busy: bool) -> None:
        self.menubar.setEnabled(not busy)
        for btn in self.tool_buttons.values():
            btn.setEnabled(not busy)
        self.cancel_button.setEnabled(busy)
        self.cancel_button.setVisible(busy)

    def start_simulation(self) -> None:
        if self.process is not None:
            return
        try:
            payload = self.collect_well_payload(strict=True)
            sig = self._payload_signature(payload)
            self.save_current_well_to_project(emit_signal=True)
            out_root = self.owner.project.resolve(self.owner.settings.get("output_dir", "outputs")) / "basin_modeling"
            out_root.mkdir(parents=True, exist_ok=True)
            request = {
                "config": payload,
                "output_dir": str(out_root),
                "export_formats": ["png"],
            }
            command = worker_command("overpressure.basin_modeling.worker")
        except Exception as exc:
            self._pending_graph_request = None
            self.status.setText("无法开始模拟：" + str(exc))
            return

        self._inflight_signature = sig
        self.completed = None
        self.cancelled = False
        self.worker_error = ""
        self.pending = ""
        self.stderr = ""
        self.decoder = codecs.getincrementaldecoder("utf-8")("replace")

        process = QProcess(self)
        self.process = process
        self.set_busy(True)
        self.status.setText(f"正在后台运行 1D 盆地模拟：{payload['well_name']}…")
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        process.setProcessEnvironment(environment)
        process.setWorkingDirectory(str(application_root()))
        process.started.connect(lambda: self._send_request(process, request))
        process.readyReadStandardOutput.connect(lambda: self._read_output(process))
        process.readyReadStandardError.connect(lambda: self._read_error(process))
        process.finished.connect(lambda code, *_: self._finished(process, code))
        process.errorOccurred.connect(
            lambda error: self._failed_start(process) if error == QProcess.ProcessError.FailedToStart else None
        )
        try:
            process.start(*command)
        except Exception as exc:
            self.worker_error = str(exc)
            self._finished(process, 1)

    def _send_request(self, process: QProcess, request: dict[str, Any]) -> None:
        if self.process is not process or self.cancelled:
            return
        process.write(json.dumps(request, ensure_ascii=False, allow_nan=False).encode("utf-8"))
        process.closeWriteChannel()

    def _read_error(self, process: QProcess) -> None:
        self.stderr += bytes(process.readAllStandardError()).decode("utf-8", errors="replace")

    def _read_output(self, process: QProcess) -> None:
        if self.process is not process:
            return
        self.pending += self.decoder.decode(bytes(process.readAllStandardOutput()))
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            self._handle_line(line)

    def _handle_line(self, line: str) -> None:
        try:
            event = json.loads(line)
        except (ValueError, TypeError):
            return
        if not isinstance(event, dict):
            return
        kind = event.get("event")
        if kind == "completed":
            self.completed = event
        elif kind == "error":
            self.worker_error = event.get("message") or "1D 盆地模拟计算失败"
        elif kind == "stage":
            self.status.setText(event.get("message", "正在计算…"))

    def _failed_start(self, process: QProcess) -> None:
        if self.process is process:
            self.worker_error = process.errorString()
            self._finished(process, 1)

    def _finished(self, process: QProcess, code: int) -> None:
        if self.process is not process:
            return
        self._read_output(process)
        self._read_error(process)
        if self.pending.strip():
            self._handle_line(self.pending)
            self.pending = ""
        self.process = None
        self.set_busy(False)
        process.blockSignals(True)
        process.deleteLater()

        pending_graph = self._pending_graph_request
        self._pending_graph_request = None

        if self.cancelled:
            self.status.setText("1D 盆地模拟计算已取消。")
            return
        if code == 0 and self.completed and self.completed.get("path") and isinstance(self.completed.get("summary"), dict):
            run_path = Path(self.completed["path"])
            summary = self.completed["summary"]
            inflight_sig = getattr(self, "_inflight_signature", "")

            def _deliver_completed() -> None:
                if not isValid(self):
                    return
                self.last_run_dir = run_path
                self._last_run_signature = inflight_sig
                th = summary.get("thermal_summary", {})
                ro = summary.get("ro_calibration", {})
                ro_msg = f"，Ro RMSE={ro['rmse']:.4f}%" if ro.get("rmse") is not None else ""
                self.status.setText(
                    f"模拟完成：最大厚度误差 {summary.get('max_thickness_error_m', 0.0):.2f} m，"
                    f"底界温度 {th.get('bottom_temp_c', 0.0):.2f} °C{ro_msg}。"
                )
                self._suppress_default_overview_once = pending_graph is not None
                try:
                    self.resultReady.emit(str(run_path), summary)
                finally:
                    self._suppress_default_overview_once = False
                if pending_graph is not None:
                    g_kind, g_opts = pending_graph
                    try:
                        self._open_custom_graph_in_mdi(g_kind, g_opts, run_path)
                    except Exception as exc:
                        self.status.setText(f"模拟完成，但绘图失败：{exc}")

            # Defer heavy MDI/canvas widget construction out of QProcess::finished / QWinEventNotifier frame.
            QTimer.singleShot(0, _deliver_completed)
        else:
            detail = self.worker_error
            if not detail and self.stderr.strip():
                detail = self.stderr.strip().splitlines()[-1]
            self.status.setText("模拟失败：" + (detail or "后台未返回完整结果"))

    def open_last_output(self) -> None:
        if self.last_run_dir is not None and self.last_run_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_run_dir)))

    def register_last_run_to_well_library(self) -> None:
        if self.last_run_dir is None or not self.last_run_dir.exists():
            QMessageBox.information(self, "尚未运行模拟", "请先运行 1D 盆地模拟后再将模拟曲线写回项目井库。")
            return
        from .service import export_present_depth_curves_csv
        try:
            summary, result, *_ = load_simulation_bundle(self.last_run_dir)
            well = summary.get("well_name") or self.active_well_name or self._current_payload.get("well_name", "BasinWell")
            csv_path, curve_refs = export_present_depth_curves_csv(
                result, well, self.last_run_dir / f"basin_curves_{well}.csv"
            )
            registrar = getattr(self.owner, "register_basin_curves_to_library", None)
            if callable(registrar):
                registrar(well, curve_refs, open_viewer=True)
                self.status.setText(f"已将 {well} 的 1D 模拟曲线（{len(curve_refs)} 条）写回项目井库并打开叠加对比。")
            else:
                self.status.setText(f"已导出 1D 模拟深度曲线：{csv_path}")
        except Exception as exc:
            QMessageBox.warning(self, "写回项目井库失败", str(exc))

    @staticmethod
    def _lithology_mix_from_hint(hint: str) -> dict[str, float]:
        from .lithology import LITHOLOGY_ORDER
        text = (hint or "").strip()
        if not text:
            return {"Sandstone": 40.0, "Shale": 60.0}
        cn_map = {
            "砂岩": "Sandstone", "砂": "Sandstone", "sand": "Sandstone",
            "粉砂岩": "Siltstone", "粉砂": "Siltstone", "silt": "Siltstone",
            "泥岩": "Shale", "页岩": "Shale", "泥": "Shale", "shale": "Shale", "mud": "Shale",
            "灰岩": "Limestone", "石灰岩": "Limestone", "lime": "Limestone",
            "白云岩": "Dolomite", "dolo": "Dolomite",
            "蒸发岩": "Evaporite", "膏盐": "Evaporite", "盐岩": "Evaporite", "evap": "Evaporite", "salt": "Evaporite",
            "火成岩": "Igneous", "玄武岩": "Igneous", "花岗岩": "Igneous", "igneous": "Igneous",
        }
        low = text.lower()
        for lith in LITHOLOGY_ORDER:
            if lith.lower() == low:
                return {lith: 100.0}
        for key, lith in cn_map.items():
            if key in low or key in text:
                return {lith: 100.0}
        return {"Sandstone": 40.0, "Shale": 60.0}

    def _merge_formations_into_payload(self, payload: dict[str, Any], formations: list[dict[str, Any]]) -> dict[str, Any]:
        from ..well_editors import normalize_formations
        fms = normalize_formations(formations)
        if not fms:
            return payload
        out = deepcopy(payload)
        existing_by_name = {
            str(ev.get("name", "")): ev
            for ev in out.get("events", [])
            if str(ev.get("event_type", "F")).upper() == "F"
        }
        erosion_events = [
            ev for ev in out.get("events", [])
            if str(ev.get("event_type", "")).upper() == "E"
        ]

        n = len(fms)
        new_events: list[dict[str, Any]] = []
        # Compute monotonic default ages if missing
        max_known_age = max((float(fm["age_ma"]) for fm in fms if fm.get("age_ma") is not None and float(fm["age_ma"]) > 0), default=0.0)
        default_step = max(max_known_age / max(n, 1), 5.0) if max_known_age > 0 else 8.0
        prev_age = 0.0
        for idx, fm in enumerate(fms):
            fname = str(fm["name"])
            prev = existing_by_name.get(fname)
            thick = max(float(fm["base_m"]) - float(fm["top_m"]), 1.0)
            age_val = fm.get("age_ma")
            if age_val is not None and float(age_val) > prev_age:
                begin_age = float(age_val)
            elif prev is not None and prev.get("begin_age_ma") is not None and float(prev["begin_age_ma"]) > prev_age:
                begin_age = float(prev["begin_age_ma"])
            else:
                begin_age = round(prev_age + default_step, 2)
            prev_age = begin_age

            if prev is not None:
                ev = deepcopy(prev)
                ev["top_depth_m"] = round(float(fm["top_m"]), 3)
                ev["present_thick_m"] = round(thick, 3)
                ev["begin_age_ma"] = begin_age
                if fm.get("lithology"):
                    ev["lithology_mix"] = self._lithology_mix_from_hint(fm["lithology"])
            else:
                ev = {
                    "name": fname,
                    "event_type": "F",
                    "begin_age_ma": begin_age,
                    "top_depth_m": round(float(fm["top_m"]), 3),
                    "present_thick_m": round(thick, 3),
                    "eroded_thick_m": None,
                    "lithology_mix": self._lithology_mix_from_hint(fm.get("lithology", "")),
                }
            new_events.append(ev)

        # Re-insert any existing erosion events in chronological order
        for eev in erosion_events:
            new_events.append(deepcopy(eev))
        new_events.sort(key=lambda e: float(e.get("begin_age_ma") or 0.0))
        out["events"] = new_events
        return normalize_payload(out, self.global_defaults)

    def sync_formations_from_project_well(self, well_name: str, formations: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        """Sync well formation tops from Project WellLibrary into this well's 1D Basin Modeling stratigraphy."""
        name = str(well_name or "").strip()
        if not name:
            raise ValueError("井名不能为空")
        if formations is None:
            lib = getattr(self.owner, "library", None)
            wobj = lib.get_well(name) if lib is not None and hasattr(lib, "get_well") else None
            formations = list(wobj.get("formations") or []) if wobj is not None else []
        if not formations:
            raise ValueError(f"井 {name} 尚未录入或导入地层分层。")
        base_payload = deepcopy(self.wells.get(name) or blank_well_payload(name, self.global_defaults))
        base_payload["well_name"] = name
        merged = self._merge_formations_into_payload(base_payload, formations)
        self.wells[name] = deepcopy(merged)
        if self.active_well_name == name or not self.active_well_name:
            self.active_well_name = name
            self._current_payload = deepcopy(merged)
            self._last_run_signature = ""
            self._refresh_header_and_badges()
        self.status.setText(f"已从项目井 {name} 同步 {len(formations)} 层地层至 1D 盆地模拟。")
        self.stateChanged.emit()
        return merged

    def extract_formations_for_project_well(self, well_name: str) -> list[dict[str, Any]]:
        """Extract 0 Ma formation top/base depths from a well's 1D Basin Modeling stratigraphy."""
        from ..well_editors import normalize_formations
        name = str(well_name or "").strip()
        payload = self.wells.get(name)
        if payload is None and self._current_payload.get("well_name") == name:
            payload = self._current_payload
        if payload is None:
            return []
        rows: list[dict[str, Any]] = []
        cursor = 0.0
        for ev in payload.get("events", []):
            if str(ev.get("event_type", "F")).upper() != "F":
                continue
            thick = float(ev.get("present_thick_m") or 0.0)
            if thick <= 0.0:
                continue
            top = float(ev["top_depth_m"]) if ev.get("top_depth_m") is not None else cursor
            base = top + thick
            cursor = base
            mix = ev.get("lithology_mix") or {}
            dom_lith = max(mix.items(), key=lambda kv: float(kv[1]))[0] if mix else ""
            rows.append(
                {
                    "name": str(ev.get("name", "")),
                    "top_m": top,
                    "base_m": base,
                    "thickness_m": thick,
                    "age_ma": ev.get("begin_age_ma"),
                    "lithology": dom_lith,
                }
            )
        return normalize_formations(rows)

    def choose_sync_formations_from_project_well(self) -> None:
        lib = getattr(self.owner, "library", None)
        wells = [w for w in (getattr(lib, "wells", []) or []) if w.get("formations")]
        if not wells:
            QMessageBox.information(self, "暂无井地层分层", "项目井库中还没有已录入或导入地层分层的井。请先在左侧“井”节点导入或编辑地层分层。")
            return
        names = [w["name"] for w in wells]
        cur = self.active_well_name or self._current_payload.get("well_name", "")
        default_idx = names.index(cur) if cur in names else 0
        chosen, ok = QInputDialog.getItem(self, "从项目井同步地层分层", "选择包含地层分层的项目井：", names, default_idx, False)
        if not ok or not chosen:
            return
        try:
            self.open_well(chosen)
            self.sync_formations_from_project_well(chosen)
            QMessageBox.information(self, "同步成功", f"已将项目井 {chosen} 的地层分层同步到 1D 盆地模拟地层表。")
        except Exception as exc:
            QMessageBox.warning(self, "同步地层失败", str(exc))

    def push_formations_to_project_well(self) -> None:
        from ..well_library import merge_wells
        wname = self.active_well_name or self._current_payload.get("well_name", "")
        if not wname:
            return
        self.save_current_well_to_project(emit_signal=False)
        fms = self.extract_formations_for_project_well(wname)
        if not fms:
            QMessageBox.information(self, "地层表为空", "当前 1D 盆地模拟地层表没有现今保留厚度 > 0 的地层。")
            return
        lib = getattr(self.owner, "library", None)
        if lib is None:
            return
        lib.wells = merge_wells(lib.wells, [dict(name=wname, curves=[], formations=fms)])
        lib.active = True
        lib.refresh()
        if hasattr(self.owner, "shell"):
            self.owner.shell.persist_workspace()
            self.owner.shell.signature = None
            self.owner.shell.refresh_tree()
            if any(d.get("well") == wname for d in self.owner.shell.curve_viewer.datasets):
                self.owner.shell.curve_viewer.draw_tracks()
        self.status.setText(f"已将 {wname} 的 {len(fms)} 层 0 Ma 地层写回项目井，可在测井曲线窗口叠加显示。")
        QMessageBox.information(self, "已写回项目井", f"已将 {wname} 的 {len(fms)} 层地层分层写回项目井，打开测井曲线即可叠加展示。")

    def import_calibration_from_well_library(self) -> None:
        library = getattr(self.owner, "library", None)
        wells = list(getattr(library, "wells", []) or [])
        if not wells:
            QMessageBox.information(self, "项目井库为空", "当前项目井库中暂无已导入的井数据。请先导入井曲线后再从井库引入。")
            return
        well_names = [w["name"] for w in wells]
        cur = self.active_well_name or self._current_payload.get("well_name", "")
        default_idx = well_names.index(cur) if cur in well_names else 0
        well_name, ok = QInputDialog.getItem(self, "从项目井库导入标定数据", "选择项目井：", well_names, default_idx, False)
        if not ok or not well_name:
            return
        well_obj = next((w for w in wells if w["name"] == well_name), None)
        if well_obj is None or not well_obj.get("curves"):
            QMessageBox.information(self, "该井无曲线", f"井 {well_name} 暂无可用曲线。")
            return
        curve_labels = [f"{c['name']} ({c.get('unit') or '无单位'})" for c in well_obj["curves"]]
        curve_label, ok = QInputDialog.getItem(self, "选择导入曲线", f"选择井 {well_name} 中包含实测温度 (BHT) 或 Ro 的曲线：", curve_labels, 0, False)
        if not ok or not curve_label:
            return
        curve_ref = well_obj["curves"][curve_labels.index(curve_label)]
        target_kind, ok = QInputDialog.getItem(self, "选择目标标定表", "将该曲线数据导入到当前盆模井的：", ["实测地温 BHT (°C)", "实测镜质体反射率 Ro (%)"], 0, False)
        if not ok:
            return
        try:
            import numpy as np
            import pandas as pd
            from ..config import unit_factor
            from ..data import read_table

            path = self.owner.project.resolve(curve_ref["path"])
            dtype = {curve_ref["well_column"]: "string"} if curve_ref.get("well_column") else None
            raw = read_table(path, dtype=dtype, import_options=curve_ref.get("import_options"))
            if curve_ref.get("well_column"):
                mask = raw[curve_ref["well_column"]].astype("string").str.strip().eq(curve_ref.get("well_value", well_name)).fillna(False)
                raw = raw.loc[mask]
            z = pd.to_numeric(raw[curve_ref["depth_column"]], errors="coerce").to_numpy(dtype=float) * unit_factor("Depth", curve_ref["depth_unit"])
            v = pd.to_numeric(raw[curve_ref["column"]], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(z) & np.isfinite(v) & (z >= 0)
            z, v = z[valid], v[valid]
            if len(z) == 0:
                raise ValueError("所选曲线没有有效的深度-数值点。")
            if len(z) > 40:
                idx = np.linspace(0, len(z) - 1, 40, dtype=int)
                z, v = z[idx], v[idx]
            if "BHT" in target_kind:
                self._current_payload["observed_bht"] = [{"tvd_m": round(float(zi), 2), "temp_c": round(float(vi), 2)} for zi, vi in zip(z, v)]
                self.save_current_well_to_project()
                self.status.setText(f"已从项目井 {well_name} 导入 {len(z)} 条实测 BHT 点。")
            else:
                self._current_payload["observed_ro"] = [{"tvd_m": round(float(zi), 2), "ro": round(float(vi), 4)} for zi, vi in zip(z, v)]
                self.save_current_well_to_project()
                self.status.setText(f"已从项目井 {well_name} 导入 {len(z)} 条实测 Ro 点。")
        except Exception as exc:
            QMessageBox.warning(self, "从项目井库导入失败", str(exc))

    def stop(self) -> None:
        self._pending_graph_request = None
        process = self.process
        if process is None:
            return
        self.cancelled = True
        self.process = None
        process.blockSignals(True)
        if process.state() == QProcess.ProcessState.Starting:
            process.waitForStarted(1000)
        if process.state() != QProcess.ProcessState.NotRunning:
            process.kill()
            process.waitForFinished(1000)
        self.set_busy(False)
        self.completed = None
        self.status.setText("1D 盆地模拟计算已取消。")
