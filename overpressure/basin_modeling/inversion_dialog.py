"""Interactive 3-mode Thermal History & Erosion Inversion Calibration Dialog."""
from __future__ import annotations

import threading
from copy import deepcopy
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QSizePolicy,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from ..charts import FigureStyle
from ..ui_style import WindowBoundsGuard
from .inversion import InversionCancelledError, run_basin_inversion
from .plotting import _configure_fonts, apply_figure_style, build_inversion_comparison_figure
from .widgets import (
    apply_basin_style_inplace,
    default_basin_figure_style,
    open_basin_style_dialog,
    reset_toolbar_dialogs,
)

INVERSION_LIST_QSS = (
    "QListWidget { background: #FFFFFF; border: 1px solid #94A3B8; border-radius: 2px; outline: none; font-size: 12px; }"
    "QListWidget::item { padding: 3px 6px; border-radius: 0px; }"
    "QListWidget::item:selected { background: #2563EB; color: #FFFFFF; }"
)


class _InversionWorkerThread(QThread):
    progress = Signal(int, str)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, payload: dict[str, Any], spec: dict[str, Any], cancel_event: threading.Event, parent: QWidget | None = None):
        super().__init__(parent)
        self._payload = deepcopy(payload)
        self._spec = deepcopy(spec)
        self._cancel_event = cancel_event

    def run(self) -> None:
        try:
            res = run_basin_inversion(
                self._payload,
                self._spec,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_event=self._cancel_event,
            )
            self.succeeded.emit(res)
        except InversionCancelledError:
            self.cancelled.emit()
        except Exception as exc:
            self.failed.emit(str(exc))


class ThermalCalibrationInversionDialog(QDialog):
    """Unified 3-mode calibration & inversion dialog (Ro paleo HF, Ro erosion, Joint BHT+Ro)."""

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        initial_mode: str = "paleo_hf",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        well = str(payload.get("well_name", "未命名井"))
        self.setWindowTitle(f"实测 Ro / BHT 热史与剥蚀自动反演标定 · {well}")
        self.resize(1220, 740)

        self._payload = deepcopy(payload)
        self._cancel_event = threading.Event()
        self._worker: _InversionWorkerThread | None = None
        self.last_result: dict[str, Any] | None = None
        self.applied_payload: dict[str, Any] | None = None
        self.plot_style = FigureStyle(
            font_family="Microsoft YaHei",
            font_size=10.5,
            axis_label_size=10.5,
            tick_size=9.5,
            annotation_size=9.5,
            colorbar_label_size=10.0,
            colorbar_tick_size=9.0,
            legend_size=8.6,
            title_size=11.5,
            width_cm=24.0,
            height_cm=11.0,
            dpi=200,
        )

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Data summary header bar
        ro_n = len(self._payload.get("observed_ro") or [])
        bht_n = len(self._payload.get("observed_bht") or [])
        th_mode = str(self._payload.get("options", {}).get("thermal_model", "transient"))
        erosion_events = [e for e in self._payload.get("events", []) if str(e.get("event_type", "F")).upper() == "E"]
        hdr = QLabel(
            f"当前井：{well}   |   热史模型：{th_mode}   |   "
            f"实测 Ro：{ro_n} 点   |   实测地温 BHT：{bht_n} 点   |   地层剥蚀事件：{len(erosion_events)} 期"
        )
        hdr.setObjectName("statusMessage")
        hdr.setStyleSheet(
            "background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 3px; "
            "padding: 6px 10px; color: #1E3A8A; font-weight: 600; font-size: 12px;"
        )
        root.addWidget(hdr)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter, 1)

        # ---- Left Column: Mode & Parameter Controls ----
        left_widget = QWidget()
        left_widget.setMinimumWidth(335)
        left_widget.setMaximumWidth(375)
        left = QVBoxLayout(left_widget)
        left.setContentsMargins(0, 0, 6, 0)
        left.setSpacing(8)

        # 1. Mode Selection
        mode_box = QGroupBox("1. 选择反演模式")
        mode_lay = QVBoxLayout(mode_box)
        mode_lay.setSpacing(6)
        self.mode_group = QButtonGroup(self)
        self.rb_paleo_hf = QRadioButton("模式 1：固定剥蚀 → 反演古热流史（Ro 标定）")
        self.rb_erosion = QRadioButton("模式 2：固定古热流 → 反演剥蚀厚度（Ro 标定）")
        self.rb_joint = QRadioButton("模式 3：BHT + Ro 联合约束反演（先锁现今热流）")
        for rb in (self.rb_paleo_hf, self.rb_erosion, self.rb_joint):
            self.mode_group.addButton(rb)
            mode_lay.addWidget(rb)
        if initial_mode == "erosion":
            self.rb_erosion.setChecked(True)
        elif initial_mode == "joint_bht_ro":
            self.rb_joint.setChecked(True)
        else:
            self.rb_paleo_hf.setChecked(True)
        left.addWidget(mode_box)

        # 2. Target & Bounds
        param_box = QGroupBox("2. 反演目标与先验搜索范围")
        param_lay = QVBoxLayout(param_box)
        param_lay.setSpacing(6)

        form = QFormLayout()
        form.setSpacing(6)

        self.hf_strategy_label = QLabel("热流反演方式")
        self.hf_strategy_combo = QComboBox()
        self.hf_strategy_combo.addItem("古热流历史段缩放（锁 0 Ma）", "scale_paleo")
        self.hf_strategy_combo.addItem("全时段热流整体缩放", "scale_all")
        self.hf_strategy_combo.addItem("反演指定历史热流节点", "selected_nodes")
        self.hf_strategy_combo.addItem("反演裂谷拉伸因子 β", "rifting_beta")
        form.addRow(self.hf_strategy_label, self.hf_strategy_combo)

        self.joint_sec_label = QLabel("二阶段目标")
        self.joint_sec_combo = QComboBox()
        self.joint_sec_combo.addItem("古热流历史段缩放（锁 BHT）", "scale_paleo")
        self.joint_sec_combo.addItem("反演指定历史热流节点", "selected_nodes")
        self.joint_sec_combo.addItem("反演裂谷拉伸因子 β", "rifting_beta")
        self.joint_sec_combo.addItem("反演指定剥蚀事件厚度", "erosion")
        form.addRow(self.joint_sec_label, self.joint_sec_combo)

        self.rift_ep_label = QLabel("裂谷幕次")
        self.rift_ep_combo = QComboBox()
        eps = self._payload.get("rifting_episodes") or []
        for idx, ep in enumerate(eps):
            self.rift_ep_combo.addItem(
                f"第 {idx + 1} 幕：{ep.get('rift_start_ma', 0):g}–{ep.get('rift_end_ma', 0):g} Ma (当前 β={ep.get('beta', 1.5):g})",
                idx,
            )
        if not eps:
            self.rift_ep_combo.addItem("（尚未配置裂谷幕次）", -1)
        form.addRow(self.rift_ep_label, self.rift_ep_combo)

        self.metric_combo = QComboBox()
        self.metric_combo.addItem("标准 Ro RMSE (%)", "rmse")
        self.metric_combo.addItem("对数 ln(Ro) RMSE", "log_rmse")
        form.addRow("Ro 误差指标", self.metric_combo)

        bounds_row = QHBoxLayout()
        self.bound_lo_spin = QDoubleSpinBox()
        self.bound_hi_spin = QDoubleSpinBox()
        for sp in (self.bound_lo_spin, self.bound_hi_spin):
            sp.setDecimals(2)
            sp.setRange(0.0, 6000.0)
        bounds_row.addWidget(self.bound_lo_spin)
        bounds_row.addWidget(QLabel("～"))
        bounds_row.addWidget(self.bound_hi_spin)
        self.bounds_label = QLabel("搜索上下限")
        form.addRow(self.bounds_label, bounds_row)

        param_lay.addLayout(form)

        # Multi-select list for HF nodes
        self.hf_nodes_label = QLabel("勾选待反演的历史热流控制点（建议 1～2 个）：")
        self.hf_nodes_list = QListWidget()
        self.hf_nodes_list.setStyleSheet(INVERSION_LIST_QSS)
        self.hf_nodes_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.hf_nodes_list.setMaximumHeight(115)
        hf_rows = sorted(
            [
                (float(r["age_ma"]), float(r["heat_flow_mw_m2"]))
                for r in (self._payload.get("heat_flow_history") or [])
                if r.get("age_ma") is not None and r.get("heat_flow_mw_m2") is not None
            ],
            key=lambda it: it[0],
        )
        for age, qv in hf_rows:
            if age <= 0.15:
                continue
            it = QListWidgetItem(f"{age:g} Ma  (当前 {qv:g} mW/m²)")
            it.setData(Qt.ItemDataRole.UserRole, age)
            self.hf_nodes_list.addItem(it)
        if self.hf_nodes_list.count() > 0:
            self.hf_nodes_list.item(0).setSelected(True)
        param_lay.addWidget(self.hf_nodes_label)
        param_lay.addWidget(self.hf_nodes_list)

        # Multi-select list for Erosion events
        self.erosion_label = QLabel("选择待反演的剥蚀事件（建议单期，避免多解性）：")
        self.erosion_list = QListWidget()
        self.erosion_list.setStyleSheet(INVERSION_LIST_QSS)
        self.erosion_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self.erosion_list.setMaximumHeight(115)
        for ev in erosion_events:
            nm = str(ev.get("name", ""))
            cur_e = float(ev.get("eroded_thick_m") or 0.0)
            age = float(ev.get("begin_age_ma") or 0.0)
            it = QListWidgetItem(f"{nm}  ({age:g} Ma，当前剥蚀 {cur_e:g} m)")
            it.setData(Qt.ItemDataRole.UserRole, nm)
            self.erosion_list.addItem(it)
        if self.erosion_list.count() > 0:
            self.erosion_list.item(0).setSelected(True)
        param_lay.addWidget(self.erosion_label)
        param_lay.addWidget(self.erosion_list)

        left.addWidget(param_box)

        # 3. Run Controls & Progress
        run_box = QGroupBox("3. 执行与状态")
        run_lay = QVBoxLayout(run_box)
        run_lay.setSpacing(6)
        btn_row = QHBoxLayout()
        self.run_btn = QPushButton("开始反演计算")
        self.run_btn.setProperty("role", "primary")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setEnabled(False)
        btn_row.addWidget(self.run_btn, 1)
        btn_row.addWidget(self.stop_btn)
        run_lay.addLayout(btn_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        run_lay.addWidget(self.progress_bar)

        self.status_label = QLabel("就绪：选择反演模式与搜索范围后，点击「开始反演计算」。")
        self.status_label.setWordWrap(True)
        self.status_label.setStyleSheet("color: #475569; font-size: 11px;")
        run_lay.addWidget(self.status_label)
        left.addWidget(run_box)
        left.addStretch()

        splitter.addWidget(left_widget)

        # ---- Right Column: Comparison Figure + Parameter Table ----
        right_widget = QWidget()
        right = QVBoxLayout(right_widget)
        right.setContentsMargins(6, 0, 0, 0)
        right.setSpacing(6)

        self.canvas = FigureCanvasQTAgg(Figure(facecolor="#FFFFFF"))
        self.canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        tb_row = QHBoxLayout()
        tb_row.setContentsMargins(0, 0, 0, 0)
        tb_row.addWidget(self.toolbar, 1)
        self.style_btn = QPushButton("字体/样式…")
        self.style_btn.setEnabled(False)
        self.export_btn = QPushButton("导出对比图…")
        self.export_btn.setEnabled(False)
        tb_row.addWidget(self.style_btn)
        tb_row.addWidget(self.export_btn)
        right.addLayout(tb_row)
        right.addWidget(self.canvas, 3)

        self.summary_label = QLabel("尚未运行反演。反演完成后将在此展示拟合前后对比图与参数变化明细。")
        self.summary_label.setWordWrap(True)
        self.summary_label.setStyleSheet(
            "background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 3px; "
            "padding: 6px 8px; color: #0F172A; font-size: 12px;"
        )
        right.addWidget(self.summary_label)

        self.param_table = QTableWidget(0, 5)
        self.param_table.setHorizontalHeaderLabels(["反演参数", "反演前", "反演后", "变化量", "单位"])
        self.param_table.verticalHeader().setVisible(False)
        self.param_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.param_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3, 4):
            self.param_table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.param_table.verticalHeader().setDefaultSectionSize(26)
        self.param_table.setMaximumHeight(165)
        self.param_table.setAlternatingRowColors(True)
        from .widgets import install_table_copy_shortcut
        install_table_copy_shortcut(self.param_table)
        right.addWidget(self.param_table, 1)

        splitter.addWidget(right_widget)
        splitter.setSizes([350, 850])

        # Footer
        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #CBD5E1;")
        root.addWidget(sep)

        footer = QHBoxLayout()
        footer.addStretch()
        self.apply_btn = QPushButton("应用反演结果到当前井")
        self.apply_btn.setProperty("role", "primary")
        self.apply_btn.setEnabled(False)
        self.close_btn = QPushButton("关闭 / 取消")
        footer.addWidget(self.apply_btn)
        footer.addWidget(self.close_btn)
        root.addLayout(footer)

        # Connections
        for rb in (self.rb_paleo_hf, self.rb_erosion, self.rb_joint):
            rb.toggled.connect(self._sync_mode_ui)
        self.hf_strategy_combo.currentIndexChanged.connect(self._sync_mode_ui)
        self.joint_sec_combo.currentIndexChanged.connect(self._sync_mode_ui)
        self.run_btn.clicked.connect(self.start_inversion)
        self.stop_btn.clicked.connect(self.stop_inversion)
        self.style_btn.clicked.connect(self.choose_plot_style)
        self.export_btn.clicked.connect(self.choose_export_figure)
        self.apply_btn.clicked.connect(self._on_apply_accept)
        self.close_btn.clicked.connect(self.reject)

        self._draw_placeholder()
        self._sync_mode_ui()
        self.screen_guard = WindowBoundsGuard(self)

    def _current_mode(self) -> str:
        if self.rb_erosion.isChecked():
            return "erosion"
        if self.rb_joint.isChecked():
            return "joint_bht_ro"
        return "paleo_hf"

    def _current_strategy(self) -> str:
        mode = self._current_mode()
        if mode == "paleo_hf":
            return str(self.hf_strategy_combo.currentData() or "scale_paleo")
        if mode == "erosion":
            return "erosion"
        return str(self.joint_sec_combo.currentData() or "scale_paleo")

    def _sync_mode_ui(self, *_) -> None:
        mode = self._current_mode()
        strat = self._current_strategy()

        self.hf_strategy_label.setVisible(mode == "paleo_hf")
        self.hf_strategy_combo.setVisible(mode == "paleo_hf")
        self.joint_sec_label.setVisible(mode == "joint_bht_ro")
        self.joint_sec_combo.setVisible(mode == "joint_bht_ro")

        show_nodes = strat == "selected_nodes"
        show_rift = strat == "rifting_beta"
        show_erosion = strat == "erosion"
        self.hf_nodes_label.setVisible(show_nodes)
        self.hf_nodes_list.setVisible(show_nodes)
        self.rift_ep_label.setVisible(show_rift)
        self.rift_ep_combo.setVisible(show_rift)
        self.erosion_label.setVisible(show_erosion)
        self.erosion_list.setVisible(show_erosion)

        if strat in ("scale_paleo", "scale_all"):
            self.bounds_label.setText("缩放倍率范围")
            self.bound_lo_spin.setRange(0.2, 3.0)
            self.bound_hi_spin.setRange(0.3, 5.0)
            self.bound_lo_spin.setDecimals(2)
            self.bound_hi_spin.setDecimals(2)
            self.bound_lo_spin.setSuffix(" 倍")
            self.bound_hi_spin.setSuffix(" 倍")
            self.bound_lo_spin.setValue(0.55)
            self.bound_hi_spin.setValue(2.00)
        elif strat == "selected_nodes":
            self.bounds_label.setText("热流搜索范围")
            self.bound_lo_spin.setRange(15.0, 200.0)
            self.bound_hi_spin.setRange(20.0, 220.0)
            self.bound_lo_spin.setDecimals(1)
            self.bound_hi_spin.setDecimals(1)
            self.bound_lo_spin.setSuffix(" mW/m²")
            self.bound_hi_spin.setSuffix(" mW/m²")
            self.bound_lo_spin.setValue(30.0)
            self.bound_hi_spin.setValue(120.0)
        elif strat == "rifting_beta":
            self.bounds_label.setText("拉伸因子 β 范围")
            self.bound_lo_spin.setRange(1.01, 4.0)
            self.bound_hi_spin.setRange(1.05, 5.0)
            self.bound_lo_spin.setDecimals(2)
            self.bound_hi_spin.setDecimals(2)
            self.bound_lo_spin.setSuffix("")
            self.bound_hi_spin.setSuffix("")
            self.bound_lo_spin.setValue(1.05)
            self.bound_hi_spin.setValue(3.50)
        else:
            self.bounds_label.setText("剥蚀厚度范围")
            self.bound_lo_spin.setRange(0.0, 5000.0)
            self.bound_hi_spin.setRange(50.0, 6000.0)
            self.bound_lo_spin.setDecimals(0)
            self.bound_hi_spin.setDecimals(0)
            self.bound_lo_spin.setSuffix(" m")
            self.bound_hi_spin.setSuffix(" m")
            self.bound_lo_spin.setValue(0.0)
            self.bound_hi_spin.setValue(2500.0)

    def collect_spec(self) -> dict[str, Any]:
        mode = self._current_mode()
        strat = self._current_strategy()
        lo, hi = self.bound_lo_spin.value(), self.bound_hi_spin.value()
        if hi <= lo:
            raise ValueError("搜索上限必须严格大于下限。")

        spec: dict[str, Any] = {
            "mode": mode,
            "hf_strategy": str(self.hf_strategy_combo.currentData() or "scale_paleo"),
            "joint_secondary": str(self.joint_sec_combo.currentData() or "scale_paleo"),
            "ro_metric": str(self.metric_combo.currentData() or "rmse"),
            "selected_hf_ages": [float(it.data(Qt.ItemDataRole.UserRole)) for it in self.hf_nodes_list.selectedItems()],
            "rifting_episode_index": max(int(self.rift_ep_combo.currentData() or 0), 0),
            "erosion_event_names": [str(it.data(Qt.ItemDataRole.UserRole)) for it in self.erosion_list.selectedItems()],
        }
        if strat in ("scale_paleo", "scale_all"):
            spec["scale_bounds"] = (lo, hi)
        elif strat == "selected_nodes":
            if not spec["selected_hf_ages"]:
                raise ValueError("请至少勾选 1 个历史热流控制点。")
            spec["hf_bounds"] = (lo, hi)
        elif strat == "rifting_beta":
            if not (self._payload.get("rifting_episodes") or []):
                raise ValueError("当前井尚未配置裂谷幕次，请先在「热流史/SWIT」中设置裂谷参数。")
            spec["beta_bounds"] = (lo, hi)
        elif strat == "erosion":
            if not spec["erosion_event_names"]:
                raise ValueError("当前井缺少或未选中剥蚀事件 (Type=E)。")
            spec["erosion_bounds"] = (lo, hi)
        return spec

    def _draw_placeholder(self) -> None:
        _configure_fonts()
        fig = Figure(figsize=(8.0, 4.2), dpi=105, facecolor="#FFFFFF")
        ax = fig.add_subplot(111)
        ax.text(
            0.5,
            0.5,
            "请在左侧选择反演模式与搜索范围，\n点击「开始反演计算」查看反演前后 Ro / BHT 标定对比。",
            ha="center",
            va="center",
            fontsize=12.5,
            color="#64748B",
        )
        ax.set_axis_off()
        self.canvas.figure.clear()
        self.canvas.figure = fig
        fig.set_canvas(self.canvas)
        self.canvas.draw_idle()

    def start_inversion(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            spec = self.collect_spec()
        except ValueError as exc:
            QMessageBox.warning(self, "参数需要调整", str(exc))
            return

        self._cancel_event.clear()
        self.run_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.apply_btn.setEnabled(False)
        self.progress_bar.setValue(2)
        self.status_label.setText("正在启动反演计算…")

        self._worker = _InversionWorkerThread(self._payload, spec, self._cancel_event, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.succeeded.connect(self._on_succeeded)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._worker.start()

    def stop_inversion(self) -> None:
        self._cancel_event.set()
        self.stop_btn.setEnabled(False)
        self.status_label.setText("正在停止反演…")

    def _on_progress(self, pct: int, msg: str) -> None:
        self.progress_bar.setValue(pct)
        self.status_label.setText(msg)

    def _on_succeeded(self, res: dict[str, Any]) -> None:
        self.last_result = res
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.apply_btn.setEnabled(True)
        self.style_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.status_label.setText(f"反演完成（共 {res['eval_count']} 次正演）。请核对右侧拟合图后决定是否应用。")
        self.summary_label.setText(res["summary_text"])

        changes = res.get("param_changes") or []
        self.param_table.setRowCount(len(changes))
        for r, item in enumerate(changes):
            vals = (
                str(item["name"]),
                f"{float(item['before']):g}",
                f"{float(item['after']):g}",
                f"{float(item['delta']):+g}",
                str(item["unit"]),
            )
            for c, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                if c in (1, 2, 3):
                    it.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.param_table.setItem(r, c, it)

        fig = build_inversion_comparison_figure(res, dpi=105)
        apply_figure_style(fig, self.plot_style)
        reset_toolbar_dialogs(self.toolbar)
        self.canvas.figure.clear()
        self.canvas.figure = fig
        fig.set_canvas(self.canvas)
        self.toolbar.update()
        self.canvas.draw_idle()

    def _on_failed(self, msg: str) -> None:
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText(f"反演失败：{msg}")
        QMessageBox.warning(self, "反演计算失败", msg)

    def _on_cancelled(self) -> None:
        self.run_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.progress_bar.setValue(0)
        self.status_label.setText("反演已取消。")

    def apply_plot_style_inplace(self, new_style: FigureStyle) -> None:
        self.plot_style = apply_basin_style_inplace(self.canvas, None, self.plot_style, new_style)

    def choose_plot_style(self) -> None:
        updated = open_basin_style_dialog(
            self,
            self.plot_style,
            on_apply=self.apply_plot_style_inplace,
            default_style=default_basin_figure_style(24.0, 11.5, dpi=200),
        )
        if updated is not None:
            self.apply_plot_style_inplace(updated)

    def choose_export_figure(self) -> None:
        if self.last_result is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出反演对比图件",
            f"{self._payload.get('well_name', 'basin')}_inversion_calibration.png",
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
        )
        if not path:
            return
        try:
            self.canvas.figure.savefig(path, dpi=self.plot_style.dpi)
            self.status_label.setText(f"已导出反演对比图：{Path(path)}")
        except Exception as exc:
            QMessageBox.warning(self, "导出失败", str(exc))

    def _on_apply_accept(self) -> None:
        if self.last_result is None:
            return
        self.applied_payload = deepcopy(self.last_result["updated_payload"])
        self.accept()

    def closeEvent(self, event) -> None:
        self._cancel_event.set()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(3000)
        self.screen_guard.detach()
        super().closeEvent(event)
