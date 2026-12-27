"""Industrial central MDI and embedded result viewer for 1D Basin Modeling."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from ..charts import FigureStyle
from ..plot_frame import PlotResizeControls
from ..ui_style import AspectPreview
from .plotting import (
    apply_figure_style,
    build_burial_and_maturity_figure,
    build_dashboard_2x2_figure,
    build_overpressure_history_figure,
    build_present_calibration_figure,
    build_source_rock_kinetics_figure,
)
from .service import export_excel_workbook, load_observed_bht, load_simulation_bundle
from .widgets import (
    KpiCard,
    apply_basin_style_inplace,
    default_basin_figure_style,
    open_basin_style_dialog,
    reset_toolbar_dialogs,
)


CHART_ITEMS = (
    ("dashboard_2x2", "00 综合 2×2 四图总览"),
    ("burial_maturity", "01 埋藏史、地温与成熟度 (Easy%Ro)"),
    ("present_calibration", "02 现今地温、Ro 标定与热导率/孔隙度"),
    ("source_rock_kinetics", "03 烃源岩生排烃演化 (Burnham '89)"),
    ("overpressure_history", "04 1D 古超压演化与成因分解"),
)


class BasinModelingResultView(QWidget):
    """Industrial KPI + interactive multi-chart viewer with PNG/SVG/PDF & Excel report export."""

    def __init__(self, run_dir: str | Path | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(0, 0)
        self.run_dir: Path | None = None
        self.summary: dict[str, Any] | None = None
        self.result = None
        self.obs_tvd = None
        self.obs_ro = None
        self.obs_bht_tvd = None
        self.obs_bht_temp = None
        self.result_no_sekiguchi = None
        self.current_figure: Figure | None = None
        self.plot_style = default_basin_figure_style(width_cm=26.0, height_cm=16.0, dpi=300)
        self._default_size_cm: tuple[float, float] = (26.0, 16.0)
        self._style_customized = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)

        # 1. Compact 5-card KPI calibration dashboard strip
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(6)
        self.kpi_thick = KpiCard("0 Ma 厚度最大误差", "#0D9488")
        self.kpi_temp = KpiCard("现今底界温度", "#DC2626")
        self.kpi_ro = KpiCard("实测 Ro 拟合 RMSE", "#2563EB")
        self.kpi_src = KpiCard("主力烃源岩 Ro / TR", "#D97706")
        self.kpi_op = KpiCard("峰值古超压", "#7C3AED")
        for card in (self.kpi_thick, self.kpi_temp, self.kpi_ro, self.kpi_src, self.kpi_op):
            kpi_row.addWidget(card, 1)
        layout.addLayout(kpi_row)

        # 2. Compact industrial view control strip
        bar_frame = QFrame()
        bar_frame.setStyleSheet("QFrame { background: #F8FAFC; border: 1px solid #D1DCE6; border-radius: 3px; }")
        controls = QHBoxLayout(bar_frame)
        controls.setContentsMargins(6, 4, 6, 4)
        controls.setSpacing(6)

        self.chart_combo = QComboBox()
        for key, label in CHART_ITEMS:
            self.chart_combo.addItem(label, key)
        self.chart_combo.setCurrentIndex(1)  # Default to Figure 01 Burial & Maturity
        self.chart_combo.setMinimumWidth(210)
        controls.addWidget(QLabel("图件"))
        controls.addWidget(self.chart_combo)

        self.source_label = QLabel("烃源岩层")
        self.source_combo = QComboBox()
        self.source_combo.setMinimumWidth(85)
        controls.addWidget(self.source_label)
        controls.addWidget(self.source_combo)

        self.target_label = QLabel("压力分解层")
        self.target_edit = QLineEdit()
        self.target_edit.setPlaceholderText("Es3, Es4scs, Es4scx")
        self.target_edit.setMinimumWidth(120)
        self.target_edit.setMaximumWidth(180)
        controls.addWidget(self.target_label)
        controls.addWidget(self.target_edit, 1)

        controls.addStretch()
        self.refresh_button = QPushButton("刷新")
        self.style_button = QPushButton("字体/样式…")
        self.copy_button = QPushButton("复制图片")
        self.copy_button.setToolTip("复制当前高清图件到剪贴板（≥300 DPI），可直接 Ctrl+V 粘贴到 Word/PPT")
        self.export_button = QPushButton("导出图件…")
        self.export_all_button = QPushButton("批量导图…")
        self.export_excel_button = QPushButton("导出 Excel…")
        self.register_well_button = QPushButton("写回井库对比")
        self.register_well_button.setToolTip("将 0 Ma 模拟孔隙压力/超压/地温/Ro 曲线注册回项目井库，与实测压力、Eaton 及机器学习预测同图叠加对比")
        self.open_dir_button = QPushButton("打开目录")
        for btn in (
            self.refresh_button,
            self.style_button,
            self.copy_button,
            self.export_button,
            self.export_all_button,
            self.export_excel_button,
            self.register_well_button,
            self.open_dir_button,
        ):
            controls.addWidget(btn)
        layout.addWidget(bar_frame)

        # 3. Main view tabs (Plot Canvas vs Tables)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        plot_tab = QWidget()
        plot_layout = QVBoxLayout(plot_tab)
        plot_layout.setContentsMargins(2, 2, 2, 2)
        plot_layout.setSpacing(2)
        self.canvas = FigureCanvasQTAgg(Figure(facecolor="#FFFFFF"))
        self.canvas.setMinimumSize(0, 0)
        self.canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)
        self.toolbar.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        plot_layout.addWidget(self.toolbar)

        self.aspect_preview = AspectPreview(self.canvas)
        self.preview_controls = PlotResizeControls(self.aspect_preview, "basin_result", self)
        plot_layout.addWidget(self.preview_controls)

        self.preview_scroll = QScrollArea()
        self.preview_scroll.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.preview_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.preview_scroll.setMinimumSize(0, 0)
        self.preview_scroll.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.preview_scroll.setWidget(self.aspect_preview)
        plot_layout.addWidget(self.preview_scroll, 1)
        self.tabs.addTab(plot_tab, "图件画布")

        # Tab 2: Summary & Tables
        summary_tab = QWidget()
        summary_layout = QVBoxLayout(summary_tab)
        summary_layout.setContentsMargins(6, 6, 6, 6)
        self.summary_text = QPlainTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setMaximumHeight(135)
        self.summary_text.setStyleSheet("font-family: 'Consolas', 'Microsoft YaHei UI'; font-size: 12px;")
        summary_layout.addWidget(self.summary_text)

        tables_split = QSplitter(Qt.Orientation.Horizontal)
        self.thickness_table = QTableWidget(0, 4)
        self.thickness_table.setHorizontalHeaderLabels(["地层", "目标厚度(m)", "模拟厚度(m)", "误差(m)"])
        self.thickness_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.thickness_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.thickness_table.verticalHeader().setDefaultSectionSize(25)
        self.thickness_table.setAlternatingRowColors(True)
        tables_split.addWidget(self.thickness_table)

        self.op_table = QTableWidget(0, 7)
        self.op_table.setHorizontalHeaderLabels([
            "地层", "峰值超压(MPa)", "峰值年龄(Ma)", "欠压实(MPa)", "生烃增量(MPa)", "0Ma超压(MPa)", "压力系数",
        ])
        self.op_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.op_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.op_table.verticalHeader().setDefaultSectionSize(25)
        self.op_table.setAlternatingRowColors(True)
        tables_split.addWidget(self.op_table)
        tables_split.setSizes([340, 680])
        summary_layout.addWidget(tables_split, 1)
        self.tabs.addTab(summary_tab, "摘要与校验表")

        # Tab 3: Ro Calibration Detail
        self.ro_table = QTableWidget(0, 4)
        self.ro_table.setHorizontalHeaderLabels(["垂深 TVD (m)", "实测 Ro (%)", "模拟 Easy%Ro (%)", "误差 (%)"])
        self.ro_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ro_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.ro_table.verticalHeader().setDefaultSectionSize(25)
        self.ro_table.setAlternatingRowColors(True)
        self.tabs.addTab(self.ro_table, "实测 Ro 标定明细")

        # Tab 4: Paleo-pressure & Tectonic Expulsion Diagnostics
        self.paleo_table = QTableWidget(0, 9)
        self.paleo_table.setHorizontalHeaderLabels([
            "目标层位", "年龄 (Ma)", "用途", "目标压力(MPa)", "排烃前(MPa)",
            "排烃后(MPa)", "排油(mg/g)", "排气(mg/g)", "诊断说明",
        ])
        self.paleo_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.paleo_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.paleo_table.horizontalHeader().setStretchLastSection(True)
        self.paleo_table.verticalHeader().setDefaultSectionSize(25)
        self.paleo_table.setAlternatingRowColors(True)
        self.tabs.addTab(self.paleo_table, "古压力与构造排烃诊断")

        from .widgets import install_table_copy_shortcut
        for tbl in (self.thickness_table, self.op_table, self.ro_table, self.paleo_table):
            install_table_copy_shortcut(tbl)

        self.status_label = QLabel("尚未载入 1D 盆地模拟成果。请运行模拟或从项目对象树打开已有成果。")
        self.status_label.setStyleSheet("color: #475569; font-size: 11px;")
        layout.addWidget(self.status_label)

        self.chart_combo.currentIndexChanged.connect(self.redraw)
        self.source_combo.currentIndexChanged.connect(self.redraw)
        self.target_edit.editingFinished.connect(self.redraw)
        self.refresh_button.clicked.connect(self.redraw)
        self.style_button.clicked.connect(self.choose_plot_style)
        self.copy_button.clicked.connect(self.copy_to_clipboard)
        self.export_button.clicked.connect(self.choose_export_current)
        self.export_all_button.clicked.connect(self.choose_export_all)
        self.export_excel_button.clicked.connect(self.choose_export_excel)
        self.register_well_button.clicked.connect(self.register_curves_to_project_library)
        self.open_dir_button.clicked.connect(self.open_run_dir)

        from ..plot_settings import install_hover_cursor, register_plot_style_target
        install_hover_cursor(self.canvas, value_provider=self._hover_readout)
        register_plot_style_target(self, "apply_plot_style_inplace")

        self._set_loaded(False)
        if run_dir is not None:
            self.load_run(run_dir)

    def _hover_readout(self, ax, x: float, y: float) -> str | None:
        from .widgets import format_basin_burial_hover
        key = self.chart_combo.currentData()
        if self.result is not None and key == "burial_maturity" and self.canvas.figure.axes and ax is self.canvas.figure.axes[0]:
            return format_basin_burial_hover(self.result, x, y)
        return None

    def copy_to_clipboard(self) -> None:
        from ..plot_settings import copy_figure_to_clipboard
        if self.result is None:
            return
        try:
            w, h, dpi = copy_figure_to_clipboard(self.canvas, self.plot_style)
            self.status_label.setText(f"已复制高清图件到剪贴板（{w} × {h} px，{dpi} DPI），可直接 Ctrl+V 粘贴。")
        except Exception as exc:
            QMessageBox.warning(self, "复制图片失败", str(exc))

    def _set_loaded(self, loaded: bool) -> None:
        for widget in (
            self.chart_combo,
            self.source_combo,
            self.target_edit,
            self.refresh_button,
            self.style_button,
            self.copy_button,
            self.export_button,
            self.export_all_button,
            self.export_excel_button,
            self.register_well_button,
            self.open_dir_button,
        ):
            widget.setEnabled(loaded)

    def register_curves_to_project_library(self) -> None:
        if self.result is None or self.run_dir is None:
            return
        from .service import export_present_depth_curves_csv
        well = (self.summary or {}).get("well_name", "BasinWell")
        main_win = self.window()
        registrar = getattr(main_win, "register_basin_curves_to_library", None)
        try:
            csv_path, curve_refs = export_present_depth_curves_csv(
                self.result, well, self.run_dir / f"basin_curves_{well}.csv"
            )
            if callable(registrar):
                registrar(well, curve_refs, open_viewer=True)
                self.status_label.setText(f"已将 {well} 的 1D 模拟曲线写回项目井库并打开对比：{csv_path.name}")
            else:
                self.status_label.setText(f"已导出 1D 模拟深度曲线：{csv_path}")
                QMessageBox.information(self, "曲线已导出", f"已导出标准深度曲线表：\n{csv_path}")
        except Exception as exc:
            QMessageBox.warning(self, "写回井库失败", str(exc))

    def select_chart(self, chart_key: str) -> None:
        self.tabs.setCurrentIndex(0)
        idx = self.chart_combo.findData(chart_key)
        if idx >= 0:
            self.chart_combo.setCurrentIndex(idx)

    def show_summary_tables(self) -> None:
        self.tabs.setCurrentIndex(1)

    def load_run(self, run_dir: str | Path) -> None:
        folder = Path(run_dir).resolve()
        summary, result, obs_tvd, obs_ro, result_nosek = load_simulation_bundle(folder)
        obs_bht_tvd, obs_bht_temp = load_observed_bht(folder)
        self.run_dir = folder
        self.summary = summary
        self.result = result
        self.obs_tvd = obs_tvd
        self.obs_ro = obs_ro
        self.obs_bht_tvd = obs_bht_tvd
        self.obs_bht_temp = obs_bht_temp
        self.result_no_sekiguchi = result_nosek

        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        for fm in result.formation_names:
            self.source_combo.addItem(fm, fm)
        primary_src = summary.get("primary_source_formation") or (result.formation_names[-1] if result.formation_names else "")
        idx = self.source_combo.findData(primary_src)
        if idx >= 0:
            self.source_combo.setCurrentIndex(idx)
        self.source_combo.blockSignals(False)

        targets = summary.get("target_formations") or []
        self.target_edit.setText(", ".join(targets))

        self._populate_kpis_and_tables()
        self._set_loaded(True)
        self.redraw()

    def _populate_kpis_and_tables(self) -> None:
        assert self.summary is not None
        s = self.summary
        th = s.get("thermal_summary", {})
        ro_cal = s.get("ro_calibration", {})

        max_err = float(s.get("max_thickness_error_m", 0.0))
        self.kpi_thick.set_metric(
            f"{max_err:.3f} m",
            "收敛达标 (< 0.4 m)" if max_err < 0.4 else "请检查压实参数",
            "#0F766E" if max_err < 0.4 else "#B45309",
        )
        t_bot = float(th.get("bottom_temp_c", 0.0))
        z_bot = float(th.get("bottom_depth_m", 0.0))
        grad = float(th.get("avg_geothermal_gradient_c_per_100m", 0.0))
        self.kpi_temp.set_metric(f"{t_bot:.2f} °C", f"底深 {z_bot:.0f} m · {grad:.2f} °C/100m", "#B91C1C")

        if ro_cal.get("count", 0) > 0 and ro_cal.get("rmse") is not None:
            self.kpi_ro.set_metric(
                f"{ro_cal['rmse']:.4f} %",
                f"{ro_cal['count']} 点 · MAE {ro_cal['mae']:.4f}%",
                "#1D4ED8",
            )
        else:
            self.kpi_ro.set_metric("未标定", "无实测 Ro 点", "#64748B")

        src_list = s.get("source_rock_summary", [])
        if src_list:
            src0 = src_list[0]
            self.kpi_src.set_metric(
                f"{src0['present_ro_mid']:.3f}% / {src0['present_tr_pct']:.1f}%",
                f"{src0['formation']} · 生烃 {src0['present_gen_mg_g_toc']:.1f} mg/g",
                "#B45309",
            )
        else:
            self.kpi_src.set_metric("未指定", "未设置烃源岩层", "#64748B")

        op_rows = s.get("overpressure_summary", [])
        if op_rows:
            best_op = max(op_rows, key=lambda item: float(item.get("peak_overpressure_mpa", 0.0)))
            # Prefer primary source rock overpressure if present
            if src_list:
                src_op = next((o for o in op_rows if o["formation"] == src_list[0]["formation"]), best_op)
            else:
                src_op = best_op
            self.kpi_op.set_metric(
                f"{src_op['peak_overpressure_mpa']:.2f} MPa",
                f"{src_op['formation']} @ {src_op['peak_age_ma']:.1f} Ma (现今 {src_op['present_overpressure_mpa']:.2f})",
                "#6D28D9",
            )
        else:
            self.kpi_op.set_metric("—", "", "#64748B")

        lines = [
            f"模拟井：{s.get('well_name', '')}  |  成果目录：{s.get('run_dir', '')}",
            f"0 Ma 最大厚度误差：{max_err:.3f} m  |  现今底界温度 ({z_bot:.1f} m)：{t_bot:.2f} °C (平均地温梯度 {grad:.2f} °C/100m)",
        ]
        if th.get("bottom_temp_no_sekiguchi_c") is not None:
            lines.append(
                f"无 Sekiguchi 校正对照底界温度：{th['bottom_temp_no_sekiguchi_c']:.2f} °C "
                f"(差值 {t_bot - th['bottom_temp_no_sekiguchi_c']:+.2f} °C)"
            )
        if ro_cal.get("count", 0) > 0:
            lines.append(
                f"实测 Ro 拟合（{ro_cal['count']} 点）：RMSE = {ro_cal['rmse']:.4f} %，"
                f"MAE = {ro_cal['mae']:.4f} %，平均偏差 = {ro_cal['bias']:+.4f} %"
            )
        bht_cal = s.get("bht_calibration", {})
        if bht_cal.get("count", 0) > 0:
            lines.append(
                f"实测地温 BHT 拟合（{bht_cal['count']} 点）：RMSE = {bht_cal['rmse']:.2f} °C，"
                f"MAE = {bht_cal['mae']:.2f} °C，平均偏差 = {bht_cal['bias']:+.2f} °C"
            )
        for src in src_list:
            lines.append(
                f"烃源岩 {src['formation']} ({src['kinetic_name']}, TOC={src['toc_wt_pct']}%, HI={src['hi_mg_g']}): "
                f"现今温度 {src['present_temp_mid_c']:.2f} °C，Ro={src['present_ro_mid']:.3f}%，"
                f"TR={src['present_tr_pct']:.2f}%，累计生烃 {src['present_gen_mg_g_toc']:.2f} mg/g TOC"
            )
        self.summary_text.setPlainText("\n".join(lines))

        def set_num_row(table: QTableWidget, row_idx: int, values: tuple[str, ...]) -> None:
            for c, txt in enumerate(values):
                item = QTableWidgetItem(txt)
                if c > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row_idx, c, item)

        thick_rows = s.get("thickness_check", [])
        self.thickness_table.setRowCount(len(thick_rows))
        for r, item in enumerate(thick_rows):
            set_num_row(
                self.thickness_table,
                r,
                (
                    str(item["formation"]),
                    f"{float(item['target_thick_m']):.1f}",
                    f"{float(item['simulated_thick_m']):.2f}",
                    f"{float(item['diff_m']):+.2f}",
                ),
            )

        self.op_table.setRowCount(len(op_rows))
        for r, item in enumerate(op_rows):
            set_num_row(
                self.op_table,
                r,
                (
                    str(item["formation"]),
                    f"{float(item['peak_overpressure_mpa']):.2f}",
                    f"{float(item['peak_age_ma']):.1f}",
                    f"{float(item['peak_compaction_mpa']):.2f}",
                    f"{float(item['peak_hc_increment_mpa']):+.2f}",
                    f"{float(item['present_overpressure_mpa']):.2f}",
                    f"{float(item['present_pressure_coeff']):.3f}",
                ),
            )

        pts = ro_cal.get("points", [])
        self.ro_table.setRowCount(len(pts))
        for r, pt in enumerate(pts):
            for c, txt in enumerate((
                f"{float(pt['tvd_m']):.2f}",
                f"{float(pt['obs_ro']):.3f}",
                f"{float(pt['sim_ro']):.4f}",
                f"{float(pt['diff']):+.4f}",
            )):
                item = QTableWidgetItem(txt)
                item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.ro_table.setItem(r, c, item)

        paleo_rows = s.get("paleo_pressure_diagnostics", [])
        self.paleo_table.setRowCount(len(paleo_rows))
        for r, rec in enumerate(paleo_rows):
            age_txt = f"{rec.get('age_ma', '')}" if rec.get("end_age_ma") is None else f"{rec.get('age_ma', '')}~{rec.get('end_age_ma', '')}"
            role_txt = "构造泄压" if rec.get("role") == "tectonic_expulsion" else "标定对比"
            fmt_num = lambda v: "—" if v is None else f"{float(v):.2f}"
            fm_txt = str(rec.get("formation", ""))
            if rec.get("depth_m") is not None:
                fm_txt = f"{fm_txt} ({float(rec['depth_m']):g} m)"
            vals = (
                fm_txt,
                age_txt,
                role_txt,
                fmt_num(rec.get("target_pp_mpa")),
                fmt_num(rec.get("pre_pp_mpa")),
                fmt_num(rec.get("post_pp_mpa")),
                f"{float(rec.get('expelled_oil_mg_g_toc', 0.0)):.2f}",
                f"{float(rec.get('expelled_gas_mg_g_toc', 0.0)):.2f}",
                str(rec.get("message", "")),
            )
            for c, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if c in (3, 4, 5, 6, 7):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.paleo_table.setItem(r, c, item)

    def _selected_targets(self) -> list[str]:
        raw = [v.strip() for v in self.target_edit.text().replace("，", ",").split(",") if v.strip()]
        if self.result is None:
            return raw
        valid = [fm for fm in raw if fm in self.result.horizon_traces]
        if valid:
            return valid
        return list((self.summary or {}).get("target_formations") or self.result.formation_names[-min(3, len(self.result.formation_names)):])

    def build_figure(self, chart_key: str, dpi: int = 120) -> Figure:
        assert self.result is not None
        if chart_key == "dashboard_2x2":
            fm = self.source_combo.currentData() or self.result.formation_names[-1]
            return build_dashboard_2x2_figure(
                self.result,
                obs_ro_tvd=self.obs_tvd,
                obs_ro_val=self.obs_ro,
                source_fm=fm,
                target_fms=self._selected_targets(),
                result_no_sekiguchi=self.result_no_sekiguchi,
                dpi=dpi,
            )
        if chart_key == "burial_maturity":
            return build_burial_and_maturity_figure(self.result, dpi=dpi)
        if chart_key == "present_calibration":
            return build_present_calibration_figure(
                self.result,
                obs_ro_tvd=self.obs_tvd,
                obs_ro_val=self.obs_ro,
                result_no_sekiguchi=self.result_no_sekiguchi,
                dpi=dpi,
            )
        if chart_key == "source_rock_kinetics":
            fm = self.source_combo.currentData() or self.result.formation_names[-1]
            kin_label = (self.summary or {}).get("primary_kinetic_label", "Burnham '89")
            return build_source_rock_kinetics_figure(self.result, fm, kinetic_label=kin_label, dpi=dpi)
        if chart_key == "overpressure_history":
            return build_overpressure_history_figure(self.result, self._selected_targets(), dpi=dpi)
        raise ValueError(f"Unknown chart type: {chart_key}")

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

    def redraw(self, *_) -> None:
        if self.result is None:
            return
        chart_key = self.chart_combo.currentData() or "burial_maturity"
        show_src = chart_key in ("source_rock_kinetics", "dashboard_2x2")
        show_tgt = chart_key in ("overpressure_history", "dashboard_2x2")
        self.source_label.setVisible(show_src)
        self.source_combo.setVisible(show_src)
        self.target_label.setVisible(show_tgt)
        self.target_edit.setVisible(show_tgt)

        fig = self.build_figure(chart_key, dpi=105)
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
        old = self.canvas.figure
        old.clear()
        self.canvas.figure = fig
        fig.set_canvas(self.canvas)
        self.current_figure = fig
        self.toolbar.update()
        self.aspect_preview.set_plot_size(w_cm, h_cm)
        self.canvas.draw_idle()
        self.status_label.setText(f"当前视图：{self.chart_combo.currentText()}  |  成果路径：{self.run_dir}")

    def export_current_figure(self, target_path: str | Path, dpi: int | None = None) -> Path:
        if self.result is None:
            raise ValueError("尚未载入模拟成果，无法导出。")
        path = Path(target_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out_dpi = int(dpi or self.plot_style.dpi or 300)
        fig = self.canvas.figure if (self.current_figure is not None and self.canvas.figure.axes) else self.build_figure(self.chart_combo.currentData() or "burial_maturity", dpi=out_dpi)
        old_dpi = fig.dpi
        try:
            fig.savefig(path, dpi=out_dpi)
        finally:
            fig.set_dpi(old_dpi)
            self.canvas.draw_idle()
        return path

    def export_all_figures(self, target_dir: str | Path, fmt: str = "png", dpi: int | None = None) -> list[Path]:
        if self.result is None:
            raise ValueError("尚未载入模拟成果，无法导出。")
        out_dir = Path(target_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_dpi = int(dpi or self.plot_style.dpi or 300)
        ext = fmt.lower().lstrip(".")
        saved: list[Path] = []
        mapping = (
            ("burial_maturity", f"01_埋藏史与热演化_Ro.{ext}"),
            ("present_calibration", f"02_现今温度与Ro标定拟合.{ext}"),
            ("source_rock_kinetics", f"03_烃源岩生排烃演化.{ext}"),
            ("overpressure_history", f"04_古压力演化史.{ext}"),
            ("dashboard_2x2", f"00_综合四图总览.{ext}"),
        )
        for key, filename in mapping:
            fig = self.build_figure(key, dpi=out_dpi)
            apply_figure_style(fig, self.plot_style)
            FigureCanvasAgg(fig)
            target = out_dir / filename
            fig.savefig(target, dpi=out_dpi)
            saved.append(target)
        return saved

    def choose_export_current(self) -> None:
        if self.result is None:
            return
        chart_key = self.chart_combo.currentData() or "burial_maturity"
        default_dir = str(self.run_dir or Path.cwd())
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出当前盆地模拟图件",
            str(Path(default_dir) / f"{chart_key}.png"),
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)",
        )
        if not path:
            return
        try:
            saved = self.export_current_figure(path)
            self.status_label.setText(f"已导出图件：{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "导出图件失败", str(exc))

    def choose_export_all(self) -> None:
        if self.result is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "选择批量导出目录", str(self.run_dir or Path.cwd()))
        if not folder:
            return
        try:
            saved = []
            for fmt in ("png", "svg", "pdf"):
                saved.extend(self.export_all_figures(folder, fmt=fmt))
            self.status_label.setText(f"已批量导出 {len(saved)} 个图件文件（PNG/SVG/PDF）至：{folder}")
        except Exception as exc:
            QMessageBox.warning(self, "批量导出失败", str(exc))

    def choose_export_excel(self) -> None:
        if self.run_dir is None:
            return
        well = (self.summary or {}).get("well_name", "basin_model")
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出综合 Excel 成果簿",
            str(self.run_dir / f"{well}_1D盆地模拟成果.xlsx"),
            "Excel 工作簿 (*.xlsx)",
        )
        if not path:
            return
        try:
            saved = export_excel_workbook(self.run_dir, path)
            self.status_label.setText(f"已导出综合 Excel 成果簿：{saved}")
        except Exception as exc:
            QMessageBox.warning(self, "导出 Excel 失败", str(exc))

    def open_run_dir(self) -> None:
        if self.run_dir is not None and self.run_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.run_dir)))
