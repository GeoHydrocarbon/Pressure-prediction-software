"""Industrial UI primitives for 1D Basin Modeling: lithology bars, event badges, KPI cards, and flat plot toolbar."""
from __future__ import annotations

import json
from dataclasses import replace
from typing import Callable

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

from ..charts import FigureStyle
from ..plot_settings import link_dimensions
from ..ui_style import WindowBoundsGuard
from .lithology import LITHOLOGY_COLORS, LITHOLOGY_ORDER
from .plotting import apply_figure_style


class EventTypeBadgeDelegate(QStyledItemDelegate):
    """Render 'F' (Deposition) and 'E' (Erosion) as crisp industrial status pills."""

    def sizeHint(self, option, index) -> QSize:
        return QSize(76, 27)

    def paint(self, painter: QPainter, option, index) -> None:
        text = str(index.data() or "").strip().upper()
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if option.state & option.state.State_Selected:
            painter.fillRect(option.rect, QColor("#DCEBF7"))
        pill_rect = option.rect.adjusted(6, 4, -6, -4)
        if text == "E":
            bg, border, fg, label = "#FEF3C7", "#F59E0B", "#92400E", "E · 剥蚀"
        else:
            bg, border, fg, label = "#E0F2FE", "#38BDF8", "#075985", "F · 沉积"
        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(border), 1.0))
        painter.drawRoundedRect(pill_rect, 3, 3)
        font = QFont(option.font)
        font.setPointSize(max(font.pointSize() - 1, 8))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(fg))
        painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, label)
        painter.restore()


class LithologyBarDelegate(QStyledItemDelegate):
    """Render a compact horizontal stacked lithology color bar inside a table cell."""

    def paint(self, painter: QPainter, option, index) -> None:
        raw = index.data(Qt.ItemDataRole.UserRole)
        mix = {}
        if isinstance(raw, dict):
            mix = raw
        elif isinstance(raw, str) and raw.startswith("{"):
            try:
                mix = json.loads(raw)
            except ValueError:
                mix = {}

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if option.state & option.state.State_Selected:
            painter.fillRect(option.rect, QColor("#DCEBF7"))

        bar_rect = option.rect.adjusted(6, 6, -6, -6)
        items = [(k, float(mix.get(k, 0.0))) for k in LITHOLOGY_ORDER if float(mix.get(k, 0.0)) > 0.0]
        total = sum(v for _, v in items)
        if total <= 0.0:
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(option.rect, Qt.AlignmentFlag.AlignCenter, str(index.data() or "—"))
            painter.restore()
            return

        x = float(bar_rect.left())
        width = float(bar_rect.width())
        for lith, val in items:
            seg_w = width * (val / total)
            seg_rect = QRect(int(round(x)), bar_rect.top(), max(int(round(seg_w)), 1), bar_rect.height())
            painter.fillRect(seg_rect, QColor(LITHOLOGY_COLORS[lith]))
            x += seg_w

        painter.setPen(QPen(QColor("#64748B"), 0.8))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(bar_rect)
        painter.restore()


class KpiCard(QFrame):
    """Compact industrial KPI summary metric card."""

    def __init__(self, title: str, accent_color: str = "#1E5B88", parent: QWidget | None = None):
        super().__init__(parent)
        self.setObjectName("basinKpiCard")
        self.setStyleSheet(
            f"QFrame#basinKpiCard {{ background: #FFFFFF; border: 1px solid #D1DCE6; "
            f"border-left: 3px solid {accent_color}; border-radius: 3px; }}"
        )
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(70)
        self.setMaximumHeight(76)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 10, 6)
        layout.setSpacing(2)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("statusMessage")
        self.title_label.setStyleSheet("color: #64748B; font-size: 11px; font-weight: 500;")
        layout.addWidget(self.title_label)

        self.value_label = QLabel("—")
        self.value_label.setObjectName("statusMessage")
        self.value_label.setStyleSheet("color: #0F172A; font-size: 15px; font-weight: 700; font-family: 'Consolas', 'Microsoft YaHei UI';")
        layout.addWidget(self.value_label)

        self.sub_label = QLabel("")
        self.sub_label.setObjectName("statusMessage")
        self.sub_label.setStyleSheet("color: #475569; font-size: 10px;")
        layout.addWidget(self.sub_label)

    def set_metric(self, value: str, subtitle: str = "", value_color: str | None = None) -> None:
        self.value_label.setText(value)
        self.sub_label.setText(subtitle)
        if value_color:
            self.value_label.setStyleSheet(
                f"color: {value_color}; font-size: 15px; font-weight: 700; font-family: 'Consolas', 'Microsoft YaHei UI';"
            )


class FlatPlotToolbar(QWidget):
    """Clean industrial Matplotlib navigation bar replacing the bulky default Qt toolbar."""

    def __init__(self, canvas, on_export: Callable[[], None] | None = None, parent: QWidget | None = None):
        super().__init__(parent)
        # Keep hidden NavigationToolbar2QT as the real pan/zoom/home engine
        self._nav = NavigationToolbar2QT(canvas, self)
        self._nav.hide()

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)

        self.home_btn = QPushButton("复位视图")
        self.pan_btn = QPushButton("平移")
        self.pan_btn.setCheckable(True)
        self.zoom_btn = QPushButton("框选缩放")
        self.zoom_btn.setCheckable(True)
        for btn in (self.home_btn, self.pan_btn, self.zoom_btn):
            btn.setMinimumHeight(24)
            btn.setStyleSheet(
                "QPushButton { background: #F8FAFC; border: 1px solid #CBD5E1; border-radius: 3px; padding: 2px 9px; font-size: 11px; }"
                "QPushButton:hover { background: #E2EEF8; border-color: #60A5FA; }"
                "QPushButton:checked { background: #1E5B88; color: white; border-color: #1E5B88; }"
            )
            layout.addWidget(btn)

        layout.addStretch()
        self.export_btn: QPushButton | None = None
        if on_export is not None:
            self.export_btn = QPushButton("导出当前图件…")
            self.export_btn.setMinimumHeight(24)
            self.export_btn.setStyleSheet(
                "QPushButton { background: #FFFFFF; border: 1px solid #94A3B8; border-radius: 3px; padding: 2px 10px; font-size: 11px; color: #1E3A5F; font-weight: 600; }"
                "QPushButton:hover { background: #E2EEF8; border-color: #2563EB; }"
            )
            self.export_btn.clicked.connect(on_export)
            layout.addWidget(self.export_btn)

        self.home_btn.clicked.connect(self._nav.home)
        self.pan_btn.clicked.connect(self._toggle_pan)
        self.zoom_btn.clicked.connect(self._toggle_zoom)

    def _toggle_pan(self) -> None:
        if self.zoom_btn.isChecked():
            self.zoom_btn.setChecked(False)
        self._nav.pan()

    def _toggle_zoom(self) -> None:
        if self.pan_btn.isChecked():
            self.pan_btn.setChecked(False)
        self._nav.zoom()

    def sync_canvas(self) -> None:
        self._nav.update()
        self.pan_btn.setChecked(False)
        self.zoom_btn.setChecked(False)


# ---------------------------------------------------------------------------
# Basin Modeling Safe Plot Style Dialog & In-Place Figure Style Helpers
# ---------------------------------------------------------------------------

PREFERRED_PLOT_FONTS: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "KaiTi",
    "Arial",
    "Times New Roman",
    "Calibri",
    "DejaVu Sans",
)


def default_basin_figure_style(
    width_cm: float = 24.0,
    height_cm: float = 15.0,
    dpi: int = 200,
) -> FigureStyle:
    """Default larger, high-legibility typography for all 1D basin modeling plots."""
    return FigureStyle(
        font_family="Microsoft YaHei",
        font_size=13.5,
        axis_label_size=13.5,
        tick_size=11.5,
        legend_size=10.5,
        title_size=15.0,
        annotation_size=11.5,
        colorbar_label_size=12.5,
        colorbar_tick_size=11.5,
        width_cm=round(float(width_cm), 1),
        height_cm=round(float(height_cm), 1),
        dpi=int(dpi),
        show_title=True,
        title="",
        grid=True,
    )


def reset_toolbar_dialogs(toolbar: NavigationToolbar2QT) -> None:
    """Close and clear cached Matplotlib toolbar child dialogs before replacing a Figure."""
    sub_dlg = getattr(toolbar, "_subplot_dialog", None)
    if sub_dlg is not None:
        try:
            sub_dlg.close()
            sub_dlg.deleteLater()
        except Exception:
            pass
        try:
            toolbar._subplot_dialog = None
        except Exception:
            pass


def apply_basin_style_inplace(
    canvas,
    aspect_preview,
    old_style: FigureStyle,
    new_style: FigureStyle,
) -> FigureStyle:
    """Apply FigureStyle directly to the existing Figure without rebuilding or resetting zoom/aspect."""
    fig = canvas.figure
    apply_figure_style(fig, new_style)
    size_changed = (
        round(float(new_style.width_cm), 2) != round(float(old_style.width_cm), 2)
        or round(float(new_style.height_cm), 2) != round(float(old_style.height_cm), 2)
    )
    if size_changed and aspect_preview is not None:
        aspect_preview.set_plot_size(new_style.width_cm, new_style.height_cm)
    canvas.draw_idle()
    return new_style


class BasinPlotStyleDialog(QDialog):
    """Crash-safe plot typography & export-size dialog (avoids Windows QFontComboBox async crash)."""

    def __init__(
        self,
        style: FigureStyle,
        *,
        on_apply: Callable[[FigureStyle], None] | None = None,
        default_style: FigureStyle | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("绘图字体与样式设置")
        self.resize(470, 560)
        self._initial_style = replace(style)
        self._base_style = replace(style)
        self._default_style = replace(
            default_style or default_basin_figure_style(style.width_cm, style.height_cm, style.dpi)
        )
        self._on_apply = on_apply
        self._applied_preview = False
        self.result_style: FigureStyle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        body = QWidget()
        form = QFormLayout(body)
        form.setSpacing(8)

        # Standard editable QComboBox populated synchronously from QFontDatabase (no QFontComboBox)
        self.font_combo = QComboBox()
        self.font_combo.setEditable(True)
        seen: set[str] = set()
        try:
            sys_families = set(QFontDatabase.families())
        except Exception:
            sys_families = set()
        for fam in PREFERRED_PLOT_FONTS:
            if not sys_families or fam in sys_families:
                self.font_combo.addItem(fam)
                seen.add(fam)
        for fam in sorted(sys_families):
            if fam not in seen:
                self.font_combo.addItem(fam)
                seen.add(fam)
        form.addRow("字体（中文建议 Microsoft YaHei）", self.font_combo)

        self.sizes: dict[str, QDoubleSpinBox] = {}
        for key, label, maximum in (
            ("axis_label_size", "坐标轴标题字号 (pt)", 36.0),
            ("tick_size", "坐标轴刻度字号 (pt)", 36.0),
            ("annotation_size", "地层/图内标注字号 (pt)", 36.0),
            ("colorbar_label_size", "色标条标题字号 (pt)", 36.0),
            ("colorbar_tick_size", "色标条刻度字号 (pt)", 36.0),
            ("legend_size", "图例字号 (pt)", 36.0),
            ("title_size", "图件总标题字号 (pt)", 48.0),
        ):
            spin = QDoubleSpinBox()
            spin.setRange(6.0, maximum)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setSuffix(" pt")
            spin.setObjectName(f"basin_plot_{key}")
            self.sizes[key] = spin
            form.addRow(label, spin)

        self.show_title_cb = QCheckBox("显示图件标题")
        self.show_title_cb.setObjectName("basin_plot_show_title")
        form.addRow(self.show_title_cb)

        self.title_edit = QLineEdit()
        self.title_edit.setObjectName("basin_plot_title")
        self.title_edit.setPlaceholderText("留空使用当前图件默认标题")
        form.addRow("自定义标题", self.title_edit)

        self.grid_cb = QCheckBox("显示浅色网格")
        self.grid_cb.setObjectName("basin_plot_grid")
        form.addRow(self.grid_cb)

        self.width_spin = QDoubleSpinBox()
        self.height_spin = QDoubleSpinBox()
        for w_spin, val in ((self.width_spin, style.width_cm), (self.height_spin, style.height_cm)):
            w_spin.setRange(5.0, 50.0)
            w_spin.setDecimals(1)
            w_spin.setValue(float(val))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 600)
        self.dpi_spin.setValue(int(style.dpi))
        form.addRow("导出宽 (cm)", self.width_spin)
        form.addRow("导出高 (cm)", self.height_spin)
        form.addRow("导出 DPI", self.dpi_spin)
        link_dimensions(form, self.width_spin, self.height_spin, self.dpi_spin, prefix="basin_plot")

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        hint = QLabel("提示：修改字体字号与标题将直接在当前图上实时生效，保留当前缩放、平移与纵横比。")
        hint.setObjectName("statusMessage")
        hint.setStyleSheet("color: #475569; font-size: 11px;")
        root.addWidget(hint)

        footer = QHBoxLayout()
        self.reset_btn = QPushButton("恢复默认")
        self.apply_btn = QPushButton("应用")
        self.ok_btn = QPushButton("确定")
        self.ok_btn.setProperty("role", "primary")
        self.cancel_btn = QPushButton("取消")
        footer.addWidget(self.reset_btn)
        footer.addStretch()
        if on_apply is not None:
            footer.addWidget(self.apply_btn)
        else:
            self.apply_btn.hide()
        footer.addWidget(self.ok_btn)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

        self.reset_btn.clicked.connect(self._on_reset)
        self.apply_btn.clicked.connect(self._on_apply_clicked)
        self.ok_btn.clicked.connect(self._on_accept)
        self.cancel_btn.clicked.connect(self._on_cancel)

        self.fill(style)
        self.screen_guard = WindowBoundsGuard(self)

    def fill(self, style: FigureStyle) -> None:
        fam = str(style.font_family or "Microsoft YaHei")
        idx = self.font_combo.findText(fam)
        if idx >= 0:
            self.font_combo.setCurrentIndex(idx)
        else:
            self.font_combo.setCurrentText(fam)
        for key, spin in self.sizes.items():
            val = getattr(style, key, None)
            if val is None:
                val = {
                    "annotation_size": 11.5,
                    "colorbar_label_size": 12.5,
                    "colorbar_tick_size": 11.5,
                }.get(key, style.font_size)
            spin.setValue(float(val))
        self.show_title_cb.setChecked(bool(style.show_title))
        self.title_edit.setText(str(style.title or ""))
        self.grid_cb.setChecked(bool(style.grid))
        self.width_spin.setValue(float(style.width_cm))
        self.height_spin.setValue(float(style.height_cm))
        self.dpi_spin.setValue(int(style.dpi))

    def collect_style(self) -> FigureStyle:
        fam = self.font_combo.currentText().strip() or "Microsoft YaHei"
        return replace(
            self._base_style,
            font_family=fam,
            font_size=self.sizes["axis_label_size"].value(),
            axis_label_size=self.sizes["axis_label_size"].value(),
            tick_size=self.sizes["tick_size"].value(),
            annotation_size=self.sizes["annotation_size"].value(),
            colorbar_label_size=self.sizes["colorbar_label_size"].value(),
            colorbar_tick_size=self.sizes["colorbar_tick_size"].value(),
            legend_size=self.sizes["legend_size"].value(),
            title_size=self.sizes["title_size"].value(),
            show_title=self.show_title_cb.isChecked(),
            title=self.title_edit.text(),
            grid=self.grid_cb.isChecked(),
            width_cm=self.width_spin.value(),
            height_cm=self.height_spin.value(),
            dpi=self.dpi_spin.value(),
        ).validate()

    def _on_reset(self) -> None:
        self.fill(self._default_style)

    def _on_apply_clicked(self) -> None:
        try:
            updated = self.collect_style()
        except ValueError as exc:
            QMessageBox.warning(self, "绘图设置需要修改", str(exc))
            return
        self._applied_preview = True
        self._base_style = replace(updated)
        if self._on_apply is not None:
            self._on_apply(updated)

    def _on_accept(self) -> None:
        try:
            self.result_style = self.collect_style()
        except ValueError as exc:
            QMessageBox.warning(self, "绘图设置需要修改", str(exc))
            return
        self.accept()

    def _on_cancel(self) -> None:
        if self._applied_preview and self._on_apply is not None:
            self._on_apply(replace(self._initial_style))
        self.reject()


def open_basin_style_dialog(
    parent: QWidget,
    style: FigureStyle,
    *,
    on_apply: Callable[[FigureStyle], None] | None = None,
    default_style: FigureStyle | None = None,
) -> FigureStyle | None:
    """Open BasinPlotStyleDialog with guaranteed guard detach and Qt cleanup."""
    dlg = BasinPlotStyleDialog(
        style,
        on_apply=on_apply,
        default_style=default_style,
        parent=parent,
    )
    try:
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.result_style is not None:
            return dlg.result_style
        return None
    finally:
        dlg.screen_guard.detach()
        dlg.deleteLater()
