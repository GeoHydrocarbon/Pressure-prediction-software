"""Industrial UI primitives for 1D Basin Modeling: lithology bars, event badges, KPI cards, and flat plot toolbar."""
from __future__ import annotations

import json
from typing import Callable

from PySide6.QtCore import QRect, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT

from ..charts import FigureStyle
from ..plot_settings import (
    PREFERRED_PLOT_FONTS,
    UnifiedPlotStyleDialog,
    apply_style_to_canvas,
    edit_figure_style,
    reset_toolbar_dialogs,
)
from .lithology import LITHOLOGY_COLORS, LITHOLOGY_ORDER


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
# Basin Modeling Default Style & Unified Global Plot Style Wrappers
# ---------------------------------------------------------------------------


def default_basin_figure_style(
    width_cm: float = 24.0,
    height_cm: float = 15.0,
    dpi: int = 300,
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


def apply_basin_style_inplace(
    canvas,
    aspect_preview,
    old_style: FigureStyle,
    new_style: FigureStyle,
) -> FigureStyle:
    """Delegate to the global unified in-place canvas style applier (preserving colors & zoom)."""
    return apply_style_to_canvas(
        canvas,
        old_style,
        new_style,
        aspect_preview=aspect_preview,
        preserve_colors=True,
    )


class BasinPlotStyleDialog(UnifiedPlotStyleDialog):
    """Basin modeling wrapper over the global crash-safe UnifiedPlotStyleDialog (extended sizes)."""

    def __init__(
        self,
        style: FigureStyle,
        *,
        on_apply: Callable[[FigureStyle], None] | None = None,
        default_style: FigureStyle | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(
            style,
            on_apply=on_apply,
            default_style=default_style or default_basin_figure_style(style.width_cm, style.height_cm, style.dpi),
            show_extended=True,
            title="绘图字体与样式设置",
            parent=parent,
        )


def open_basin_style_dialog(
    parent: QWidget,
    style: FigureStyle,
    *,
    on_apply: Callable[[FigureStyle], None] | None = None,
    default_style: FigureStyle | None = None,
) -> FigureStyle | None:
    """Open the global unified plot style dialog with extended formation/colorbar size controls."""
    return edit_figure_style(
        parent,
        style,
        on_apply=on_apply,
        default_style=default_style or default_basin_figure_style(style.width_cm, style.height_cm, style.dpi),
        show_extended=True,
        title="绘图字体与样式设置",
    )


def format_basin_burial_hover(result, age_ma: float, depth_m: float) -> str | None:
    """Interpolate T (°C) and Easy%Ro (%) at (age_ma, depth_m) on a burial-history axis."""
    if result is None:
        return None
    ages = getattr(result, "ages_ma", None)
    snaps_z = getattr(result, "snapshot_depths_m", None)
    if ages is None or snaps_z is None or len(ages) == 0:
        return None
    import numpy as np

    idx = int(np.argmin(np.abs(np.asarray(ages, dtype=float) - float(age_ma))))
    z_arr = np.asarray(snaps_z[idx], dtype=float)
    parts = [f"年龄: {age_ma:.2f} Ma", f"埋深: {depth_m:.1f} m"]
    if z_arr.size >= 2 and float(np.nanmin(z_arr)) <= depth_m <= float(np.nanmax(z_arr)):
        snaps_t = getattr(result, "snapshot_temps_c", None)
        snaps_ro = getattr(result, "snapshot_ro", None)
        order = np.argsort(z_arr)
        zs = z_arr[order]
        if snaps_t is not None and idx < len(snaps_t):
            ts = np.asarray(snaps_t[idx], dtype=float)[order]
            valid = np.isfinite(zs) & np.isfinite(ts)
            if np.count_nonzero(valid) >= 2:
                t_val = float(np.interp(depth_m, zs[valid], ts[valid]))
                parts.append(f"地温: {t_val:.1f} °C")
        if snaps_ro is not None and idx < len(snaps_ro):
            rs = np.asarray(snaps_ro[idx], dtype=float)[order]
            valid = np.isfinite(zs) & np.isfinite(rs)
            if np.count_nonzero(valid) >= 2:
                r_val = float(np.interp(depth_m, zs[valid], rs[valid]))
                parts.append(f"Easy%Ro: {r_val:.2f}%")
    return "  |  ".join(parts)


def install_table_copy_shortcut(table) -> None:
    """Install Ctrl+C rectangular TSV copy onto a read-only QTableWidget for pasting into Excel."""
    from PySide6.QtCore import QEvent, QObject
    from PySide6.QtGui import QKeySequence
    from PySide6.QtWidgets import QApplication

    class _TableCopyFilter(QObject):
        def eventFilter(self, watched, event):
            if event.type() == QEvent.Type.KeyPress and event.matches(QKeySequence.StandardKey.Copy):
                ranges = table.selectedRanges()
                if not ranges:
                    r, c = table.currentRow(), table.currentColumn()
                    if r < 0 or c < 0:
                        return False
                    top, bot, left, right = r, r, c, c
                else:
                    top = min(rg.topRow() for rg in ranges)
                    bot = max(rg.bottomRow() for rg in ranges)
                    left = min(rg.leftColumn() for rg in ranges)
                    right = max(rg.rightColumn() for rg in ranges)
                lines = []
                for r in range(top, bot + 1):
                    vals = []
                    for c in range(left, right + 1):
                        it = table.item(r, c)
                        vals.append(it.text() if it is not None else "")
                    lines.append("\t".join(vals))
                cb = QApplication.clipboard()
                if cb is not None:
                    cb.setText("\n".join(lines))
                return True
            return False

    filt = _TableCopyFilter(table)
    table.installEventFilter(filt)
    table._excel_copy_filter = filt
