"""Global crash-safe plot typography controls, unified style dialog, and in-place canvas helpers.

Used across all plotting windows (Charts, Slices, Map Sections, Traditional, Rock Physics,
Well Curve Viewer, and 1D Basin Modeling). Replaces QFontComboBox with a synchronous
QFontDatabase-backed editable QComboBox to eliminate Windows PySide6 modal reopen/GC crashes.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from io import BytesIO
from typing import Callable
import weakref

import numpy as np
from PySide6.QtCore import QByteArray, QMimeData, QSize, Qt
from PySide6.QtGui import QFontDatabase, QImage
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .charts import FigureStyle, apply_typography
from .preferences import load_preferences, save_preferences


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


def build_safe_font_combo(parent: QWidget | None = None) -> QComboBox:
    """Create a crash-safe editable QComboBox synchronously populated from QFontDatabase."""
    combo = QComboBox(parent)
    combo.setEditable(True)
    seen: set[str] = set()
    try:
        sys_families = set(QFontDatabase.families())
    except Exception:
        sys_families = set()
    for fam in PREFERRED_PLOT_FONTS:
        if not sys_families or fam in sys_families:
            combo.addItem(fam)
            seen.add(fam)
    for fam in sorted(sys_families):
        if fam not in seen:
            combo.addItem(fam)
            seen.add(fam)
    return combo


def reset_toolbar_dialogs(toolbar) -> None:
    """Close and clear cached Matplotlib toolbar child dialogs before replacing/clearing a Figure."""
    if toolbar is None:
        return
    for attr in ("_subplot_dialog", "_feditor"):
        sub_dlg = getattr(toolbar, attr, None)
        if sub_dlg is not None:
            try:
                sub_dlg.close()
                sub_dlg.deleteLater()
            except Exception:
                pass
            try:
                setattr(toolbar, attr, None)
            except Exception:
                pass


def replace_canvas_figure(canvas, toolbar, new_figure, *, redraw: bool = True):
    """Safely swap canvas.figure while detaching toolbar child dialogs first."""
    reset_toolbar_dialogs(toolbar)
    old = canvas.figure
    if old is not None and old is not new_figure:
        old.clear()
    canvas.figure = new_figure
    new_figure.set_canvas(canvas)
    if toolbar is not None:
        toolbar.update()
    if redraw:
        canvas.draw_idle()
    return new_figure


def apply_style_to_canvas(
    canvas,
    old_style: FigureStyle,
    new_style: FigureStyle,
    *,
    aspect_preview=None,
    title_axes=None,
    preserve_colors: bool = False,
) -> FigureStyle:
    """Apply FigureStyle directly to existing canvas.figure (preserving zoom/pan/limits/aspect)."""
    fig = canvas.figure
    if fig is not None and fig.axes:
        apply_typography(
            fig,
            new_style,
            title_axes=title_axes,
            update_grid=True,
            preserve_colors=preserve_colors,
        )
    size_changed = (
        old_style is None
        or round(float(new_style.width_cm), 2) != round(float(old_style.width_cm), 2)
        or round(float(new_style.height_cm), 2) != round(float(old_style.height_cm), 2)
    )
    if size_changed and aspect_preview is not None:
        aspect_preview.set_plot_size(new_style.width_cm, new_style.height_cm)
    canvas.draw_idle()
    return new_style


class TypographyControls(QWidget):
    """Shared crash-safe font, size, title, and grid controls for all plot dialogs."""

    def __init__(
        self,
        style: FigureStyle,
        parent: QWidget | None = None,
        default_style: FigureStyle | None = None,
        *,
        show_extended: bool = False,
    ):
        super().__init__(parent)
        self._show_extended = bool(show_extended)
        self._default_style = default_style or FigureStyle()
        form = QFormLayout(self)
        self.font = build_safe_font_combo(self)
        form.addRow("字体（中文建议 Microsoft YaHei）", self.font)

        size_specs = [
            ("axis_label_size", "坐标轴标题字号 (pt)", 36.0),
            ("tick_size", "坐标轴刻度字号 (pt)", 36.0),
        ]
        if self._show_extended:
            size_specs.extend([
                ("annotation_size", "地层/图内标注字号 (pt)", 36.0),
                ("colorbar_label_size", "色标条标题字号 (pt)", 36.0),
                ("colorbar_tick_size", "色标条刻度字号 (pt)", 36.0),
            ])
        size_specs.extend([
            ("legend_size", "图例字号 (pt)", 36.0),
            ("title_size", "标题字号 (pt)", 48.0),
        ])

        self.sizes: dict[str, QDoubleSpinBox] = {}
        for key, label, maximum in size_specs:
            spin = QDoubleSpinBox()
            spin.setRange(5.0, maximum)
            spin.setDecimals(1)
            spin.setSingleStep(0.5)
            spin.setObjectName("plot_" + key)
            self.sizes[key] = spin
            form.addRow(label, spin)

        self.show_title = QCheckBox("显示标题")
        self.show_title.setObjectName("plot_show_title")
        form.addRow(self.show_title)

        self.title = QLineEdit()
        self.title.setObjectName("plot_title")
        self.title.setPlaceholderText("留空使用当前图件默认标题")
        form.addRow("自定义标题", self.title)

        self.grid = QCheckBox("显示浅色网格")
        self.grid.setObjectName("plot_grid")
        form.addRow(self.grid)

        reset = QPushButton("恢复字体与标题默认值")
        reset.clicked.connect(lambda: self.fill(self._default_style))
        form.addRow(reset)
        self.fill(style)

    def fill(self, style: FigureStyle) -> None:
        fam = str(style.font_family or "Microsoft YaHei")
        idx = self.font.findText(fam)
        if idx >= 0:
            self.font.setCurrentIndex(idx)
        else:
            self.font.setCurrentText(fam)
        for key, spin in self.sizes.items():
            val = getattr(style, key, None)
            if val is None:
                val = {
                    "annotation_size": getattr(self._default_style, "annotation_size", None) or style.font_size,
                    "colorbar_label_size": getattr(self._default_style, "colorbar_label_size", None) or (style.axis_label_size or style.font_size),
                    "colorbar_tick_size": getattr(self._default_style, "colorbar_tick_size", None) or (style.tick_size or style.font_size),
                }.get(key, style.font_size)
            spin.setValue(float(val))
        self.show_title.setChecked(bool(style.show_title))
        self.title.setText(str(style.title or ""))
        self.grid.setChecked(bool(style.grid))

    def collect(self) -> dict:
        out = dict(
            font_family=self.font.currentText().strip() or "Microsoft YaHei",
            font_size=self.sizes["axis_label_size"].value(),
            show_title=self.show_title.isChecked(),
            title=self.title.text(),
            grid=self.grid.isChecked(),
            **{key: spin.value() for key, spin in self.sizes.items()},
        )
        return out


def link_dimensions(form, width, height, dpi, *, prefix="plot", locked=False):
    ratio = QDoubleSpinBox()
    ratio.setObjectName(prefix + "_ratio")
    ratio.setRange(0.05, 20.0)
    ratio.setDecimals(4)
    ratio.setValue(width.value() / height.value())
    form.addRow("纵横比例（宽 ÷ 高）", ratio)

    lock = QCheckBox("锁定纵横比例（修改宽或高时联动）")
    lock.setObjectName(prefix + "_ratio_lock")
    lock.setChecked(locked)
    form.addRow(lock)

    pixels = QLabel()
    form.addRow("导出像素", pixels)

    changing = {"active": False}

    def update(source):
        if changing["active"]:
            return
        changing["active"] = True
        try:
            if source == "ratio":
                height.setValue(width.value() / ratio.value())
            elif lock.isChecked():
                if source == "width":
                    height.setValue(width.value() / ratio.value())
                elif source == "height":
                    width.setValue(height.value() * ratio.value())
            ratio.setValue(width.value() / height.value())
            pixels.setText(f"约 {round(width.value() / 2.54 * dpi.value())} × {round(height.value() / 2.54 * dpi.value())} px")
        finally:
            changing["active"] = False

    width.valueChanged.connect(lambda: update("width"))
    height.valueChanged.connect(lambda: update("height"))
    ratio.valueChanged.connect(lambda: update("ratio"))
    dpi.valueChanged.connect(lambda: update("dpi"))
    update("initial")
    return ratio, lock


class UnifiedPlotStyleDialog(QDialog):
    """Unified crash-safe plot style & export-size dialog with live Apply & Cancel rollback."""

    def __init__(
        self,
        style: FigureStyle,
        *,
        on_apply: Callable[[FigureStyle], None] | None = None,
        default_style: FigureStyle | None = None,
        show_extended: bool = False,
        title: str = "绘图字体与样式设置",
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        from .ui_style import WindowBoundsGuard

        self.setWindowTitle(title)
        self.resize(480, 620 if show_extended else 580)
        self._initial_style = replace(style)
        self._base_style = replace(style)
        self._default_style = replace(default_style or FigureStyle(width_cm=style.width_cm, height_cm=style.height_cm, dpi=style.dpi))
        self._on_apply = on_apply
        self._applied_preview = False
        self.result_style: FigureStyle | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        body = QWidget()
        form = QFormLayout(body)

        # Global style preset bar
        preset_row = QHBoxLayout()
        preset_row.setContentsMargins(0, 0, 0, 0)
        preset_row.setSpacing(4)
        self.preset_combo = QComboBox(body)
        self.preset_combo.setObjectName("plot_style_preset")
        preset_row.addWidget(self.preset_combo, 1)
        self.apply_preset_btn = QPushButton("加载预设", body)
        self.save_preset_btn = QPushButton("存为预设…", body)
        self.delete_preset_btn = QPushButton("删除", body)
        for btn in (self.apply_preset_btn, self.save_preset_btn, self.delete_preset_btn):
            btn.setMinimumHeight(24)
            preset_row.addWidget(btn)
        form.addRow("样式预设", preset_row)
        self._refresh_presets()
        self.preset_combo.currentIndexChanged.connect(self._update_preset_buttons)
        self.apply_preset_btn.clicked.connect(self._load_selected_preset)
        self.save_preset_btn.clicked.connect(self._save_current_as_preset)
        self.delete_preset_btn.clicked.connect(self._delete_selected_preset)

        self.typography = TypographyControls(
            style,
            parent=body,
            default_style=self._default_style,
            show_extended=show_extended,
        )
        # Expose convenient aliases matching BasinPlotStyleDialog for seamless compatibility
        self.font_combo = self.typography.font
        self.sizes = self.typography.sizes
        self.show_title_cb = self.typography.show_title
        self.title_edit = self.typography.title
        self.grid_cb = self.typography.grid
        form.addRow(self.typography)

        self.width_spin = QDoubleSpinBox()
        self.height_spin = QDoubleSpinBox()
        for widget, value in ((self.width_spin, style.width_cm), (self.height_spin, style.height_cm)):
            widget.setRange(5.0, 50.0)
            widget.setDecimals(1)
            widget.setValue(float(value))
        self.dpi_spin = QSpinBox()
        self.dpi_spin.setRange(72, 600)
        self.dpi_spin.setValue(int(style.dpi))
        form.addRow("导出宽 (cm)", self.width_spin)
        form.addRow("导出高 (cm)", self.height_spin)
        form.addRow("导出 DPI", self.dpi_spin)
        link_dimensions(form, self.width_spin, self.height_spin, self.dpi_spin)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        hint = QLabel("提示：调整字体、字号、标题与网格将直接在当前图上实时生效，保留当前缩放、平移与纵横比。")
        hint.setObjectName("statusMessage")
        hint.setStyleSheet("color: #475569; font-size: 11px;")
        root.addWidget(hint)

        footer = QHBoxLayout()
        self.reset_btn = QPushButton("恢复默认")
        self.apply_all_btn = QPushButton("套用到全部图件")
        self.apply_all_btn.setToolTip("将当前字体、字号、网格与导出 DPI 立即应用到所有已打开的绘图窗口（保留各自标题与缩放）。")
        self.apply_btn = QPushButton("应用")
        self.ok_btn = QPushButton("确定")
        self.ok_btn.setProperty("role", "primary")
        self.cancel_btn = QPushButton("取消")
        footer.addWidget(self.reset_btn)
        footer.addWidget(self.apply_all_btn)
        footer.addStretch()
        if on_apply is not None:
            footer.addWidget(self.apply_btn)
        else:
            self.apply_btn.hide()
        footer.addWidget(self.ok_btn)
        footer.addWidget(self.cancel_btn)
        root.addLayout(footer)

        self.reset_btn.clicked.connect(self._on_reset)
        self.apply_all_btn.clicked.connect(self._on_apply_all)
        self.apply_btn.clicked.connect(self._on_apply_clicked)
        self.ok_btn.clicked.connect(self._on_accept)
        self.cancel_btn.clicked.connect(self._on_cancel)

        self.screen_guard = WindowBoundsGuard(self)

    def _refresh_presets(self) -> None:
        presets = all_style_presets()
        current = self.preset_combo.currentText()
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        for name in presets:
            self.preset_combo.addItem(name)
        idx = self.preset_combo.findText(current)
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self.preset_combo.blockSignals(False)
        self._update_preset_buttons()

    def _update_preset_buttons(self) -> None:
        name = self.preset_combo.currentText()
        self.delete_preset_btn.setEnabled(bool(name) and name not in BUILTIN_STYLE_PRESETS)

    def _load_selected_preset(self) -> None:
        name = self.preset_combo.currentText()
        preset = all_style_presets().get(name)
        if preset is None:
            return
        # Preserve current custom title text if user typed one
        merged = replace(preset, title=self.typography.title.text().strip())
        self.fill(merged)
        self._update_preset_buttons()

    def _save_current_as_preset(self) -> None:
        try:
            current = self.collect_style()
        except ValueError as exc:
            QMessageBox.warning(self, "无法保存预设", str(exc))
            return
        name, ok = QInputDialog.getText(self, "保存全局样式预设", "请输入预设名称（例如：我的论文双栏）：")
        name = name.strip()
        if not ok or not name:
            return
        if name in BUILTIN_STYLE_PRESETS:
            QMessageBox.information(self, "名称冲突", "不能覆盖内置预设名称，请使用其他名称。")
            return
        save_custom_style_preset(name, replace(current, title=""))
        self._refresh_presets()
        idx = self.preset_combo.findText(name)
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        self._update_preset_buttons()

    def _delete_selected_preset(self) -> None:
        name = self.preset_combo.currentText()
        if not name or name in BUILTIN_STYLE_PRESETS:
            return
        delete_custom_style_preset(name)
        self._refresh_presets()

    def _on_apply_all(self) -> None:
        try:
            updated = self.collect_style()
        except ValueError as exc:
            QMessageBox.warning(self, "绘图设置需要修改", str(exc))
            return
        self._applied_preview = True
        self._base_style = replace(updated)
        if self._on_apply is not None:
            self._on_apply(updated)
        count = apply_style_to_all_open_plots(updated)
        if count > 0:
            QMessageBox.information(self, "已套用到全部图件", f"已将当前样式原地应用到 {count} 个已打开的绘图窗口。")

    def fill(self, style: FigureStyle) -> None:
        self.typography.fill(style)
        self.width_spin.setValue(float(style.width_cm))
        self.height_spin.setValue(float(style.height_cm))
        self.dpi_spin.setValue(int(style.dpi))

    def collect_style(self) -> FigureStyle:
        return replace(
            self._base_style,
            **self.typography.collect(),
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


def edit_figure_style(
    parent: QWidget,
    style: FigureStyle,
    *,
    on_apply: Callable[[FigureStyle], None] | None = None,
    default_style: FigureStyle | None = None,
    show_extended: bool = False,
    title: str = "绘图字体与样式设置",
) -> FigureStyle | None:
    """Shared crash-safe font/style editor with live Apply preview and guaranteed cleanup."""
    dialog = UnifiedPlotStyleDialog(
        style,
        on_apply=on_apply,
        default_style=default_style,
        show_extended=show_extended,
        title=title,
        parent=parent,
    )
    try:
        if dialog.exec() == QDialog.DialogCode.Accepted and dialog.result_style is not None:
            return dialog.result_style
        return None
    finally:
        dialog.screen_guard.detach()
        dialog.deleteLater()


# ---------------------------------------------------------------------------
# Global Style Presets, Open-Plot Broadcast, Clipboard Copy & Hover Data Cursor
# ---------------------------------------------------------------------------

BUILTIN_STYLE_PRESETS: dict[str, FigureStyle] = {
    "默认标准 (300 DPI)": FigureStyle(
        font_family="Microsoft YaHei",
        font_size=11.5,
        axis_label_size=12.0,
        tick_size=10.5,
        legend_size=10.0,
        title_size=14.0,
        annotation_size=10.5,
        colorbar_label_size=11.5,
        colorbar_tick_size=10.5,
        width_cm=18.0,
        height_cm=13.0,
        dpi=300,
        grid=True,
    ),
    "中文汇报 / PPT (大字号 300 DPI)": FigureStyle(
        font_family="Microsoft YaHei",
        font_size=14.0,
        axis_label_size=14.0,
        tick_size=12.0,
        legend_size=11.5,
        title_size=16.5,
        annotation_size=12.0,
        colorbar_label_size=13.5,
        colorbar_tick_size=12.0,
        width_cm=24.0,
        height_cm=15.0,
        dpi=300,
        grid=True,
    ),
    "英文期刊单栏 (Arial 8.5cm 300 DPI)": FigureStyle(
        font_family="Arial",
        font_size=9.0,
        axis_label_size=9.5,
        tick_size=8.5,
        legend_size=8.0,
        title_size=10.5,
        annotation_size=8.5,
        colorbar_label_size=9.0,
        colorbar_tick_size=8.5,
        width_cm=8.5,
        height_cm=7.0,
        dpi=300,
        grid=True,
    ),
    "英文期刊双栏 (Times New Roman 17.5cm 300 DPI)": FigureStyle(
        font_family="Times New Roman",
        font_size=10.5,
        axis_label_size=11.0,
        tick_size=9.5,
        legend_size=9.0,
        title_size=12.5,
        annotation_size=9.5,
        colorbar_label_size=10.5,
        colorbar_tick_size=9.5,
        width_cm=17.5,
        height_cm=11.5,
        dpi=300,
        grid=True,
    ),
    "高清展板 / 封面 (600 DPI)": FigureStyle(
        font_family="Microsoft YaHei",
        font_size=15.0,
        axis_label_size=15.0,
        tick_size=13.0,
        legend_size=12.5,
        title_size=18.0,
        annotation_size=13.0,
        colorbar_label_size=14.5,
        colorbar_tick_size=13.0,
        width_cm=28.0,
        height_cm=18.0,
        dpi=600,
        grid=True,
    ),
}


def all_style_presets(prefs_path=None) -> dict[str, FigureStyle]:
    """Return built-in presets merged with user-saved custom presets."""
    presets = {k: replace(v) for k, v in BUILTIN_STYLE_PRESETS.items()}
    raw_custom = load_preferences(prefs_path).get("custom_plot_presets", {})
    if isinstance(raw_custom, dict):
        for name, cfg in raw_custom.items():
            if not name or not isinstance(cfg, dict):
                continue
            try:
                presets[str(name)] = FigureStyle(**cfg).validate()
            except (TypeError, ValueError):
                continue
    return presets


def save_custom_style_preset(name: str, style: FigureStyle, prefs_path=None) -> None:
    style.validate()
    prefs = load_preferences(prefs_path)
    custom = dict(prefs.get("custom_plot_presets") or {})
    custom[str(name).strip()] = asdict(style)
    prefs["custom_plot_presets"] = custom
    save_preferences(prefs, prefs_path)


def delete_custom_style_preset(name: str, prefs_path=None) -> None:
    prefs = load_preferences(prefs_path)
    custom = dict(prefs.get("custom_plot_presets") or {})
    if name in custom:
        del custom[name]
        prefs["custom_plot_presets"] = custom
        save_preferences(prefs, prefs_path)


_OPEN_PLOT_TARGETS: list[tuple[weakref.ReferenceType, str]] = []


def register_plot_style_target(owner: object, method_name: str) -> None:
    """Register an open plotting widget so global 'Apply to All Plots' updates it in-place."""
    # Prune dead references and avoid duplicates
    alive: list[tuple[weakref.ReferenceType, str]] = []
    for ref, mname in _OPEN_PLOT_TARGETS:
        obj = ref()
        if obj is None:
            continue
        if obj is owner:
            continue
        alive.append((ref, mname))
    alive.append((weakref.ref(owner), method_name))
    _OPEN_PLOT_TARGETS[:] = alive


def apply_style_to_all_open_plots(style: FigureStyle) -> int:
    """Broadcast font/sizes/grid/DPI to every registered open plotting widget (preserving each plot's own title)."""
    from shiboken6 import isValid

    broadcast = replace(style, title="")
    alive: list[tuple[weakref.ReferenceType, str]] = []
    updated_count = 0
    for ref, mname in list(_OPEN_PLOT_TARGETS):
        obj = ref()
        if obj is None:
            continue
        if isinstance(obj, QWidget) and not isValid(obj):
            continue
        alive.append((ref, mname))
        applier = getattr(obj, mname, None)
        if not callable(applier):
            continue
        try:
            applier(replace(broadcast))
            updated_count += 1
        except RuntimeError:
            # Underlying Qt C++ widget already deleted
            alive.pop()
        except Exception:
            continue
    _OPEN_PLOT_TARGETS[:] = alive
    return updated_count


def copy_figure_to_clipboard(
    canvas,
    style: FigureStyle | None = None,
    *,
    min_dpi: int = 300,
) -> tuple[int, int, int]:
    """Render the current canvas figure at >=300 DPI PNG and copy it to the system clipboard.

    Returns ``(width_px, height_px, dpi)``. Never leaves the on-screen preview DPI altered.
    """
    fig = getattr(canvas, "figure", None)
    if fig is None or not fig.axes:
        raise ValueError("当前画布没有可复制的图形内容。")
    out_dpi = max(int(min_dpi), int(getattr(style, "dpi", min_dpi) or min_dpi))
    old_dpi = fig.dpi
    old_size = tuple(fig.get_size_inches())
    buf = BytesIO()
    try:
        if style is not None and getattr(style, "width_cm", 0) and getattr(style, "height_cm", 0):
            fig.set_size_inches(style.width_cm / 2.54, style.height_cm / 2.54, forward=False)
        fig.savefig(buf, format="png", dpi=out_dpi, facecolor="white")
    finally:
        fig.set_size_inches(old_size[0], old_size[1], forward=False)
        fig.set_dpi(old_dpi)
        if hasattr(canvas, "draw_idle"):
            canvas.draw_idle()

    png_bytes = buf.getvalue()
    image = QImage.fromData(png_bytes, "PNG")
    if image.isNull():
        raise RuntimeError("生成剪贴板图像失败。")
    clipboard = QApplication.clipboard()
    if clipboard is not None:
        mime = QMimeData()
        mime.setImageData(image)
        mime.setData("image/png", QByteArray(png_bytes))
        clipboard.setMimeData(mime)
    return image.width(), image.height(), out_dpi


def _short_axis_name(label: str, fallback: str) -> str:
    text = (label or "").strip().splitlines()[0].strip() if label else ""
    if not text:
        return fallback
    return text if len(text) <= 18 else text[:16] + "…"


def _sample_image_value(ax, xdata: float, ydata: float) -> float | None:
    """Sample underlying AxesImage pixel value at (xdata, ydata) if present."""
    for img in reversed(ax.images):
        arr = img.get_array()
        if arr is None:
            continue
        data = np.asarray(arr)
        if data.ndim < 2 or data.shape[0] == 0 or data.shape[1] == 0:
            continue
        extent = img.get_extent()
        if not extent or len(extent) != 4:
            continue
        x0, x1, y0, y1 = map(float, extent)
        if x1 == x0 or y1 == y0:
            continue
        col_f = (xdata - x0) / (x1 - x0) * data.shape[1]
        origin = getattr(img, "origin", "upper")
        if origin == "upper":
            row_f = (y1 - ydata) / (y1 - y0) * data.shape[0]
        else:
            row_f = (ydata - y0) / (y1 - y0) * data.shape[0]
        r, c = int(np.floor(row_f)), int(np.floor(col_f))
        if 0 <= r < data.shape[0] and 0 <= c < data.shape[1]:
            val = data[r, c]
            if np.ndim(val) == 0 and np.isfinite(val):
                return float(val)
    return None


class HoverDataCursor:
    """Zero-redraw overlay readout showing live mouse coordinates & image/grid values on a Matplotlib canvas."""

    def __init__(
        self,
        canvas,
        *,
        status_callback: Callable[[str], None] | None = None,
        value_provider: Callable[[object, float, float], str | None] | None = None,
    ):
        self._canvas_ref = weakref.ref(canvas)
        self.status_callback = status_callback
        self.value_provider = value_provider
        badge = QLabel(canvas)
        badge.setObjectName("plotHoverBadge")
        badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        badge.setStyleSheet(
            "QLabel#plotHoverBadge {"
            "  background-color: rgba(15, 23, 42, 212);"
            "  color: #F8FAFC;"
            "  border: 1px solid rgba(148, 163, 184, 140);"
            "  border-radius: 4px;"
            "  padding: 2px 7px;"
            "  font-size: 11px;"
            "}"
        )
        badge.hide()
        self._badge_ref = weakref.ref(badge)
        self._move_cid = canvas.mpl_connect("motion_notify_event", self._on_move)
        self._leave_cid = canvas.mpl_connect("axes_leave_event", self._on_leave)
        self._fig_leave_cid = canvas.mpl_connect("figure_leave_event", self._on_leave)

    @property
    def canvas(self):
        return self._canvas_ref()

    @property
    def badge(self):
        return self._badge_ref()

    def detach(self) -> None:
        canvas = self._canvas_ref()
        if canvas is not None:
            for attr in ("_move_cid", "_leave_cid", "_fig_leave_cid"):
                cid = getattr(self, attr, None)
                if cid is not None:
                    try:
                        canvas.mpl_disconnect(cid)
                    except Exception:
                        pass
                    setattr(self, attr, None)

    def _on_move(self, event) -> None:
        from shiboken6 import isValid

        canvas = self._canvas_ref()
        badge = self._badge_ref()
        if canvas is None or badge is None or not isValid(canvas) or not isValid(badge):
            return
        ax = getattr(event, "inaxes", None)
        if ax is None or event.xdata is None or event.ydata is None or ax.get_label() == "<colorbar>":
            badge.hide()
            return
        x, y = float(event.xdata), float(event.ydata)
        if not (np.isfinite(x) and np.isfinite(y)):
            badge.hide()
            return
        text = None
        if self.value_provider is not None:
            try:
                text = self.value_provider(ax, x, y)
            except Exception:
                text = None
        if not text:
            xl = _short_axis_name(ax.get_xlabel(), "X")
            yl = _short_axis_name(ax.get_ylabel(), "Y")
            parts = [f"{xl}: {x:.4g}", f"{yl}: {y:.4g}"]
            z_val = _sample_image_value(ax, x, y)
            if z_val is not None:
                parts.append(f"值: {z_val:.4g}")
            text = "  |  ".join(parts)
        badge.setText(text)
        badge.adjustSize()
        margin = 8
        bx = max(margin, canvas.width() - badge.width() - margin)
        by = margin
        badge.move(bx, by)
        badge.show()
        badge.raise_()
        if self.status_callback is not None:
            try:
                self.status_callback(text)
            except Exception:
                pass

    def _on_leave(self, _event=None) -> None:
        from shiboken6 import isValid

        badge = self._badge_ref()
        if badge is not None and isValid(badge):
            badge.hide()


def install_hover_cursor(
    canvas,
    *,
    status_callback: Callable[[str], None] | None = None,
    value_provider: Callable[[object, float, float], str | None] | None = None,
) -> HoverDataCursor:
    """Attach a reusable HoverDataCursor to ``canvas`` and store it on the canvas."""
    cursor = HoverDataCursor(canvas, status_callback=status_callback, value_provider=value_provider)
    canvas._hover_cursor = cursor
    return cursor


class UnifiedPlotToolbar(NavigationToolbar2QT):
    """Single compact plot toolbar combining Matplotlib pan/zoom with safe unified style/copy/export.

    Removes Matplotlib's redundant/crash-prone Subplots, Customize, and native Save buttons so
    every plotting view shares one clean row instead of stacked duplicate button bars.
    """

    toolitems = tuple(
        item
        for item in NavigationToolbar2QT.toolitems
        if item[0] in ("Home", "Back", "Forward", None, "Pan", "Zoom")
    )

    def __init__(
        self,
        canvas,
        parent=None,
        *,
        on_style: Callable[[], None] | None = None,
        on_copy: Callable[[], None] | None = None,
        on_export: Callable[[], None] | None = None,
        style_getter: Callable[[], FigureStyle] | None = None,
        style_applier: Callable[[FigureStyle], None] | None = None,
        extra_actions: list[tuple[str, Callable[[], None], str]] | None = None,
    ):
        super().__init__(canvas, parent, coordinates=False)
        self.setIconSize(QSize(18, 18))
        self.setMovable(False)
        self._style_getter = style_getter
        self._style_applier = style_applier
        self._on_style = on_style
        self._on_copy = on_copy
        self._on_export = on_export

        self.addSeparator()
        self.style_action = self.addAction("字体/样式…")
        self.style_action.setToolTip("原地调节字体、字号、线宽、图幅与导出 DPI（不丢失已有修改）")
        self.style_action.triggered.connect(self._handle_style)

        self.copy_action = self.addAction("复制图")
        self.copy_action.setToolTip("复制 ≥300 DPI 高清图件到剪贴板（可直接粘贴到 Word / PPT）")
        self.copy_action.triggered.connect(self._handle_copy)

        self.export_action = self.addAction("导出…")
        self.export_action.setToolTip("导出 ≥300 DPI 高清 PNG / PDF / SVG 图件")
        self.export_action.triggered.connect(self._handle_export)

        if extra_actions:
            self.addSeparator()
            for label, callback, tip in extra_actions:
                act = self.addAction(label)
                if tip:
                    act.setToolTip(tip)
                act.triggered.connect(callback)

    def _current_style(self) -> FigureStyle:
        if callable(self._style_getter):
            try:
                st = self._style_getter()
                if isinstance(st, FigureStyle):
                    return st
            except Exception:
                pass
        return FigureStyle()

    def _handle_style(self) -> None:
        if callable(self._on_style):
            self._on_style()
            return
        cur = self._current_style()

        def _apply(new_style: FigureStyle):
            if callable(self._style_applier):
                self._style_applier(new_style)
            else:
                apply_style_to_canvas(self.canvas, cur, new_style)

        updated = edit_figure_style(self.parentWidget(), cur, on_apply=_apply)
        if updated is not None:
            _apply(updated)

    def _handle_copy(self) -> None:
        if callable(self._on_copy):
            self._on_copy()
            return
        try:
            copy_figure_to_clipboard(self.canvas, self._current_style())
        except Exception as exc:
            QMessageBox.warning(self.parentWidget(), "复制图片失败", str(exc))

    def _handle_export(self) -> None:
        if callable(self._on_export):
            self._on_export()
            return
        from PySide6.QtWidgets import QFileDialog
        from .charts import export_figure

        path, _ = QFileDialog.getSaveFileName(
            self.parentWidget(),
            "导出高清图件",
            "figure.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)",
        )
        if not path:
            return
        try:
            export_figure(self.canvas.figure, path, self._current_style())
        except Exception as exc:
            QMessageBox.warning(self.parentWidget(), "导出失败", str(exc))
