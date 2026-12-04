"""Regression tests for the global unified plotting typography, style dialog,
and crash-safe canvas lifecycle layer across all visualization modules.
"""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
try:
    from PySide6.QtWidgets import QApplication, QFontComboBox
except ImportError as exc:
    raise unittest.SkipTest("Qt unavailable; use desktop interpreter") from exc

from overpressure.basin_modeling.plotting import build_burial_and_maturity_figure
from overpressure.basin_modeling.service import benchmark_test_well_payload, build_model_config
from overpressure.basin_modeling.solver import run_1d_basin_model
from overpressure.basin_modeling.widgets import (
    BasinPlotStyleDialog,
    apply_basin_style_inplace,
    default_basin_figure_style,
)
from overpressure.chart_panel import ChartPanel
from overpressure.charts import FigureStyle, apply_typography
from overpressure.plot_settings import (
    TypographyControls,
    UnifiedPlotStyleDialog,
    apply_style_to_canvas,
    replace_canvas_figure,
    reset_toolbar_dialogs,
)
from overpressure.rock_physics_view import RockPhysicsResultView
from overpressure.seismic_view import Slice
from overpressure.slice_panel import SlicePanel
from overpressure.well_curve_viewer import CurveViewer
from overpressure.workspace_views import SectionPlot


def _ensure_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


class UnifiedPlotSettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _ensure_app()

    def test_no_qfontcombobox_anywhere_in_style_dialogs(self):
        """All plot style dialogs must use synchronous QComboBox instead of QFontComboBox."""
        base_style = FigureStyle()
        controls = TypographyControls(base_style, show_extended=True)
        self.assertEqual(controls.findChildren(QFontComboBox), [])
        controls.deleteLater()

        unified_dlg = UnifiedPlotStyleDialog(base_style, show_extended=True)
        self.assertEqual(unified_dlg.findChildren(QFontComboBox), [])
        unified_dlg.deleteLater()

        basin_dlg = BasinPlotStyleDialog(default_basin_figure_style())
        self.assertEqual(basin_dlg.findChildren(QFontComboBox), [])
        basin_dlg.deleteLater()

        with tempfile.TemporaryDirectory() as tmp:
            panel = ChartPanel(settings_path=Path(tmp) / "chart_style.json")
            dlg = panel.create_style_dialog()
            self.assertEqual(dlg.findChildren(QFontComboBox), [])
            dlg.deleteLater()
            panel.deleteLater()

        slice_panel = SlicePanel(lambda *a, **k: None)
        slice_panel.view = MagicMock(vmin=10.0, vmax=50.0)
        slice_panel.last_section = Slice(
            title="Test Slice",
            xlabel="Crossline",
            ylabel="Time (ms)",
            x=np.array([1.0, 2.0]),
            y=np.array([100.0, 200.0]),
            values=np.array([[10.0, 20.0], [30.0, 40.0]]),
            invert_y=True,
        )
        slice_panel.last_limits = (10.0, 40.0)
        sdlg = slice_panel.create_display_dialog()
        self.assertEqual(sdlg.findChildren(QFontComboBox), [])
        sdlg.deleteLater()
        slice_panel.deleteLater()
        self.app.processEvents()

    def test_unified_dialog_live_apply_rollback_and_repeated_open_close(self):
        """Repeatedly opening, applying, cancelling, and GC-ing the unified style dialog must not crash."""
        applied: list[FigureStyle] = []
        current = FigureStyle(
            font_family="Microsoft YaHei",
            axis_label_size=11.0,
            tick_size=10.0,
            legend_size=9.5,
            title_size=12.0,
        )

        for cycle in range(5):
            dlg = UnifiedPlotStyleDialog(
                current,
                on_apply=lambda st: applied.append(st),
                show_extended=(cycle % 2 == 0),
            )
            dlg.show()
            self.app.processEvents()

            # Preview an edit via live Apply
            dlg.typography.sizes["axis_label_size"].setValue(13.0 + cycle)
            dlg.typography.sizes["title_size"].setValue(15.0 + cycle)
            dlg._on_apply_clicked()
            self.assertAlmostEqual(applied[-1].axis_label_size, 13.0 + cycle, places=3)

            if cycle % 2 == 1:
                # Cancel must roll back to the initial style for this dialog
                dlg._on_cancel()
                self.assertAlmostEqual(applied[-1].axis_label_size, current.axis_label_size, places=3)
            else:
                dlg._on_accept()
                current = dlg.result_style
                self.assertIsNotNone(current)
                self.assertAlmostEqual(current.axis_label_size, 13.0 + cycle, places=3)

            dlg.screen_guard.detach()
            dlg.close()
            dlg.deleteLater()
            self.app.processEvents()
            gc.collect()

    def test_reset_toolbar_dialogs_and_replace_canvas_figure_cleanup(self):
        """Replacing canvas figure must close and detach any open Matplotlib _subplot_dialog."""
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

        canvas = FigureCanvasQTAgg(Figure())
        toolbar = NavigationToolbar2QT(canvas, None)

        fake_dialog = MagicMock()
        toolbar._subplot_dialog = fake_dialog
        reset_toolbar_dialogs(toolbar)
        fake_dialog.close.assert_called_once()
        fake_dialog.deleteLater.assert_called_once()
        self.assertIsNone(toolbar._subplot_dialog)

        new_fig = Figure()
        ax = new_fig.subplots()
        ax.plot([0, 1], [0, 1])
        toolbar._subplot_dialog = MagicMock()
        replace_canvas_figure(canvas, toolbar, new_fig)
        self.assertIs(canvas.figure, new_fig)
        self.assertIs(new_fig.canvas, canvas)
        self.assertIsNone(toolbar._subplot_dialog)

        canvas.deleteLater()
        toolbar.deleteLater()
        self.app.processEvents()

    def test_chart_panel_inplace_style_preserves_figure_zoom_ratio_and_title_restore(self):
        with tempfile.TemporaryDirectory() as tmp:
            panel = ChartPanel(settings_path=Path(tmp) / "chart_style.json")
            panel.history = pd.DataFrame(
                {
                    "epoch": [1, 2, 3, 4],
                    "train_data": [10.0, 6.0, 3.0, 1.5],
                    "validation_data": [11.0, 7.0, 4.0, 2.0],
                }
            )
            panel.mode.setCurrentIndex(0)
            panel.redraw()
            self.app.processEvents()

            fig_id = id(panel.canvas.figure)
            ax = panel.canvas.figure.axes[0]
            original_title = ax.get_title()
            self.assertTrue(bool(original_title))

            # Simulate user zoom and manual aspect drag
            ax.set_xlim(1.5, 3.5)
            ax.set_ylim(0.5, 8.5)
            panel.aspect_preview.restore(1.75)

            # Edit 1: font & sizes in-place
            s1 = FigureStyle(
                font_family="Arial",
                axis_label_size=15.0,
                tick_size=13.0,
                legend_size=11.0,
                title_size=17.0,
                show_title=False,
                grid=False,
                width_cm=panel.style.width_cm,
                height_cm=panel.style.height_cm,
                dpi=panel.style.dpi,
                point_size=panel.style.point_size,
                alpha=panel.style.alpha,
            )
            panel.apply_style(s1)
            self.assertEqual(id(panel.canvas.figure), fig_id)
            self.assertEqual(ax.get_xlim(), (1.5, 3.5))
            self.assertEqual(ax.get_ylim(), (0.5, 8.5))
            self.assertAlmostEqual(panel.aspect_preview.ratio, 1.75, places=3)
            self.assertEqual(ax.get_title(), "")
            self.assertAlmostEqual(ax.xaxis.label.get_fontsize(), 15.0, places=2)

            # Edit 2: re-enable show_title -> original default title must be restored
            s2 = FigureStyle(
                font_family="Times New Roman",
                axis_label_size=14.0,
                tick_size=12.0,
                legend_size=10.5,
                title_size=16.0,
                show_title=True,
                title="",
                grid=True,
                width_cm=panel.style.width_cm,
                height_cm=panel.style.height_cm,
                dpi=panel.style.dpi,
                point_size=panel.style.point_size,
                alpha=panel.style.alpha,
            )
            panel.apply_style(s2)
            self.assertEqual(id(panel.canvas.figure), fig_id)
            self.assertEqual(ax.get_title(), original_title)
            self.assertEqual(ax.get_xlim(), (1.5, 3.5))
            self.assertAlmostEqual(ax.title.get_fontsize(), 16.0, places=2)

            panel.deleteLater()
            self.app.processEvents()

    def test_section_plot_and_rock_physics_inplace_style(self):
        # 1) SectionPlot
        doc = SectionPlot()
        sec = Slice(
            title="Test Inline 100",
            xlabel="Crossline",
            ylabel="Time (ms)",
            x=np.array([10.0, 20.0, 30.0]),
            y=np.array([1000.0, 1004.0, 1008.0]),
            values=np.array([[10.0, 20.0, 30.0], [15.0, 25.0, 35.0], [20.0, 30.0, 40.0]]),
            invert_y=True,
        )
        doc.update_section(
            sec,
            {
                "source": "synthetic.sgy",
                "limits": [10.0, 40.0],
                "time_stride": 1,
                "missing_columns": 0,
                "unit": "MPa",
                "positive_only": True,
            },
        )
        fig_id = id(doc.canvas.figure)
        ax = doc.canvas.figure.axes[0]
        ax.set_xlim(12.0, 28.0)
        doc._apply_style_inplace(
            FigureStyle(
                font_family="Arial",
                axis_label_size=14.0,
                tick_size=12.0,
                title_size=16.0,
                title="Custom Section Title",
                width_cm=doc.style.width_cm,
                height_cm=doc.style.height_cm,
            )
        )
        self.assertEqual(id(doc.canvas.figure), fig_id)
        self.assertEqual(ax.get_xlim(), (12.0, 28.0))
        self.assertEqual(ax.get_title(), "Custom Section Title")
        self.assertAlmostEqual(ax.xaxis.label.get_fontsize(), 14.0, places=2)
        doc.deleteLater()

        # 2) RockPhysicsResultView
        with tempfile.TemporaryDirectory() as tmp:
            result = {
                "status": "completed",
                "title": "Gassmann Test",
                "model_id": "gassmann",
                "table": {
                    "columns": ["input.phi", "Vp"],
                    "rows": [[0.1, 4500.0], [0.2, 3800.0], [0.3, 3100.0]],
                },
                "outputs": [{"name": "Vp", "unit": "m/s", "values": [4500.0, 3800.0, 3100.0]}],
                "parameters": {"K_min": 37.0},
            }
            rpv = RockPhysicsResultView(Path(tmp), result=result)
            rp_fig_id = id(rpv.canvas.figure)
            rp_ax = rpv.canvas.figure.axes[0]
            rp_ax.set_xlim(0.12, 0.28)
            rpv._apply_style_inplace(
                FigureStyle(
                    font_family="Arial",
                    axis_label_size=15.0,
                    tick_size=12.5,
                    title_size=17.0,
                    width_cm=rpv.style.width_cm,
                    height_cm=rpv.style.height_cm,
                )
            )
            self.assertEqual(id(rpv.canvas.figure), rp_fig_id)
            self.assertEqual(rp_ax.get_xlim(), (0.12, 0.28))
            self.assertAlmostEqual(rp_ax.xaxis.label.get_fontsize(), 15.0, places=2)
            rpv.deleteLater()
        self.app.processEvents()

    def test_well_curve_viewer_unified_font_style_inplace(self):
        viewer = CurveViewer(None)
        self.assertTrue(hasattr(viewer, "font_button"))
        viewer.render(
            [
                {
                    "well": "Well-A",
                    "name": "GR",
                    "unit": "API",
                    "source": "test.csv",
                    "axis_domain": "depth",
                    "x": np.array([50.0, 80.0, 65.0, 90.0]),
                    "z": np.array([1000.0, 1010.0, 1020.0, 1030.0]),
                },
                {
                    "well": "Well-A",
                    "name": "DT",
                    "unit": "us/ft",
                    "source": "test.csv",
                    "axis_domain": "depth",
                    "x": np.array([75.0, 82.0, 79.0, 88.0]),
                    "z": np.array([1000.0, 1010.0, 1020.0, 1030.0]),
                },
            ]
        )
        self.app.processEvents()
        fig_id = id(viewer.canvas.figure)
        base_ax = viewer.base_axes[0]
        base_ax.set_ylim(1025.0, 1005.0)

        new_style = FigureStyle(
            font_family="Arial",
            axis_label_size=13.5,
            tick_size=11.5,
            legend_size=10.5,
            title_size=14.5,
            grid=True,
            width_cm=viewer.plot_style.width_cm,
            height_cm=viewer.plot_style.height_cm,
        )
        viewer._apply_plot_style_inplace(new_style)
        self.assertEqual(id(viewer.canvas.figure), fig_id)
        self.assertEqual(base_ax.get_ylim(), (1025.0, 1005.0))
        self.assertAlmostEqual(base_ax.xaxis.label.get_fontsize(), 13.5, places=2)
        sup = getattr(viewer.canvas.figure, "_suptitle", None)
        self.assertIsNotNone(sup)
        self.assertEqual(sup.get_text(), "Well-A")
        self.assertAlmostEqual(sup.get_fontsize(), 14.5, places=2)
        viewer.deleteLater()
        self.app.processEvents()

    def test_basin_burial_figure_uses_unified_extended_style_inplace(self):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from overpressure.ui_style import AspectPreview

        cfg = build_model_config(benchmark_test_well_payload())[0]
        res = run_1d_basin_model(cfg)
        init_style = default_basin_figure_style()
        fig = build_burial_and_maturity_figure(res)
        canvas = FigureCanvasQTAgg(fig)
        preview = AspectPreview(canvas)
        preview.restore(1.6)
        self.app.processEvents()

        fig_id = id(canvas.figure)
        ax = canvas.figure.axes[0]
        ax.set_xlim(180.0, 20.0)

        s_edit = FigureStyle(
            font_family="Arial",
            axis_label_size=15.0,
            tick_size=13.0,
            legend_size=12.5,
            title_size=17.0,
            annotation_size=14.0,
            colorbar_label_size=14.5,
            colorbar_tick_size=12.0,
            width_cm=init_style.width_cm,
            height_cm=init_style.height_cm,
            dpi=init_style.dpi,
        )
        apply_basin_style_inplace(canvas, preview, init_style, s_edit)
        self.assertEqual(id(canvas.figure), fig_id)
        self.assertEqual(ax.get_xlim(), (180.0, 20.0))
        self.assertAlmostEqual(preview.ratio, 1.6, places=3)
        self.assertAlmostEqual(ax.xaxis.label.get_fontsize(), 15.0, places=2)
        cbar_axes = [a for a in canvas.figure.axes if a.get_label() == "<colorbar>"]
        self.assertTrue(len(cbar_axes) >= 1)
        self.assertAlmostEqual(cbar_axes[0].yaxis.label.get_fontsize(), 14.5, places=2)

        preview.deleteLater()
        canvas.deleteLater()
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
