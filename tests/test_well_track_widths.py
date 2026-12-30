"""Tests for formation-column & per-track width dragging and dialog synchronization."""
from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PySide6.QtWidgets import QApplication

from overpressure.curve_settings import (
    CurveSettingsDialog,
    DEFAULT_FORMATION_WIDTH,
    DEFAULT_TRACK_WIDTH,
)
from overpressure.well_curve_viewer import CurveViewer, DEFAULT_FORMATION_WEIGHT


class TestWellTrackWidths(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def _make_viewer(self, num_curves: int = 3, with_formations: bool = True) -> CurveViewer:
        viewer = CurveViewer(owner=None)
        viewer.resize(1100, 680)
        viewer.show()
        z = np.linspace(2600.0, 3200.0, 120)
        names = ["GR", "AC", "DEN", "Pp"][:num_curves]
        units = ["API", "us/ft", "g/cc", "MPa"][:num_curves]
        datasets = [
            {
                "well": "Demo-1",
                "name": name,
                "unit": unit,
                "source": "demo.csv",
                "column": name,
                "axis_domain": "depth",
                "points": name == "Pp",
                "z": z,
                "x": np.sin(z / 40.0 + idx) * 10.0 + 50.0,
            }
            for idx, (name, unit) in enumerate(zip(names, units))
        ]
        if with_formations:
            viewer._override_formations = [
                {"name": "N1", "top_m": 2600.0, "base_m": 2800.0, "color": "#FDE68A"},
                {"name": "E3s1", "top_m": 2800.0, "base_m": 3000.0, "color": "#BFDBFE"},
                {"name": "E3s2", "top_m": 3000.0, "base_m": 3200.0, "color": "#A7F3D0"},
            ]
        else:
            viewer._override_formations = []
        viewer.render(datasets)
        self.app.processEvents()
        viewer.canvas.draw()
        self.app.processEvents()
        return viewer

    def test_default_narrow_formation_and_single_track_divider(self) -> None:
        viewer = self._make_viewer(num_curves=1, with_formations=True)
        try:
            self.assertAlmostEqual(viewer.formation_weight, DEFAULT_FORMATION_WEIGHT, places=2)
            self.assertAlmostEqual(viewer.formation_weight, 0.25, places=2)
            self.assertIsNotNone(viewer.formation_axis)
            ratios = viewer._column_axes()[0].get_subplotspec().get_gridspec().get_width_ratios()
            self.assertEqual(len(ratios), 2)
            self.assertAlmostEqual(ratios[0], 0.25, places=2)
            self.assertAlmostEqual(ratios[1], 1.00, places=2)
            # Even with 1 curve track, divider between formation column and Track 1 must exist!
            divs = viewer.dividers()
            self.assertEqual(len(divs), 1)
        finally:
            viewer.close()
            viewer.deleteLater()

    def test_drag_formation_divider_syncs_with_dialog(self) -> None:
        viewer = self._make_viewer(num_curves=2, with_formations=True)
        try:
            divs = viewer.dividers()
            self.assertEqual(len(divs), 2)  # (fm|track1) and (track1|track2)
            x0, top, bottom = divs[0]
            mid_y = (top + bottom) / 2.0
            dpr = viewer.canvas.device_pixel_ratio
            mpl_x0 = x0 * dpr
            mpl_y = (viewer.canvas.height() - mid_y) * dpr

            # Press on formation divider and drag right by +35 px
            viewer.press_divider(SimpleNamespace(button=1, x=mpl_x0, y=mpl_y))
            self.assertIsNotNone(viewer.track_drag)
            viewer.move_divider(SimpleNamespace(button=1, x=mpl_x0 + 35.0 * dpr, y=mpl_y))
            viewer.release_divider(SimpleNamespace(button=1, x=mpl_x0 + 35.0 * dpr, y=mpl_y))

            self.assertGreater(viewer.formation_weight, DEFAULT_FORMATION_WEIGHT)
            self.assertLess(viewer.weights[0], 1.0)
            self.assertAlmostEqual(viewer.formation_weight + viewer.weights[0], 1.25, places=2)

            # Open CurveSettingsDialog and verify displayed widths match dragged values identically
            track_widths = {i + 1: round(float(w), 2) for i, w in enumerate(viewer.weights)}
            dlg = CurveSettingsDialog(
                viewer,
                viewer.setting_rows(),
                track_widths=track_widths,
                formation_width=round(float(viewer.formation_weight), 2),
                show_formation_width=True,
            )
            try:
                self.assertAlmostEqual(dlg.formation_width(), viewer.formation_weight, places=2)
                self.assertAlmostEqual(dlg.track_widths()[1], viewer.weights[0], places=2)
                self.assertAlmostEqual(dlg.track_widths()[2], viewer.weights[1], places=2)

                # Now edit widths via dialog and apply back to viewer
                dlg.formation_width_spin.setValue(0.18)
                dlg._track_width_spins[1].setValue(0.75)
                dlg._track_width_spins[2].setValue(1.65)
                viewer.apply_plot_settings(
                    dlg.values(),
                    track_widths=dlg.track_widths(),
                    formation_width=dlg.formation_width(),
                )
                self.app.processEvents()

                self.assertAlmostEqual(viewer.formation_weight, 0.18, places=2)
                self.assertAlmostEqual(viewer.weights[0], 0.75, places=2)
                self.assertAlmostEqual(viewer.weights[1], 1.65, places=2)
                ratios = viewer._column_axes()[0].get_subplotspec().get_gridspec().get_width_ratios()
                self.assertAlmostEqual(ratios[0], 0.18, places=2)
                self.assertAlmostEqual(ratios[1], 0.75, places=2)
                self.assertAlmostEqual(ratios[2], 1.65, places=2)

                # Test reset button inside dialog
                dlg._reset_default_widths()
                self.assertAlmostEqual(dlg.formation_width(), DEFAULT_FORMATION_WIDTH, places=2)
                self.assertAlmostEqual(dlg.track_widths()[1], DEFAULT_TRACK_WIDTH, places=2)
                self.assertAlmostEqual(dlg.track_widths()[2], DEFAULT_TRACK_WIDTH, places=2)
            finally:
                dlg.close()
                dlg.deleteLater()
        finally:
            viewer.close()
            viewer.deleteLater()

    def test_dynamic_track_reassignment_updates_width_controls(self) -> None:
        viewer = self._make_viewer(num_curves=3, with_formations=True)
        try:
            dlg = CurveSettingsDialog(
                viewer,
                viewer.setting_rows(),
                track_widths={1: 0.8, 2: 1.2, 3: 1.5},
                formation_width=0.22,
                show_formation_width=True,
            )
            try:
                self.assertEqual(sorted(dlg._track_width_spins.keys()), [1, 2, 3])
                # Merge curve 3 into track 2 -> track 3 spinbox disappears, track 2 preserves 1.2
                dlg.controls[2]["track"].setValue(2)
                self.assertEqual(sorted(dlg._track_width_spins.keys()), [1, 2])
                self.assertAlmostEqual(dlg.track_widths()[1], 0.80, places=2)
                self.assertAlmostEqual(dlg.track_widths()[2], 1.20, places=2)
                self.assertAlmostEqual(dlg.formation_width(), 0.22, places=2)
            finally:
                dlg.close()
                dlg.deleteLater()
        finally:
            viewer.close()
            viewer.deleteLater()


if __name__ == "__main__":
    unittest.main()
