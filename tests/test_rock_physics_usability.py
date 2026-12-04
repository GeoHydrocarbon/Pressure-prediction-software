"""Regression tests for Rock Physics usability upgrades:
- Removal of top-level 'quality' collapsible section in favor of compact Advanced QC dialog
- 5 geological reservoir preset templates preserving well/interval/curve bindings
- Synchronized interactive sliders <-> QLineEdit for elastic parameters
- Well formation interval picker & formation-based layer override generation
- Live Reference Baseline lock/unlock comparison + ΔRMSE
- Unified crossplot style/copy/hover + toolbox keyword search
- Universal LAS/TXT log compatibility in Rock Physics prepare_data
"""

from __future__ import annotations

import os
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from overpressure.config import Project
from overpressure.rock_physics.well_model import (
    OUTPUT_UNITS,
    RESERVOIR_TEMPLATES,
    apply_reservoir_template,
    default_scheme,
    prepare_data,
    validate_scheme,
)
from overpressure.well_library import inspect_curve_file


class RockPhysicsUsabilityCoreTests(unittest.TestCase):
    def test_five_reservoir_templates_validate_and_preserve_well_bindings(self):
        self.assertGreaterEqual(len(RESERVOIR_TEMPLATES), 5)
        base = default_scheme()
        base["well"] = "Well-X"
        base["depth_min"] = 1200.0
        base["depth_max"] = 2500.0
        base["bindings"]["phi"]["curve"] = "POR"
        for name in RESERVOIR_TEMPLATES:
            applied = apply_reservoir_template(base, name)
            validated = validate_scheme(applied)
            self.assertEqual(validated["well"], "Well-X")
            self.assertEqual(validated["depth_min"], 1200.0)
            self.assertEqual(validated["depth_max"], 2500.0)
            self.assertEqual(validated["bindings"]["phi"]["curve"], "POR")
        self.assertIn("AC_RP", OUTPUT_UNITS)
        self.assertIn("IP_RP", OUTPUT_UNITS)

    def test_prepare_data_reads_universal_las_well_curves(self):
        las = (
            "~Version Information\n VERS. 2.0 : CWLS\n WRAP. NO : ONE LINE\n"
            "~Well Information\n WELL. RP-LAS : WELL\n NULL. -999.25 : NULL\n"
            "~Curve Information\n DEPT.M : DEPTH\n POR.FRAC : POR\n VP.M/S : VP\n RHOB.G/CC : DEN\n"
            "~Ascii\n"
            " 1000 0.12 3900 2.40\n"
            " 1010 0.15 3700 2.35\n"
            " 1020 0.18 3500 2.30\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "rp.las"
            p.write_text(las, encoding="utf-8")
            wells = inspect_curve_file(p, depth_column="DEPT", depth_unit="m", forced_well="RP-LAS")
            scheme = default_scheme()
            scheme["well"] = "RP-LAS"
            scheme["depth_min"] = 1000.0
            scheme["depth_max"] = 1020.0
            scheme["bindings"]["phi"] = dict(curve="POR", constant=None, unit="fraction")
            scheme["bindings"]["vp"] = dict(curve="VP", constant=None, unit="m/s")
            scheme["bindings"]["rho"] = dict(curve="DEN", constant=None, unit="g/cc")
            frame, _ = prepare_data(scheme, wells[0])
            self.assertEqual(len(frame), 3)
            self.assertAlmostEqual(float(frame["phi"].iloc[1]), 0.15, places=4)


try:
    from PySide6.QtWidgets import QApplication, QWidget
    _QT_AVAILABLE = True
except ImportError:
    _QT_AVAILABLE = False


@unittest.skipUnless(_QT_AVAILABLE, "Qt unavailable; use desktop interpreter")
class RockPhysicsUsabilityGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        path = self.root / "logs.csv"
        z = np.linspace(1000, 2000, 121)
        pd.DataFrame(
            dict(
                Depth=z,
                POR=np.linspace(8, 22, len(z)),
                VP=4400 - 0.5 * (z - 1000),
                VS=2600 - 0.3 * (z - 1000),
                DEN=2.55 - 0.0001 * (z - 1000),
            )
        ).to_csv(path, index=False)

        wells = inspect_curve_file(
            path,
            forced_well="Well-RP",
            definitions=[dict(name=c, column=c, unit=u) for c, u in [("POR", "%"), ("VP", "m/s"), ("VS", "m/s"), ("DEN", "g/cc")]],
        )
        wells[0]["formations"] = [
            {"name": "Nm", "top_m": 1000.0, "base_m": 1400.0, "thickness_m": 400.0, "color": "#DCEEFB"},
            {"name": "Es3", "top_m": 1400.0, "base_m": 2000.0, "thickness_m": 600.0, "color": "#D9F2E6"},
        ]
        self.owner = QWidget()
        self.owner.project = Project(self.root / "project.yaml", {})
        self.owner.settings = dict(output_dir="outputs")
        self.owner.library = SimpleNamespace(wells=wells)

        from overpressure.rock_physics_panel import RockPhysicsPanel
        self.panel = RockPhysicsPanel(self.owner)
        self.wf = self.panel.workflow
        self.live = self.wf.live
        self.wf.dry_model.setCurrentIndex(self.wf.dry_model.findData("cripor"))
        self.addCleanup(self.owner.close)
        self.addCleanup(self.panel.close)
        self.addCleanup(self.panel.stop)

    def test_qc_removed_from_sidebar_sliders_templates_formations_and_toolbox_search(self):
        # 1) 'quality' is no longer a top-level collapsible sidebar section, but QC controls stay intact!
        self.assertNotIn("quality", self.live.sections)
        self.assertEqual(set(self.live.sections.keys()), {"basic", "matrix", "model", "calibration"})
        self.assertTrue(hasattr(self.live, "advanced_qc_btn"))
        self.assertIn("max_gap_m", self.wf.edits)
        self.assertIn("null_below", self.wf.edits)

        # 2) Interactive sliders sync bidirectionally with QLineEdits AND stay fully visible after polish_layouts()
        from overpressure.ui_style import polish_layouts
        polish_layouts(self.panel)
        self.panel.resize(1280, 760)
        self.panel.show()
        self.live.sections["model"][0].setChecked(True)
        self.app.processEvents()
        for key in ("soft_fraction", "alpha_hard", "alpha_soft", "critical_porosity"):
            edit = self.wf.edits[key]
            parent_rect = edit.parentWidget().rect()
            self.assertGreaterEqual(edit.width(), 88, f"{key} edit width too small")
            self.assertLessEqual(edit.geometry().right(), parent_rect.right(), f"{key} edit clipped off right edge")
        self.assertIn("soft_fraction", self.wf.param_sliders)
        self.assertIn("alpha_soft", self.wf.param_sliders)
        self.wf.param_sliders["soft_fraction"].setValue(500)
        self.assertAlmostEqual(float(self.wf.edits["soft_fraction"].text()), 0.5, places=2)
        self.wf.edits["critical_porosity"].setText("0.45")
        self.assertGreater(self.wf.param_sliders["critical_porosity"].value(), 400)

        # 3) Applying a reservoir template updates minerals/kerogen while keeping well & POR binding
        self.wf.apply_template("富有机质页岩 (Organic-Rich Shale)")
        self.assertTrue(self.wf.kerogen.isChecked())
        self.assertEqual(self.wf.well.currentText(), "Well-RP")
        self.assertEqual(self.wf.bindings["phi"][0].currentData(), "POR")

        # 4) Formation interval picker populates zmin/zmax directly
        self.assertEqual(self.wf.formation_interval.count(), 3)  # 全井段 + Nm + Es3
        self.wf.formation_interval.setCurrentIndex(2)  # Es3
        self.assertAlmostEqual(float(self.wf.zmin.text()), 1400.0, places=1)
        self.assertAlmostEqual(float(self.wf.zmax.text()), 2000.0, places=1)

        # 5) Toolbox search filters models across categories and restores on clear
        total_cats = self.panel.category.count()
        self.assertGreater(total_cats, 0)
        self.panel.model_search.setText("Gassmann")
        self.assertFalse(self.panel.category.isEnabled())
        self.assertGreater(self.panel.model.count(), 0)
        self.panel.model_search.setText("")
        self.assertTrue(self.panel.category.isEnabled())

    def test_live_baseline_lock_and_crossplot_hover_cursor(self):
        with patch(
            "overpressure.rock_physics_live.worker_command",
            return_value=(sys.executable, ["-u", "-m", "overpressure.rock_physics.worker"]),
        ):
            self.panel.resize(1360, 860)
            self.panel.show()
            self.app.processEvents()
            end = time.monotonic() + 25
            while self.live.result.result is None and time.monotonic() < end:
                self.app.processEvents()
                time.sleep(0.03)
            self.assertIsNotNone(self.live.result.result)

            # Lock reference baseline -> adds 3 dashed baseline curves (Vp, Vs, Density)
            base_count = len(self.live.result.viewer.datasets)
            self.live.lock_baseline_btn.setChecked(True)
            self.app.processEvents()
            self.assertIsNotNone(self.live.result.baseline)
            self.assertEqual(len(self.live.result.viewer.datasets), base_count + 3)
            self.assertIn("Δ", self.live.result.statistics.text())

            # Unlock removes baseline cleanly
            self.live.lock_baseline_btn.setChecked(False)
            self.app.processEvents()
            self.assertIsNone(self.live.result.baseline)
            self.assertEqual(len(self.live.result.viewer.datasets), base_count)

            # Live crossplot has hover cursor attached
            self.assertTrue(hasattr(self.live.result.canvas, "_hover_cursor"))


if __name__ == "__main__":
    unittest.main()
