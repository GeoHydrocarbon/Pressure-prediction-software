"""Regression tests for P1 improvements: unit sanity checks, named routing, crash logs, and background AVO."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
import pandas as pd

from overpressure.config import Project
from overpressure.crash_handler import export_diagnostic_bundle, install_global_exception_hook, log_exception
from overpressure.modules.catalog import DATA_TAB_KEYS, PAGE_KEYS, module_for_page, resolve_data_tab, resolve_page
from overpressure.rock_physics.well_model import UNIT_WARNING_PREFIX, unit_sanity_warnings


class P1CoreTests(unittest.TestCase):
    def test_unit_sanity_warnings_detect_mismatched_porosity_sonic_and_density(self):
        # 1) Clean physical ranges produce zero unit warnings
        clean_df = pd.DataFrame({
            "phi": np.linspace(0.08, 0.22, 10),
            "sw": np.linspace(0.3, 1.0, 10),
            "vp": np.linspace(3200.0, 4200.0, 10),
            "vs": np.linspace(1800.0, 2400.0, 10),
            "rho": np.linspace(2.25, 2.55, 10),
        })
        bindings = {
            "phi": {"curve": "POR", "unit": "fraction"},
            "sw": {"curve": "SW", "unit": "fraction"},
            "vp": {"curve": "VP", "unit": "m/s"},
            "vs": {"curve": "VS", "unit": "m/s"},
            "rho": {"curve": "RHOB", "unit": "g/cc"},
        }
        self.assertEqual(unit_sanity_warnings(clean_df, bindings), [])

        # 2) Fraction porosity divided by 100 because unit was mistakenly set to '%'
        bad_df = pd.DataFrame({
            "phi": np.full(10, 0.0012),  # 0.12 / 100
            "vp": np.full(10, 82.0),     # us/ft mis-bound as m/s
            "rho": np.full(10, 2450.0),  # kg/m3 mis-bound as g/cc
        })
        bad_bindings = {
            "phi": {"curve": "POR", "unit": "%"},
            "vp": {"curve": "AC", "unit": "m/s"},
            "rho": {"curve": "DEN", "unit": "g/cc"},
        }
        warnings = unit_sanity_warnings(bad_df, bad_bindings)
        self.assertEqual(len(warnings), 3, warnings)
        self.assertTrue(all(w.startswith(UNIT_WARNING_PREFIX) for w in warnings))
        self.assertTrue(any("fraction" in w for w in warnings))
        self.assertTrue(any("us/ft" in w for w in warnings))
        self.assertTrue(any("kg/m³" in w for w in warnings))

    def test_named_page_routing_and_legacy_index_compatibility(self):
        for idx, key in enumerate(PAGE_KEYS):
            self.assertEqual(resolve_page(key), idx)
            self.assertEqual(resolve_page(idx), idx)
        for idx, key in enumerate(DATA_TAB_KEYS):
            self.assertEqual(resolve_data_tab(key), idx)
            self.assertEqual(resolve_data_tab(idx), idx)
        self.assertIsNone(resolve_data_tab(None))
        self.assertEqual(module_for_page("rock_physics").key, "rock_physics")
        self.assertEqual(module_for_page("basin_modeling").key, "basin_modeling")
        with self.assertRaises(KeyError):
            resolve_page("nonexistent_page")
        with self.assertRaises(IndexError):
            resolve_page(99)

    def test_crash_handler_logs_and_exports_privacy_safe_diagnostic_bundle(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            log_dir = tmp / "logs"
            try:
                raise RuntimeError("simulated test error")
            except RuntimeError:
                exc_type, exc_val, exc_tb = sys.exc_info()
                log_file = log_exception(exc_type, exc_val, exc_tb, context="unit_test", log_dir=log_dir)
            self.assertTrue(log_file.is_file())
            text = log_file.read_text(encoding="utf-8")
            self.assertIn("simulated test error", text)
            self.assertIn("context=unit_test", text)

            # Hook executes cleanly without crashing when show_dialog=False
            prev = sys.excepthook
            try:
                hook = install_global_exception_hook(show_dialog=False, log_dir=log_dir)
                hook(ValueError, ValueError("hooked error"), None)
                self.assertIn("hooked error", log_file.read_text(encoding="utf-8"))
            finally:
                sys.excepthook = prev

            fake_window = SimpleNamespace(
                pages=SimpleNamespace(currentIndex=lambda: resolve_page("rock_physics")),
                library=SimpleNamespace(wells=[{"name": "SecretWell", "curves": [{"name": "AC"}], "formations": []}]),
                catalog=SimpleNamespace(horizons=[]),
                log=SimpleNamespace(toPlainText=lambda: "task log line 1\ntask log line 2"),
            )
            diag_zip = export_diagnostic_bundle(tmp / "diag.zip", window=fake_window, log_dir=log_dir)
            self.assertTrue(diag_zip.is_file())
            with zipfile.ZipFile(diag_zip) as zf:
                names = set(zf.namelist())
                self.assertIn("system_info.json", names)
                self.assertIn("preferences_sanitized.json", names)
                self.assertIn("task_log.txt", names)
                self.assertIn("logs/app_errors.log", names)
                info = json.loads(zf.read("system_info.json").decode("utf-8"))
                self.assertEqual(info["active_page"], "rock_physics")
                self.assertEqual(info["project_counts"]["wells"], 1)
                # Ensure private well names are NOT leaked in diagnostic metadata
                self.assertNotIn("SecretWell", zf.read("system_info.json").decode("utf-8"))


try:
    from PySide6.QtWidgets import QApplication
    _QT = True
except ImportError:
    _QT = False


@unittest.skipUnless(_QT, "Qt unavailable; use desktop interpreter")
class P1GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_avo_workbench_background_auto_refresh_cancel_and_quality_banner(self):
        from overpressure.reservoir_avo_view import ReservoirAvoWorkbench
        from tests.test_reservoir_avo import _make_synthetic_modeling_result

        result, _ = _make_synthetic_modeling_result()
        result["metrics"]["all"]["vp"] = {"count": 100, "rmse": 420.0, "bias": 100.0, "r2": 0.4}
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            settings = {"output_dir": "outputs"}
            owner = SimpleNamespace(
                project=Project(path=tmp / "project.yaml", settings=settings),
                settings=settings,
                library=SimpleNamespace(wells=[{"name": "Well-AVO", "curves": [], "formations": []}], refresh=lambda: None),
            )
            wb = ReservoirAvoWorkbench(owner=owner, result=result, standalone=False)
            self.addCleanup(wb.close)

            # Banner shows well name, RMSE, and poor-fit amber warning
            self.assertIn("Well-AVO", wb.source_banner.text())
            self.assertIn("Vp RMSE=420", wb.source_banner.text())
            self.assertIn("标定", wb.source_banner.text())

            # Changing top depth schedules background refresh automatically (no manual button click!)
            wb.z_top_spin.setValue(2080.0)
            self.assertTrue(wb.is_computing())
            self.assertTrue(wb.wait_until_idle(15000))
            self.assertAlmostEqual(wb.fluid_result["z_top"], 2080.0, places=1)

            # Cancel clears pending debounced job safely
            wb.sw_hc_spin.setValue(0.35)
            self.assertTrue(wb.is_computing())
            wb.cancel_computation()
            self.assertFalse(wb.is_computing())


if __name__ == "__main__":
    unittest.main()
