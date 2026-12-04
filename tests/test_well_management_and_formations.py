"""Regression tests for:
- Universal multi-format table & LAS 2.0 reader
- Target-well routing, multi-well filtering, and crash-safe import dialog lifecycle
- Manual well creation (well name only) and WellInfoEditorDialog (wellhead, pressure, formations)
- Well formation tops import, CurveViewer formation column/overlay, and 1D Basin Modeling bidirectional sync
"""

from __future__ import annotations

import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from overpressure.basin_modeling.service import build_model_config
from overpressure.basin_modeling.solver import run_1d_basin_model
from overpressure.charts import FigureStyle
from overpressure.universal_table import list_excel_sheets, parse_las_file, read_universal_table
from overpressure.well_library import inspect_curve_file, merge_wells


class UniversalReaderCoreTests(unittest.TestCase):
    def test_las_2_0_parsing_units_nulls_and_well_name(self):
        las_text = (
            "~Version Information\n"
            " VERS. 2.0 : CWLS LOG ASCII STANDARD\n"
            " WRAP. NO  : ONE LINE PER DEPTH STEP\n"
            "~Well Information\n"
            " WELL. DY-108 : WELL NAME\n"
            " NULL. -999.25 : NULL VALUE\n"
            "~Curve Information\n"
            " DEPT.M     : DEPTH\n"
            " DT  .US/FT : SONIC\n"
            " RHOB.G/CC  : DENSITY\n"
            " GR  .API   : GAMMA RAY\n"
            "~Ascii\n"
            " 1000.0  85.2  2.35  62.0\n"
            " 1001.0  -999.25  2.38  65.0\n"
            " 1002.0  82.1  2.41  58.5\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "dy108.las"
            p.write_text(las_text, encoding="utf-8")
            df, meta = parse_las_file(p)
            self.assertEqual(meta["well_name"], "DY-108")
            self.assertEqual(meta["units"]["DEPT"], "M")
            self.assertEqual(meta["units"]["DT"], "US/FT")
            self.assertEqual(len(df), 3)
            self.assertTrue(np.isnan(df.loc[1, "DT"]))
            self.assertAlmostEqual(float(df.loc[2, "RHOB"]), 2.41, places=3)

            wells = inspect_curve_file(p, depth_column="DEPT", depth_unit="m", forced_well="DY-108")
            self.assertEqual(len(wells), 1)
            self.assertEqual(wells[0]["name"], "DY-108")
            curve_names = {c["name"] for c in wells[0]["curves"]}
            self.assertTrue({"Depth", "AC", "DEN", "GR"}.issubset(curve_names))

    def test_whitespace_txt_with_title_unit_row_nulls_and_dedupe(self):
        txt = (
            "# Exported from Petrel\n"
            "Well   MD    DT_P    RHOB    CustomLog\n"
            "-      m     us/ft   g/cc    ohm.m\n"
            "W1     1500  80.0    2.30    12.5\n"
            "W1     1500  80.5    2.31    12.6\n"
            "W1     -5    79.0    2.32    12.0\n"
            "W1     1510  -9999   2.35    14.0\n"
            "W2     1500  75.0    2.45    20.0\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "logs.txt"
            p.write_text(txt, encoding="utf-8")
            opts = {
                "header_row": 2,
                "unit_row": 3,
                "data_row": 4,
                "delimiter": "whitespace",
                "encoding": "auto",
                "null_values": "-999.25, -9999",
            }
            df, meta = read_universal_table(p, opts)
            self.assertEqual(meta["units"]["DT_P"], "us/ft")
            self.assertEqual(meta["units"]["CustomLog"], "ohm.m")
            self.assertTrue(np.isnan(df.loc[3, "DT_P"]))

            # Filter multi-well file to target well W1 with invalid-depth skip + dedupe
            wells = inspect_curve_file(
                p,
                well_column="Well",
                depth_column="MD",
                depth_unit="m",
                forced_well="W1",
                filter_forced_well=True,
                drop_invalid_depth=True,
                dedupe_depth=True,
                import_options=opts,
            )
            self.assertEqual(len(wells), 1)
            self.assertEqual(wells[0]["name"], "W1")
            self.assertEqual(wells[0]["curves"][0]["rows"], 2)  # 1500 (deduped) & 1510 (-5 dropped)

    def test_multi_sheet_excel_and_merge_wells_preserves_formations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "multi.xlsx"
            with pd.ExcelWriter(p, engine="openpyxl") as writer:
                pd.DataFrame({"Note": ["Cover sheet"]}).to_excel(writer, sheet_name="README", index=False)
                pd.DataFrame({"Depth": [1000.0, 1100.0], "GR": [55.0, 72.0]}).to_excel(writer, sheet_name="Logs", index=False)
            sheets = list_excel_sheets(p)
            self.assertEqual(sheets, ["README", "Logs"])
            df, meta = read_universal_table(p, {"sheet_name": "Logs", "header_row": 1, "unit_row": 0, "data_row": 2})
            self.assertEqual(list(df.columns), ["Depth", "GR"])
            self.assertEqual(len(df), 2)

        # merge_wells must preserve existing formations & wellhead when adding new curves
        existing = [{"name": "W1", "curves": [], "wellhead": {"x": 100.0, "y": 200.0}, "formations": [{"name": "Es3", "top_m": 2000.0, "base_m": 2500.0}]}]
        merged = merge_wells(existing, [{"name": "W1", "curves": [{"name": "GR", "column": "GR"}]}])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["wellhead"], {"x": 100.0, "y": 200.0})
        self.assertEqual(len(merged[0]["formations"]), 1)
        self.assertEqual(len(merged[0]["curves"]), 1)


try:
    from PySide6.QtWidgets import QApplication
    _QT_AVAILABLE = True
except ImportError:
    _QT_AVAILABLE = False


@unittest.skipUnless(_QT_AVAILABLE, "Qt unavailable; use desktop interpreter")
class WellManagementAndFormationsGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_repeated_import_dialogs_and_formation_import(self):
        from overpressure.well_editors import FormationImportDialog, NewWellDialog, normalize_formations
        from overpressure.well_library_ui import CurveImportDialog

        fms = normalize_formations([
            {"name": "Nm", "top_m": 0.0},
            {"name": "Ng", "top_m": 800.0, "thickness_m": 450.0},
            {"name": "Es1", "top_m": 1250.0, "base_m": 1700.0},
        ])
        self.assertEqual(fms[0]["base_m"], 800.0)
        self.assertEqual(fms[1]["base_m"], 1250.0)
        self.assertEqual(fms[2]["thickness_m"], 450.0)

        with tempfile.TemporaryDirectory() as tmp:
            log_csv = Path(tmp) / "w1_logs.csv"
            log_csv.write_text("well,Depth,AC,GR\nW1,1000,82,55\nW1,1010,80,60\nW2,1000,75,45\n", encoding="utf-8")

            # Stress-test opening/closing CurveImportDialog 4 times targeting W1 (zero crash)
            for _ in range(4):
                dlg = CurveImportDialog(None, [str(log_csv)], well="W1", measured=False, existing_wells=["W1", "W2"])
                self.assertEqual(dlg.target_mode.currentData(), "target")
                self.assertEqual(dlg.resolved_target_well(), "W1")
                specs = dlg.specs()
                self.assertEqual(specs[0]["forced_well"], "W1")
                self.assertTrue(specs[0]["filter_forced_well"])
                dlg.screen_guard.detach()
                dlg.close()
                dlg.deleteLater()
                self.app.processEvents()
                gc.collect()

            # Test FormationImportDialog on multi-well tops file filtered to target well
            tops_txt = Path(tmp) / "tops.txt"
            tops_txt.write_text(
                "Well\tFormation\tTop\tBase\tAge\tLithology\n"
                "W1\tNm\t0\t900\t12\t泥岩\n"
                "W1\tEs3\t900\t1800\t40\t砂岩\n"
                "W2\tNm\t0\t750\t12\t泥岩\n",
                encoding="utf-8",
            )
            fdlg = FormationImportDialog(None, tops_txt, forced_well="W1", existing_wells=["W1", "W2"])
            extracted = fdlg.extract_formations_by_well()
            self.assertEqual(list(extracted.keys()), ["W1"])
            self.assertEqual([f["name"] for f in extracted["W1"]], ["Nm", "Es3"])
            fdlg.screen_guard.detach()
            fdlg.close()
            fdlg.deleteLater()

            # Test NewWellDialog name-only validation
            nwd = NewWellDialog(None, existing_names=["W1"])
            nwd.name_edit.setText("BrandNewWell")
            nwd._validate_and_accept()
            self.assertEqual(nwd.values()["name"], "BrandNewWell")
            self.assertEqual(nwd.values()["wellhead"], {})
            nwd.screen_guard.detach()
            nwd.deleteLater()
        self.app.processEvents()

    def test_curve_viewer_formation_column_overlay_and_inplace_typography(self):
        from overpressure.well_curve_viewer import CurveViewer
        from overpressure.well_editors import normalize_formations

        viewer = CurveViewer(None)
        viewer._override_formations = normalize_formations([
            {"name": "Nm", "top_m": 1000.0, "base_m": 1015.0},
            {"name": "Es3", "top_m": 1015.0, "base_m": 1030.0},
        ])
        viewer.render([
            {
                "well": "Well-F",
                "name": "GR",
                "unit": "API",
                "source": "test.csv",
                "axis_domain": "depth",
                "x": np.array([50.0, 70.0, 65.0, 90.0]),
                "z": np.array([1000.0, 1010.0, 1020.0, 1030.0]),
            },
        ])
        self.app.processEvents()
        self.assertIsNotNone(viewer.formation_axis)
        self.assertEqual(viewer.formation_axis.get_title(), "地层")
        fm_texts = [t.get_text() for t in viewer.formation_axis.texts]
        self.assertIn("Nm", fm_texts)
        self.assertIn("Es3", fm_texts)

        # In-place style edit updates formation labels without crash
        viewer._apply_plot_style_inplace(
            FigureStyle(
                font_family="Arial",
                axis_label_size=13.0,
                tick_size=11.0,
                title_size=14.0,
                annotation_size=15.5,
                width_cm=viewer.plot_style.width_cm,
                height_cm=viewer.plot_style.height_cm,
            )
        )
        # Multi-panel formation labels scale as max(annotation_size - 1.5, 8.0) -> 14.0
        self.assertAlmostEqual(viewer.formation_axis.texts[0].get_fontsize(), 14.0, places=1)

        # Toggling off removes formation column cleanly
        viewer.show_formations_cb.setChecked(False)
        self.app.processEvents()
        self.assertIsNone(viewer.formation_axis)

        viewer.deleteLater()
        self.app.processEvents()

    def test_empty_well_manual_editor_and_basin_formation_bidirectional_sync(self):
        from overpressure.gui import MainWindow
        from overpressure.runtime import default_project
        from overpressure.well_editors import WellInfoEditorDialog, normalize_formations

        with tempfile.TemporaryDirectory() as tmp:
            cfg_proj = yaml.safe_load(default_project().read_text(encoding="utf-8"))
            cfg_proj["seismic"]["density_file"] = ""
            cfg_proj["seismic"]["impedance_file"] = ""
            cfg_proj["project_data"] = dict(wells=[], well_assets=[], horizons=[], pressure_result="", max_distance=25.0, vertical_fallback=True)
            cfg_proj["workspace"] = {}
            proj = Path(tmp) / "project.yaml"
            proj.write_text(yaml.safe_dump(cfg_proj, allow_unicode=True, sort_keys=False), encoding="utf-8")

            win = MainWindow(proj)
            win.geometry_timer.stop()
            self.app.processEvents()

            # 1) Create empty well with name only
            win.library.create_well("EmptyWell-1")
            self.assertIsNotNone(win.library.get_well("EmptyWell-1"))
            self.assertEqual(win.library.get_well("EmptyWell-1")["curves"], [])

            # 2) Add formations via WellInfoEditorDialog and verify sync to 1D Basin Modeling
            fms = normalize_formations([
                {"name": "Q", "top_m": 0.0, "base_m": 400.0, "age_ma": 2.5, "lithology": "砂岩"},
                {"name": "Nm", "top_m": 400.0, "base_m": 1200.0, "age_ma": 12.0, "lithology": "泥岩"},
                {"name": "Es3", "top_m": 1200.0, "base_m": 2200.0, "age_ma": 40.0, "lithology": "泥岩"},
            ])
            well_obj = win.library.get_well("EmptyWell-1")
            well_obj["formations"] = fms
            win.library.refresh()
            self.app.processEvents()

            # Verify opening 1D basin modeling on EmptyWell-1 auto-seeds stratigraphy from formations
            win.basin_modeling.open_well("EmptyWell-1")
            bm_payload = win.basin_modeling.wells["EmptyWell-1"]
            self.assertEqual([e["name"] for e in bm_payload["events"]], ["Q", "Nm", "Es3"])
            # Forward solver must succeed directly on synced formations!
            bm_cfg = build_model_config(bm_payload)[0]
            bm_res = run_1d_basin_model(bm_cfg)
            self.assertEqual(bm_res.formation_names, ["Q", "Nm", "Es3"])

            # Verify reverse pull: 1D Basin Modeling -> project well formations
            pulled = win.basin_modeling.extract_formations_for_project_well("EmptyWell-1")
            self.assertEqual([f["name"] for f in pulled], ["Q", "Nm", "Es3"])
            self.assertAlmostEqual(pulled[-1]["base_m"], 2200.0, places=1)

            # Verify WellInfoEditorDialog opens cleanly and collects manual pressure + wellhead
            ed = WellInfoEditorDialog(
                win,
                well_obj,
                existing_names=win.library.well_names(),
                on_sync_to_basin=win.basin_modeling.sync_formations_from_project_well,
                on_pull_from_basin=win.basin_modeling.extract_formations_for_project_well,
            )
            ed.x_edit.setText("512345.0")
            ed.y_edit.setText("4123456.0")
            ed.pressure_table.paste_selection("1500\t18.5\n2000\t29.2\n")
            ed._validate_and_accept()
            res_payload = ed.result_payload()
            self.assertEqual(res_payload["wellhead"]["x"], 512345.0)
            self.assertEqual(len(res_payload["measured_points"]), 2)
            ed.screen_guard.detach()
            ed.deleteLater()

            # Save manual wellhead & pressure via shell helpers
            win.shell._sync_manual_wellhead_asset("EmptyWell-1", res_payload["wellhead"])
            win.shell._save_manual_measured_pressure("EmptyWell-1", res_payload["measured_points"])
            self.assertTrue(any(c.get("role") == "measurement" for c in win.library.get_well("EmptyWell-1")["curves"]))

            win.close()
            win.deleteLater()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
