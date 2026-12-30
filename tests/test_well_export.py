"""Unit and GUI tests for batch well-curve export (CSV, Excel, LAS 2.0)."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from overpressure.config import Project
from overpressure.universal_table import read_universal_table
from overpressure.well_export import export_well_curves, list_exportable_curves
from overpressure.well_library import inspect_curve_file, merge_wells

ROOT = Path(__file__).resolve().parents[1]


class WellCurveExportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

        # Well A: standard m / us/ft / g/cc / MPa + ML prediction CSV + time-domain curve (must be ignored)
        p_a = self.root / "A_logs.csv"
        pd.DataFrame(
            {
                "Depth": [1000.0, 1001.0, 1002.0, 1003.0],
                "AC": [80.0, 81.0, np.nan, 83.0],
                "DEN": [2.30, 2.31, 2.32, 2.33],
            }
        ).to_csv(p_a, index=False)

        p_a_pred = self.root / "A_pred.csv"
        pd.DataFrame(
            {
                "well": ["A", "A", "A"],
                "Depth": [1000.0, 1002.0, 1004.0],
                "Pp_pred": [12.0, 12.5, 13.0],
                "pressure_coefficient": [1.18, 1.23, 1.28],
            }
        ).to_csv(p_a_pred, index=False)

        # Well B: kg/m3 density & kPa pressure to verify canonical unit conversion
        p_b = self.root / "B_logs.csv"
        pd.DataFrame(
            {
                "Depth": [2000.0, 2001.0, 2002.0],
                "AC": [70.0, 71.0, 72.0],
                "DEN": [2400.0, 2410.0, 2420.0],
                "Pp": [25000.0, 25500.0, 26000.0],
            }
        ).to_csv(p_b, index=False)

        wells = []
        wells = merge_wells(
            wells,
            inspect_curve_file(
                p_a,
                forced_well="A",
                definitions=[
                    {"column": "AC", "name": "AC", "unit": "us/ft"},
                    {"column": "DEN", "name": "DEN", "unit": "g/cc"},
                ],
            ),
        )
        wells = merge_wells(
            wells,
            [
                {
                    "name": "A",
                    "curves": [
                        {
                            "path": str(p_a_pred),
                            "well_column": "well",
                            "well_value": "A",
                            "depth_column": "Depth",
                            "depth_unit": "m",
                            "name": "预测压力·XGBoost",
                            "column": "Pp_pred",
                            "unit": "MPa",
                            "role": "prediction",
                        },
                        {
                            "path": str(p_a_pred),
                            "well_column": "well",
                            "well_value": "A",
                            "depth_column": "Depth",
                            "depth_unit": "m",
                            "name": "预测压力系数·XGBoost",
                            "column": "pressure_coefficient",
                            "unit": "无量纲",
                            "role": "prediction",
                        },
                        {
                            "path": str(p_a_pred),
                            "name": "井旁地震道_TWT",
                            "column": "Pp_pred",
                            "axis_domain": "time",
                            "unit": "",
                        },
                    ],
                }
            ],
        )
        wells = merge_wells(
            wells,
            inspect_curve_file(
                p_b,
                forced_well="B",
                definitions=[
                    {"column": "AC", "name": "AC", "unit": "us/ft"},
                    {"column": "DEN", "name": "DEN", "unit": "kg/m3"},
                    {"column": "Pp", "name": "Pp", "unit": "kPa"},
                ],
            ),
        )
        self.wells = wells
        cfg = yaml.safe_load((ROOT / "project.yaml").read_text(encoding="utf-8"))
        cfg["project_data"]["wells"] = wells
        self.project_path = self.root / "project.yaml"
        self.project_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        self.project = Project(self.project_path, cfg)

    def test_list_exportable_curves_skips_depth_and_time_domain(self):
        curves = list_exportable_curves(self.wells)
        names = [c["name"] for c in curves]
        self.assertNotIn("Depth", names)
        self.assertNotIn("井旁地震道_TWT", names)
        self.assertEqual(names, ["AC", "DEN", "预测压力·XGBoost", "预测压力系数·XGBoost", "Pp"])
        ac_meta = next(c for c in curves if c["name"] == "AC")
        self.assertEqual(ac_meta["well_count"], 2)

    def test_per_well_csv_union_intersection_units_and_null_marker(self):
        out_dir = self.root / "out_csv"
        res = export_well_curves(
            self.project,
            self.wells,
            ["A", "B"],
            ["AC", "DEN", "预测压力·XGBoost", "预测压力系数·XGBoost", "Pp"],
            out_dir,
            export_format="per_well_csv",
            align_mode="union",
            canonical_units=True,
            include_well_column=True,
            include_unit_row=True,
            null_value="-999.25",
        )
        self.assertEqual(res["exported_wells"], ["A", "B"])
        self.assertEqual(len(res["files"]), 2)

        # Well A has union depths [1000, 1001, 1002, 1003, 1004]
        raw_a = (out_dir / "A.csv").read_text(encoding="utf-8-sig").splitlines()
        self.assertIn("Well,Depth,AC,DEN,预测压力·XGBoost,预测压力系数·XGBoost,Pp", raw_a[0])
        self.assertIn(",m,us/ft,g/cc,MPa,无量纲,", raw_a[1])
        df_a = pd.read_csv(out_dir / "A.csv", skiprows=[1])
        self.assertEqual(df_a["Depth"].tolist(), [1000.0, 1001.0, 1002.0, 1003.0, 1004.0])
        self.assertAlmostEqual(float(df_a.loc[df_a["Depth"] == 1002.0, "AC"].iloc[0]), -999.25)
        self.assertAlmostEqual(float(df_a.loc[df_a["Depth"] == 1004.0, "预测压力·XGBoost"].iloc[0]), 13.0)

        # Well B DEN converted from kg/m3 -> g/cc and Pp from kPa -> MPa
        df_b = pd.read_csv(out_dir / "B.csv", skiprows=[1])
        np.testing.assert_allclose(df_b["DEN"].to_numpy(), [2.40, 2.41, 2.42], rtol=1e-6)
        np.testing.assert_allclose(df_b["Pp"].to_numpy(), [25.0, 25.5, 26.0], rtol=1e-6)

        # Intersection mode on Well A keeps only [1000, 1002]
        out_inter = self.root / "out_inter"
        export_well_curves(
            self.project,
            self.wells,
            ["A"],
            ["AC", "预测压力·XGBoost"],
            out_inter,
            export_format="per_well_csv",
            align_mode="intersection",
        )
        df_inter = pd.read_csv(out_inter / "A.csv")
        self.assertEqual(df_inter["Depth"].tolist(), [1000.0, 1002.0])

    def test_merged_csv_excel_sheets_las_and_depth_filter(self):
        # 1) Merged CSV with depth filter
        merged_csv = self.root / "merged.csv"
        res_m = export_well_curves(
            self.project,
            self.wells,
            ["A", "B"],
            ["AC", "DEN"],
            merged_csv,
            export_format="merged_csv",
            depth_min=1001.0,
            depth_max=2001.0,
        )
        self.assertEqual(res_m["exported_wells"], ["A", "B"])
        df_m = pd.read_csv(merged_csv)
        self.assertTrue((df_m["Depth"] >= 1001.0).all() and (df_m["Depth"] <= 2001.0).all())
        self.assertEqual(set(df_m["Well"].unique()), {"A", "B"})

        # 2) Merged Excel (one sheet per well)
        merged_xlsx = self.root / "merged_wells.xlsx"
        export_well_curves(
            self.project,
            self.wells,
            ["A", "B"],
            ["AC", "DEN", "预测压力·XGBoost"],
            merged_xlsx,
            export_format="merged_xlsx_sheets",
            include_unit_row=True,
        )
        with pd.ExcelFile(merged_xlsx) as xls:
            self.assertEqual(xls.sheet_names, ["A", "B"])
            df_sheet_a = pd.read_excel(xls, sheet_name="A", skiprows=[1])
        self.assertIn("预测压力·XGBoost", df_sheet_a.columns)

        # 3) Per-well LAS 2.0 round-trip readable by universal_table
        las_dir = self.root / "out_las"
        export_well_curves(
            self.project,
            self.wells,
            ["B"],
            ["AC", "DEN", "Pp"],
            las_dir,
            export_format="per_well_las",
            canonical_units=True,
        )
        las_file = las_dir / "B.las"
        self.assertTrue(las_file.is_file())
        parsed_las, meta = read_universal_table(las_file, {"null_values": "-999.25"})
        self.assertEqual(meta["well_name"], "B")
        self.assertEqual(len(parsed_las), 3)
        np.testing.assert_allclose(pd.to_numeric(parsed_las["DEN"]), [2.40, 2.41, 2.42], rtol=1e-4)

        # 4) Refuse overwriting a source file
        with self.assertRaisesRegex(ValueError, "覆盖原始"):
            export_well_curves(
                self.project,
                self.wells,
                ["A"],
                ["AC"],
                self.root / "A_logs.csv",
                export_format="merged_csv",
            )

    def test_export_dialog_and_workstation_context_menu(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QMenu
        from overpressure.gui import MainWindow
        from overpressure.well_export_dialog import WellCurveExportDialog

        app = QApplication.instance() or QApplication([])
        dlg = WellCurveExportDialog(
            self.project,
            self.wells,
            preselect_wells=["A"],
            preselect_curves=["AC", "预测压力·XGBoost"],
        )
        self.addCleanup(dlg.close)
        self.assertEqual(dlg.selected_wells(), ["A"])
        self.assertEqual(dlg.selected_curves(), ["AC", "预测压力·XGBoost"])

        # Switch quick filter to pressure-only
        dlg._set_curves_by_filter("pressure")
        self.assertEqual(set(dlg.selected_curves()), {"预测压力·XGBoost", "预测压力系数·XGBoost"})

        # Switch format to merged_csv -> forces Well column checked and adapts path to .csv
        dlg.format_combo.setCurrentIndex(dlg.format_combo.findData("merged_csv"))
        self.assertTrue(dlg.well_col_cb.isChecked())
        self.assertFalse(dlg.well_col_cb.isEnabled())
        self.assertTrue(dlg.target_edit.text().lower().endswith(".csv"))

        # Verify workstation context menu exposes export entries
        w = MainWindow(self.project_path)
        self.addCleanup(w.close)
        menu_root = QMenu()
        w.shell.build_context_menu(menu_root, {"group": "井"})
        self.assertIn("批量导出井测井曲线…", [a.text() for a in menu_root.actions()])

        menu_well = QMenu()
        w.shell.build_context_menu(menu_well, {"well": "A"})
        self.assertIn("导出该井测井曲线…", [a.text() for a in menu_well.actions()])

        menu_curve = QMenu()
        w.shell.build_context_menu(menu_curve, {"well": "A", "curve": "预测压力·XGBoost"})
        self.assertIn("导出该曲线…", [a.text() for a in menu_curve.actions()])
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
