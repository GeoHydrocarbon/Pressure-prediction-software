"""Tests for Petrel-style embedded Attr/Unit CurveImportDialog and 2-tab WellHeaderImportDialog."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


class PetrelStyleWellImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_curve_import_multi_depth_alias_disambiguation_and_embedded_sync(self):
        from overpressure.well_library_ui import CurveImportDialog, _ATTR_DEPTH, _ATTR_SKIP, _ATTR_WELL

        # Reproduces the exact N55-X1.csv tricky scenario: Well + MD + TVD + AC + DT + DEN (kg/m3 range) + GR
        csv_path = self.root / "N55-X1.csv"
        pd.DataFrame(
            {
                "Well": ["N55-X1", "N55-X1", "N55-X1"],
                "MD": [3225.375, 3225.500, 3225.625],
                "TVD": [3200.1, 3200.2, 3200.3],
                "AC": [57.849, 57.723, 57.660],
                "DT": [58.1, 58.0, 57.9],
                "DEN": [2219.0, 2224.0, 2232.0],  # kg/m3 values while default unit is g/cc -> should warn!
                "GR": [65.0, 66.0, 67.0],
            }
        ).to_csv(csv_path, index=False)

        dlg = CurveImportDialog(None, [str(csv_path)], well="N55-X1", existing_wells=["N55-X1"])
        self.addCleanup(lambda: (dlg.screen_guard.detach(), dlg.close()))

        # 1) Smart detection selects Well as well_column and MD as depth (NOT Well!)
        self.assertEqual(dlg.well_column.currentText(), "Well")
        self.assertEqual(dlg.depth.currentText(), "MD")
        self.assertEqual(dlg._attr_combos[0].currentText(), _ATTR_WELL)
        self.assertEqual(dlg._attr_combos[1].currentText(), _ATTR_DEPTH)

        # 2) Secondary depth column TVD keeps 'TVD' (NOT reserved 'Depth'); duplicate alias DT keeps 'DT' (NOT 'AC')
        defs = dlg.definitions()
        names = [d["name"] for d in defs]
        self.assertIn("TVD", names)
        self.assertNotIn("Depth", names)
        self.assertIn("AC", names)
        self.assertIn("DT", names)
        self.assertEqual(len(names), len(set(names)))

        # 3) Zero validation errors out of the box, AND unit-range warning flags DEN ~2224 g/cc!
        errors, warnings = dlg._collect_validation_issues()
        self.assertEqual(errors, [])
        self.assertTrue(any("DEN" in w and "kg/m³" in w for w in warnings), warnings)

        # 4) Embedded table Row 0 -> skip excludes that curve immediately
        tvd_idx = dlg._headers.index("TVD")
        dlg._attr_combos[tvd_idx].setCurrentText(_ATTR_SKIP)
        self.assertNotIn("TVD", [d["name"] for d in dlg.definitions()])

        # 5) Switching Row 0 on TVD to [Depth] updates top depth combo and clears MD's depth mark
        dlg._attr_combos[tvd_idx].setCurrentText(_ATTR_DEPTH)
        self.assertEqual(dlg.depth.currentText(), "TVD")
        self.assertEqual(dlg._attr_combos[1].currentText(), _ATTR_SKIP)

        # 6) Duplicate curve name triggers column-specific diagnostic error
        dt_idx = dlg._headers.index("DT")
        dlg._attr_combos[dt_idx].setCurrentText("AC")
        errs_dup, _ = dlg._collect_validation_issues()
        self.assertTrue(any("重复" in e and "AC" in e for e in errs_dup), errs_dup)

        # 7) Quick button '仅常用测井' & '全部 skip'
        dlg._select_common_log_cols()
        common_names = [d["name"] for d in dlg.definitions()]
        self.assertIn("AC", common_names)
        self.assertIn("DEN", common_names)
        self.assertIn("GR", common_names)
        dlg._skip_all_curves()
        self.assertEqual(dlg.definitions(), [])
        self.app.processEvents()

    def test_well_header_import_file_tab_and_list_tab(self):
        from PySide6.QtWidgets import QMenu
        from overpressure.gui import MainWindow
        from overpressure.well_header_import import WellHeaderImportDialog

        # 1) File tab: comment lines + space-separated well headers + X/Y Shift + km -> m unit conversion
        txt_path = self.root / "well_headers.txt"
        txt_path.write_text(
            "# Exported well header table\n"
            "# Coordinate system: local km\n"
            "WellName X_Coord Y_Coord TD KB WellType Remark\n"
            "N55-X1 520.5 4120.25 3650 12.5 直井 重点井\n"
            "N55-X2 521.0 4121.00 3720 13.0 斜井 对比井\n",
            encoding="utf-8",
        )
        dlg = WellHeaderImportDialog(None, existing_wells=["N55-X1"])
        self.addCleanup(lambda: (dlg.screen_guard.detach(), dlg.close()))
        dlg.skip_row_spin.setValue(2)
        dlg.load_file(txt_path)
        # Switch X and Y units to km and apply X Shift = +100 m, Y Shift = -50 m
        x_idx = next(i for i, cb in enumerate(dlg._file_attr_combos) if cb.currentData() == "x")
        y_idx = next(i for i, cb in enumerate(dlg._file_attr_combos) if cb.currentData() == "y")
        dlg._file_unit_combos[x_idx].setCurrentIndex(dlg._file_unit_combos[x_idx].findData("km"))
        dlg._file_unit_combos[y_idx].setCurrentIndex(dlg._file_unit_combos[y_idx].findData("km"))
        dlg.x_shift_spin.setValue(100.0)
        dlg.y_shift_spin.setValue(-50.0)

        recs, warns = dlg.collect_wells()
        self.assertEqual(warns, [])
        self.assertEqual([r["name"] for r in recs], ["N55-X1", "N55-X2"])
        self.assertAlmostEqual(recs[0]["wellhead"]["x"], 520600.0, places=3)
        self.assertAlmostEqual(recs[0]["wellhead"]["y"], 4120200.0, places=3)
        self.assertAlmostEqual(recs[0]["wellhead"]["max_md_m"], 3650.0, places=3)
        self.assertAlmostEqual(recs[0]["wellhead"]["kb_m"], 12.5, places=3)
        self.assertEqual(recs[0]["wellhead"]["well_type"], "直井")
        self.assertEqual(recs[0]["notes"], "重点井")

        # 2) List tab: clipboard paste + unit conversion (ft -> m for Max MD) + default well type
        dlg.tabs.setCurrentIndex(1)
        dlg._list_unit_combos[3].setCurrentIndex(dlg._list_unit_combos[3].findData("ft"))
        dlg.default_well_type_combo.setCurrentIndex(dlg.default_well_type_combo.findData("设计井"))
        self.app.clipboard().setText("W-NEW1\t500000\t4000000\t10000\t15\t\t粘贴测试\nW-NEW2\t500500\t4000800\t12000\t18\t探井\t\n")
        dlg.list_table.setCurrentCell(1, 0)
        pasted_n = dlg.list_table.paste_from_clipboard()
        self.assertEqual(pasted_n, 2)

        list_recs, list_warns = dlg.collect_wells()
        self.assertEqual(list_warns, [])
        self.assertEqual([r["name"] for r in list_recs], ["W-NEW1", "W-NEW2"])
        self.assertAlmostEqual(list_recs[0]["wellhead"]["max_md_m"], 3048.0, places=2)
        self.assertEqual(list_recs[0]["wellhead"]["well_type"], "设计井")
        self.assertEqual(list_recs[1]["wellhead"]["well_type"], "探井")

        # 3) Verify context menu exposes batch well header import entry
        cfg = yaml.safe_load((ROOT / "project.yaml").read_text(encoding="utf-8"))
        cfg["project_data"]["wells"] = []
        proj_path = self.root / "project.yaml"
        proj_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        w = MainWindow(proj_path)
        self.addCleanup(w.close)
        menu = QMenu()
        w.shell.build_context_menu(menu, {"group": "井"})
        self.assertIn("批量建井 / 导入井头信息（文件或粘贴）…", [a.text() for a in menu.actions()])
        self.app.processEvents()

    def test_forward_ciflog_hash_header_resample_and_transform_to_las(self):
        import numpy as np
        from overpressure.universal_table import convert_log_file_to_las, read_universal_table
        from overpressure.well_library import inspect_curve_file
        from overpressure.well_library_ui import CurveImportDialog

        # 1) Forward / CIFLog format 1 (with malformed numeric token on row 3, matching user's reference screenshot)
        fwd_path = self.root / "W_FWD.txt"
        fwd_path.write_text(
            "STDEP=1000\n"
            "ENDEP=1001\n"
            "RLEV=0.125\n"
            "CURVENAME=DEPTH, DT, GR\n"
            "#\n"
            "1000      257.565   54.996\n"
            "1000.125  263.205   55.862\n"
            "1000.250  263.270.563 57.774\n"
            "1000.500  265.000   58.500\n"
            "1001.000  268.000   60.000\n",
            encoding="utf-8",
        )
        df1, meta1 = read_universal_table(fwd_path)
        self.assertEqual(meta1["format"], "forward_kv")
        self.assertAlmostEqual(meta1["rlev"], 0.125, places=6)
        self.assertEqual(list(df1.columns), ["DEPTH", "DT", "GR"])
        self.assertEqual(len(df1), 5)
        self.assertTrue(pd.isna(df1.loc[2, "DT"]))
        self.assertAlmostEqual(float(df1.loc[2, "GR"]), 57.774, places=3)

        # 2) #-prefixed header format 2
        hash_path = self.root / "W_HASH.txt"
        hash_path.write_text(
            "#DEPTH    DT        GR\n"
            "1000      257.565   54.996\n"
            "1000.125  263.205   55.862\n"
            "1000.250  264.100   57.774\n",
            encoding="utf-8",
        )
        df2, meta2 = read_universal_table(hash_path)
        self.assertEqual(meta2["format"], "hash_header")
        self.assertEqual(list(df2.columns), ["DEPTH", "DT", "GR"])
        self.assertEqual(len(df2), 3)

        # 3) CurveImportDialog loads both files, auto-detects RLEV=0.125, switches preview cleanly
        dlg = CurveImportDialog(None, [str(fwd_path), str(hash_path)])
        self.addCleanup(lambda: (dlg.screen_guard.detach(), dlg.close()))
        self.assertEqual(dlg.file_combo.count(), 2)
        self.assertEqual(dlg._detected_format, "forward_kv")
        self.assertAlmostEqual(dlg.resample_step_spin.value(), 0.125, places=4)
        self.assertFalse(dlg.resample_cb.isChecked())
        self.assertEqual(dlg.depth.currentText(), "DEPTH")
        self.assertEqual({d["name"] for d in dlg.definitions()}, {"AC", "GR"})
        # Switch to 2nd file in combo
        dlg.file_combo.setCurrentIndex(1)
        self.assertEqual(dlg._detected_format, "hash_header")
        # Enable Resample (0.25 m) and inspect specs
        dlg.resample_cb.setChecked(True)
        dlg.resample_step_spin.setValue(0.25)
        specs = dlg.specs()
        self.assertEqual(len(specs), 2)
        self.assertAlmostEqual(specs[0]["resample_step"], 0.25, places=4)

        # 4) inspect_curve_file with resample_step=0.25 produces uniform grid without touching original file
        orig_bytes = fwd_path.read_bytes()
        res_dir = self.root / "resampled_out"
        wells = inspect_curve_file(
            fwd_path,
            depth_column="DEPTH",
            depth_unit="m",
            definitions=[{"column": "DT", "name": "AC", "unit": "us/m"}, {"column": "GR", "name": "GR", "unit": "API"}],
            drop_invalid_depth=True,
            dedupe_depth=True,
            resample_step=0.25,
            resample_output_dir=res_dir,
        )
        self.assertEqual(fwd_path.read_bytes(), orig_bytes)
        self.assertEqual(len(wells), 1)
        ac_ref = next(c for c in wells[0]["curves"] if c["name"] == "AC")
        self.assertAlmostEqual(ac_ref["resampled_step_m"], 0.25)
        df_res = pd.read_csv(ac_ref["path"])
        np.testing.assert_allclose(df_res["Depth"].to_numpy(), [1000.0, 1000.25, 1000.5, 1000.75, 1001.0], atol=1e-6)

        # 5) Transform both files into standard LAS 2.0 and round-trip parse them back
        las_out = self.root / "converted_las"
        written1 = convert_log_file_to_las(fwd_path, las_out, resample_step=0.25)
        written2 = convert_log_file_to_las(hash_path, las_out)
        self.assertEqual(len(written1), 1)
        self.assertEqual(len(written2), 1)
        las_df1, las_meta1 = read_universal_table(written1[0])
        self.assertEqual(las_meta1["format"], "las")
        self.assertEqual(las_meta1["well_name"], "W_FWD")
        self.assertEqual(len(las_df1), 5)
        las_df2, las_meta2 = read_universal_table(written2[0])
        self.assertEqual(las_meta2["format"], "las")
        self.assertEqual(len(las_df2), 3)

        # 6) Direct entry with empty paths=[] (right-click -> dialog opens immediately before Browse)
        empty_dlg = CurveImportDialog(None, [], well="N18", existing_wells=["N18"])
        self.addCleanup(lambda: (empty_dlg.screen_guard.detach(), empty_dlg.close()))
        self.assertFalse(empty_dlg.ok_button.isEnabled())
        self.assertFalse(empty_dlg.las_convert_btn.isEnabled())
        self.assertTrue(empty_dlg.well_column.isHidden())
        self.assertTrue(empty_dlg.depth.isHidden())
        self.assertTrue(empty_dlg.depth_unit.isHidden())
        self.assertFalse(empty_dlg.advanced_box.isVisible())
        self.assertEqual(empty_dlg.resolved_target_well(), "N18")
        # Loading a file directly populates preview and enables OK
        empty_dlg.paths = [str(fwd_path)]
        empty_dlg._sync_file_combo(0)
        empty_dlg._on_active_file_changed()
        self.assertTrue(empty_dlg.ok_button.isEnabled())
        self.assertEqual(empty_dlg._attr_combos[0].currentText(), "深度")
        self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
