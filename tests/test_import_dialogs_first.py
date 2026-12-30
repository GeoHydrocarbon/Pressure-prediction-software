"""Tests verifying all major import dialogs open directly first and select/load files inside."""
from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6.QtWidgets import QApplication, QDialogButtonBox

from overpressure.seismic_import import SeismicImportDialog
from overpressure.spatial_asset_dialog import AssetDialog
from overpressure.well_editors import FormationImportDialog


class TestDialogFirstImports(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_formation_import_dialog_opens_empty_then_loads_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "tops.csv"
            csv_path.write_text(
                "Well,Formation,Top,Base\n"
                "W1,N1,1000,1500\n"
                "W1,E3s,1500,2200\n",
                encoding="utf-8",
            )
            dlg = FormationImportDialog(None, None, existing_wells=["W1"])
            try:
                self.assertEqual(dlg.path, "")
                self.assertFalse(dlg.ok_btn.isEnabled())
                self.assertEqual(dlg.file_edit.text(), "")

                dlg.load_file(csv_path)
                self.app.processEvents()
                self.assertTrue(dlg.ok_btn.isEnabled())
                self.assertEqual(Path(dlg.file_edit.text()).name, "tops.csv")
                grouped = dlg.extract_formations_by_well()
                self.assertIn("W1", grouped)
                self.assertEqual(len(grouped["W1"]), 2)
                self.assertEqual(grouped["W1"][0]["name"], "N1")
            finally:
                dlg.screen_guard.detach()
                dlg.close()
                dlg.deleteLater()

    def test_asset_dialog_coordinates_and_trajectory_open_empty_then_load(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            coord_csv = Path(td) / "coords.csv"
            coord_csv.write_text(
                "well,X,Y\n"
                "W1,520100.5,4210200.0\n"
                "W2,521300.0,4211400.5\n",
                encoding="utf-8",
            )
            dlg = AssetDialog(None, None, "coordinates", start_dir=td)
            try:
                ok_btn = dlg.buttons.button(QDialogButtonBox.StandardButton.Ok)
                self.assertEqual(dlg.path, "")
                self.assertFalse(ok_btn.isEnabled())

                dlg.load_file(coord_csv)
                self.app.processEvents()
                self.assertTrue(ok_btn.isEnabled())
                cfg = dlg.config()
                self.assertEqual(Path(cfg["path"]).name, "coords.csv")
                self.assertEqual(cfg["columns"]["well"], "well")
                self.assertEqual(cfg["columns"]["x"], "X")
                self.assertEqual(cfg["columns"]["y"], "Y")
            finally:
                dlg.screen_guard.detach()
                dlg.close()
                dlg.deleteLater()

    def test_seismic_import_dialog_opens_empty_then_selects_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_sgy = Path(td) / "demo_vol.sgy"
            fake_sgy.write_bytes(b"\x00" * 3600)
            dlg = SeismicImportDialog(None, None, {"time_convention": "twt"}, start_dir=td)
            try:
                self.assertIsNone(dlg.path)
                self.assertFalse(dlg.preview_button.isEnabled())
                self.assertFalse(dlg.ok_button.isEnabled())
                self.assertEqual(dlg.file_edit.text(), "")

                dlg.load_file(fake_sgy, auto_preview=False)
                self.app.processEvents()
                self.assertEqual(dlg.path, fake_sgy.resolve())
                self.assertEqual(dlg.label.text(), "demo_vol")
                self.assertTrue(dlg.preview_button.isEnabled())
                self.assertFalse(dlg.ok_button.isEnabled())  # requires preflight before accept
            finally:
                dlg.screen_guard.detach()
                dlg.close()
                dlg.deleteLater()


if __name__ == "__main__":
    unittest.main()
