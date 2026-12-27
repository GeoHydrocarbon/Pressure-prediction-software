"""Regression tests for P0 bugs, using the real Project object rather than lookalike mocks."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from overpressure import runtime
from overpressure.config import Project


class WorkerPythonDiscoveryTests(unittest.TestCase):
    def test_inaccessible_candidate_is_skipped_not_fatal(self):
        real_is_file = Path.is_file

        def guarded(path, *args, **kwargs):
            if "pytorch_env" in str(path):
                raise PermissionError(5, "Access is denied", str(path))
            return real_is_file(path, *args, **kwargs)

        with patch.object(Path, "is_file", guarded), patch.dict("os.environ", {}, clear=False):
            import os
            os.environ.pop("PRESSURE_WORKER_PYTHON", None)
            chosen = runtime.worker_python()
        self.assertNotIn("pytorch_env", chosen)
        self.assertTrue(Path(chosen).name.lower().startswith("python"))


try:
    from PySide6.QtWidgets import QApplication
    _QT = True
except ImportError:
    _QT = False


@unittest.skipUnless(_QT, "Qt unavailable; use desktop interpreter")
class ReservoirAvoRealProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _owner(self, tmp: Path):
        settings = {"output_dir": "outputs"}
        project = Project(path=tmp / "project.yaml", settings=settings)
        wells = [{"name": "Well-AVO", "curves": [], "formations": []}]
        library = SimpleNamespace(wells=wells, refresh=lambda: None)
        return SimpleNamespace(project=project, settings=settings, library=library)

    def test_saved_results_are_listed_and_live_curves_save_without_overwrite(self):
        from overpressure.reservoir_avo_view import ReservoirAvoWorkbench
        from tests.test_reservoir_avo import _make_synthetic_modeling_result

        result, _ = _make_synthetic_modeling_result()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            owner = self._owner(tmp)
            # Same layout the rock physics worker uses: <output_dir>/rock_physics/<stamp>/result.json
            saved = tmp / "outputs" / "rock_physics" / "20261205_000000_000000_well_log"
            saved.mkdir(parents=True)
            (saved / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            preview = dict(result, preview={"sampled_rows": 10, "total_rows": 10})
            other = tmp / "outputs" / "rock_physics" / "20261205_000001_000000_preview"
            other.mkdir(parents=True)
            (other / "result.json").write_text(json.dumps(preview, ensure_ascii=False), encoding="utf-8")

            wb = ReservoirAvoWorkbench(owner=owner, standalone=True, live_provider=lambda: result)
            self.addCleanup(wb.close)
            wb.refresh_available_sources()
            files = [wb.source_combo.itemData(i) for i in range(wb.source_combo.count())]
            file_entries = [d for d in files if d and d[0] == "file"]
            self.assertEqual(len(file_entries), 1, files)  # preview results are excluded
            self.assertEqual(Path(file_entries[0][1]), saved)

            # Live source (result_path is None) must save into the project output folder
            wb.source_combo.setCurrentIndex(0)
            wb.sync_if_live_updated()
            self.assertIsNotNone(wb.result)
            wb.load_selected_source()
            self.assertIsNone(wb.result_path)

            # Saved file source loads cleanly through load_selected_source()
            wb.source_combo.setCurrentIndex(1)
            wb.load_selected_source()
            self.assertEqual(wb.result_path, saved.resolve())

            # Switch back to live source and verify non-overwriting CSV saves
            wb.source_combo.setCurrentIndex(0)
            wb.load_selected_source()
            self.assertIsNone(wb.result_path)
            first = wb.save_fluid_curves([("VP_gas", "VP_gas", "m/s")])
            second = wb.save_fluid_curves([("VP_gas", "VP_gas_2", "m/s")])
            self.assertNotEqual(first, second)
            self.assertTrue(first.is_file() and second.is_file())
            self.assertTrue(first.is_relative_to(tmp / "outputs" / "rock_physics" / "fluid_substitution"))
            curves = owner.library.wells[0]["curves"]
            self.assertEqual([c["name"] for c in curves], ["VP_gas", "VP_gas_2"])
            self.assertEqual(curves[0]["path"], str(first.resolve()))

            # Duplicate names are rejected and leave the library untouched
            with self.assertRaises(ValueError):
                wb.save_fluid_curves([("VS_gas", "VP_gas", "m/s")])
            self.assertEqual(len(owner.library.wells[0]["curves"]), 2)


if __name__ == "__main__":
    unittest.main()
