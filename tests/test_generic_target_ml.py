"""End-to-end tests for generalized ML target curves (TOC, negative SP, and classic Pp)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from PySide6.QtWidgets import QApplication

from overpressure.training import train
from overpressure.chart_panel import ChartPanel
from overpressure.config import Project, is_pressure_target, resolve_target_unit, validate_settings
from overpressure.data import audit_wells
from overpressure.gui import MainWindow
from overpressure.model import ModelBundle
from overpressure.modules.wells import predict_new_wells


def _base_cfg(tmp: Path, wells: list[dict], *, features: list[str], target: str, feature_units: dict[str, str]) -> dict:
    cfg = yaml.safe_load((ROOT / "project.yaml").read_text(encoding="utf-8"))
    cfg["output_dir"] = str(tmp / "outputs")
    cfg["data"]["training_selection"] = "well_library"
    cfg["data"]["development_wells"] = [w["name"] for w in wells]
    cfg["data"]["validation_wells"] = []
    cfg["data"]["blind_wells"] = []
    cfg["data"]["split_method"] = "random_points"
    cfg["data"]["train_ratio"] = 0.8
    cfg["data"]["features"] = list(features)
    cfg["data"]["target_curve"] = target
    cfg["data"]["feature_units"] = dict(feature_units)
    cfg["algorithm"]["name"] = "rf"
    cfg["algorithm"]["rf"]["n_estimators"] = 25
    cfg["algorithm"]["rf"]["n_jobs"] = 1
    cfg["physics"]["enabled"] = False
    cfg["project_data"] = {"wells": wells, "well_assets": [], "horizons": [], "pressure_result": ""}
    cfg["well_prediction"] = {
        "use_library": True,
        "library_wells": [w["name"] for w in wells],
        "independence_confirmed": False,
        "max_gap_m": 0.0,
        "fluid_density": 1.03,
    }
    cfg["workspace"] = {}
    return cfg


def _make_demo_wells(tmp: Path, *, toc_unit_w2: str = "wt%") -> list[dict]:
    rng = np.random.default_rng(7)
    depths = np.arange(2600.0, 2700.0, 1.0)
    wells = []
    for idx, wname in enumerate(("W1", "W2")):
        ac = 70.0 + 0.04 * (depths - 2600.0) + rng.normal(0.0, 0.8, size=depths.size)
        den = 2.45 - 0.002 * (depths - 2600.0) + rng.normal(0.0, 0.01, size=depths.size)
        gr = 60.0 + 25.0 * np.sin((depths - 2600.0) / 15.0 + idx) + rng.normal(0.0, 1.5, size=depths.size)
        toc = np.clip(0.5 + 0.03 * gr + 0.02 * (ac - 70.0) - 0.4 * (den - 2.3), 0.1, 8.0)
        sp = -45.0 + 0.4 * (gr - 60.0) + rng.normal(0.0, 0.5, size=depths.size)  # negative values!
        pp = 1.03 * 9.8 * depths / 1000.0 + 6.0 + 0.08 * (ac - 70.0)
        df = pd.DataFrame({
            "Well": wname,
            "Depth": depths,
            "AC": ac,
            "DEN": den,
            "GR": gr,
            "TOC": toc,
            "SP": sp,
            "Pp": pp,
        })
        csv_path = tmp / f"{wname}.csv"
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

        meas_path = tmp / f"{wname}_meas_pp.csv"
        pd.DataFrame({"Well": [wname, wname], "Depth": [2620.0, 2670.0], "Pp": [35.0, 38.5]}).to_csv(
            meas_path, index=False, encoding="utf-8-sig"
        )

        toc_u = "wt%" if idx == 0 else toc_unit_w2
        curves = [
            {"name": c, "column": c, "unit": u, "depth_column": "Depth", "depth_unit": "m",
             "path": str(csv_path), "well_column": "Well", "well_value": wname,
             "rows": len(depths), "depth_min": float(depths.min()), "depth_max": float(depths.max())}
            for c, u in [("Depth", "m"), ("AC", "us/ft"), ("DEN", "g/cc"), ("GR", "API"), ("TOC", toc_u), ("SP", "mV"), ("Pp", "MPa")]
        ]
        # Attach a sparse measured pressure curve (MPa) to ensure TOC prediction does NOT falsely evaluate against it!
        curves.append({
            "name": "实测压力", "column": "Pp", "unit": "MPa", "depth_column": "Depth", "depth_unit": "m",
            "path": str(meas_path), "well_column": "Well", "well_value": wname, "role": "measurement",
            "rows": 2, "depth_min": 2620.0, "depth_max": 2670.0,
        })
        wells.append({"name": wname, "curves": curves})
    return wells


class TestGenericTargetML(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QApplication.instance() or QApplication([])

    def test_toc_training_prediction_registration_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wells = _make_demo_wells(tmp)
            cfg = _base_cfg(
                tmp,
                wells,
                features=["Depth", "AC", "DEN", "GR"],
                target="TOC",
                feature_units={"Depth": "m", "AC": "us/ft", "DEN": "g/cc", "GR": "API", "TOC": "wt%"},
            )
            proj_path = tmp / "project.yaml"
            proj_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            project = Project(proj_path, cfg)

            # Guard 1: Eaton physics constraint must be rejected for TOC
            bad_phys = yaml.safe_load(yaml.safe_dump(cfg))
            bad_phys["algorithm"]["name"] = "mlp"
            bad_phys["physics"]["enabled"] = True
            bad_phys["physics"]["weight"] = 0.1
            with self.assertRaisesRegex(ValueError, "Eaton"):
                validate_settings(bad_phys)

            # Train RF model on TOC
            model_dir = train(project, smoke=False)
            bundle = ModelBundle(model_dir)
            self.assertEqual(bundle.target_curve, "TOC")
            self.assertEqual(bundle.target_unit, "wt%")
            self.assertFalse(bundle.target_is_pressure)
            self.assertFalse(is_pressure_target(bundle.target_curve, bundle.target_unit))
            self.assertGreater(bundle.metadata["internal_validation_metrics"]["r2"], 0.7)

            # Predict wells with TOC model (wells also contain 35 MPa measured pressure!)
            pred_dir = predict_new_wells(project, model_dir)
            pred_meta = json.loads((pred_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(pred_meta["target_curve"], "TOC")
            self.assertEqual(pred_meta["target_unit"], "wt%")
            self.assertFalse(pred_meta["target_is_pressure"])
            # Must evaluate against TOC (~1-5 wt%), NOT against 35 MPa measured pressure!
            self.assertEqual(pred_meta["reference_source"], "embedded_labels")
            self.assertLess(pred_meta["wells"]["W1"]["mae"], 1.0)
            # Must NOT compute pressure_coefficient for TOC!
            pred_df = pd.read_csv(pred_dir / "predictions.csv", encoding="utf-8-sig")
            self.assertNotIn("pressure_coefficient", pred_df.columns)
            self.assertFalse(pred_meta["per_well_files"][0]["has_pressure_coefficient"])

            # Verify ChartPanel shows wt% instead of MPa
            charts = ChartPanel()
            try:
                charts.load_directory(pred_dir)
                self.assertEqual(charts.target_curve, "TOC")
                self.assertEqual(charts.target_unit, "wt%")
                self.assertFalse(charts.target_is_pressure)
                charts.populate_table()
                self.assertIn("wt%", charts.table.horizontalHeaderItem(3).text())
                charts.populate_matches()
                self.assertIn("TOC (wt%)", charts.table.horizontalHeaderItem(3).text())
            finally:
                charts.close()
                charts.deleteLater()

            # Verify MainWindow UI target dropdown, physics disable, and auto-registration
            win = MainWindow(proj_path)
            try:
                items = [win.library.target.itemText(i) for i in range(win.library.target.count())]
                self.assertEqual(items[0], "Pp")
                self.assertIn("TOC", items)
                self.assertIn("SP", items)

                win.library.target.setCurrentText("TOC")
                self.app.processEvents()
                self.assertFalse(win.physical_enabled.isEnabled())
                self.assertFalse(win.physical_enabled.isChecked())

                # Verify WellPredictionPanel disables fluid_density for TOC model
                win.bundle_path.setText(str(model_dir))
                self.app.processEvents()
                self.assertFalse(win.well_prediction.library_fluid_density.isEnabled())
                self.assertIn("TOC", win.well_prediction.model_target_hint.text())

                # Auto-register TOC predictions into wells
                reg_wells = win.register_ml_prediction_curves(str(pred_dir))
                self.assertEqual(reg_wells, ["W1", "W2"])
                w1_curves = {c["name"]: c for c in win.library.get_well("W1")["curves"]}
                self.assertIn("预测·TOC·RF", w1_curves)
                self.assertEqual(w1_curves["预测·TOC·RF"]["unit"], "wt%")
                self.assertEqual(w1_curves["预测·TOC·RF"]["role"], "prediction")
                self.assertNotIn("预测压力系数·RF", w1_curves)

                # Prediction curve must stay excluded from both feature_list and target dropdown
                feat_names = [win.library.feature_list.item(i).text() for i in range(win.library.feature_list.count())]
                target_names = [win.library.target.itemText(i) for i in range(win.library.target.count())]
                self.assertNotIn("预测·TOC·RF", feat_names)
                self.assertNotIn("预测·TOC·RF", target_names)

                # Now also run classic Pp prediction and verify Pp + PC coexist with 预测·TOC·RF without overwriting!
                pp_cfg = _base_cfg(
                    tmp,
                    wells,
                    features=["Depth", "AC", "DEN", "GR"],
                    target="Pp",
                    feature_units={"Depth": "m", "AC": "us/ft", "DEN": "g/cc", "GR": "API", "Pp": "MPa"},
                )
                pp_proj = Project(tmp / "project_pp.yaml", pp_cfg)
                pp_model = train(pp_proj, smoke=False)
                pp_pred_dir = predict_new_wells(pp_proj, pp_model)
                win.register_ml_prediction_curves(str(pp_pred_dir))
                w1_curves_after = {c["name"]: c for c in win.library.get_well("W1")["curves"]}
                self.assertIn("预测·TOC·RF", w1_curves_after)
                self.assertIn("预测压力·RF", w1_curves_after)
                self.assertIn("预测压力系数·RF", w1_curves_after)
                self.assertEqual(w1_curves_after["预测压力·RF"]["unit"], "MPa")
                self.assertEqual(w1_curves_after["预测压力系数·RF"]["unit"], "无量纲")
            finally:
                win.close()
                win.deleteLater()

    def test_negative_target_sp_preserved_in_training_and_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wells = _make_demo_wells(tmp)
            cfg = _base_cfg(
                tmp,
                wells,
                features=["Depth", "AC", "DEN", "GR"],
                target="SP",
                feature_units={"Depth": "m", "AC": "us/ft", "DEN": "g/cc", "GR": "API", "SP": "mV"},
            )
            proj_path = tmp / "project.yaml"
            proj_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            project = Project(proj_path, cfg)

            audit = audit_wells(project)
            # All 200 rows (mostly negative SP around -45 mV) must be valid!
            self.assertEqual(int(audit.frame["supervised_valid"].sum()), 200)
            self.assertLess(float(audit.frame["Pp"].mean()), -20.0)

            model_dir = train(project, smoke=False)
            bundle = ModelBundle(model_dir)
            self.assertEqual(bundle.target_curve, "SP")
            self.assertEqual(bundle.target_unit, "mV")
            self.assertEqual(bundle.metadata["internal_validation_metrics"]["count"], 40)
            self.assertGreater(bundle.metadata["internal_validation_metrics"]["r2"], 0.8)

            pred_dir = predict_new_wells(project, model_dir)
            pred_meta = json.loads((pred_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(pred_meta["wells"]["W1"]["count"], 100)
            self.assertGreater(pred_meta["wells"]["W1"]["r2"], 0.8)

    def test_cross_well_target_unit_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            wells = _make_demo_wells(tmp, toc_unit_w2="mg/g")
            cfg = _base_cfg(
                tmp,
                wells,
                features=["Depth", "AC", "DEN", "GR"],
                target="TOC",
                feature_units={"Depth": "m", "AC": "us/ft", "DEN": "g/cc", "GR": "API", "TOC": "wt%"},
            )
            proj_path = tmp / "project.yaml"
            proj_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            project = Project(proj_path, cfg)
            with self.assertRaisesRegex(ValueError, "单位.*不一致"):
                audit_wells(project)

    def test_sparse_core_toc_arbitrary_depths_train_predict_and_ui_sync(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            log_depths = np.arange(2800.0, 2850.0, 0.125)
            wells = []
            for idx, wname in enumerate(("Core-1", "Core-2")):
                gr = 60.0 + 30.0 * np.sin((log_depths - 2800.0) / 6.0 + idx)
                ac = 72.0 + 12.0 * np.cos((log_depths - 2800.0) / 8.0)
                den = 2.50 - 0.12 * np.sin((log_depths - 2800.0) / 6.0 + idx)
                log_csv = tmp / f"{wname}_logs.csv"
                pd.DataFrame({
                    "Well": wname,
                    "Depth": log_depths,
                    "GR": gr,
                    "AC": ac,
                    "DEN": den,
                }).to_csv(log_csv, index=False, encoding="utf-8-sig")

                # Sparse core TOC at arbitrary non-0.125m depths (+ 1 out-of-range point at 2900.0 m)
                core_z = np.array([2802.03 + k * 2.00 for k in range(20)] + [2900.0])
                core_gr = 60.0 + 30.0 * np.sin((core_z - 2800.0) / 6.0 + idx)
                core_ac = 72.0 + 12.0 * np.cos((core_z - 2800.0) / 8.0)
                core_den = 2.50 - 0.12 * np.sin((core_z - 2800.0) / 6.0 + idx)
                core_toc = 0.8 + 0.04 * core_gr + 0.02 * (core_ac - 70.0) - 0.6 * (core_den - 2.3)
                toc_csv = tmp / f"{wname}_core_toc.csv"
                pd.DataFrame({"Well": wname, "Depth": core_z, "TOC": core_toc}).to_csv(
                    toc_csv, index=False, encoding="utf-8-sig"
                )

                curves = [
                    {"name": c, "column": c, "unit": u, "depth_column": "Depth", "depth_unit": "m",
                     "path": str(log_csv), "well_column": "Well", "well_value": wname,
                     "rows": len(log_depths), "depth_min": float(log_depths.min()), "depth_max": float(log_depths.max())}
                    for c, u in [("Depth", "m"), ("GR", "API"), ("AC", "us/ft"), ("DEN", "g/cc")]
                ]
                curves.append({
                    "name": "TOC", "column": "TOC", "unit": "wt%", "depth_column": "Depth", "depth_unit": "m",
                    "path": str(toc_csv), "well_column": "Well", "well_value": wname,
                    "rows": len(core_z), "depth_min": float(core_z.min()), "depth_max": float(core_z.max()),
                })
                wells.append({"name": wname, "curves": curves})

            cfg = _base_cfg(
                tmp,
                wells,
                features=["Depth", "GR", "AC", "DEN"],
                target="TOC",
                feature_units={"Depth": "m", "GR": "API", "AC": "us/ft", "DEN": "g/cc", "TOC": "wt%"},
            )
            proj_path = tmp / "project_sparse.yaml"

            # 1. Exact alignment misses non-grid core depths
            cfg["data"]["target_alignment"] = "exact"
            audit_exact = audit_wells(Project(proj_path, cfg))
            self.assertEqual(int(audit_exact.frame["supervised_valid"].sum()), 0)

            # 2. Sparse linear alignment matches all 40 in-range real core points and drops the 2 out-of-range points (no extrapolation!)
            cfg["data"]["target_alignment"] = "sparse_linear"
            cfg["data"]["target_max_gap_m"] = 0.0
            proj_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
            project = Project(proj_path, cfg)
            audit_sparse = audit_wells(project)
            self.assertEqual(len(audit_sparse.frame), 42)
            self.assertEqual(int(audit_sparse.frame["supervised_valid"].sum()), 40)

            # Train RF directly on the 40 real core points
            model_dir = train(project, smoke=False)
            bundle = ModelBundle(model_dir)
            self.assertEqual(bundle.target_curve, "TOC")
            self.assertEqual(bundle.target_unit, "wt%")
            self.assertGreater(bundle.metadata["internal_validation_metrics"]["r2"], 0.7)

            # Predict dense continuous 0.125 m TOC curves & verify validation matches the 20 sparse core points per well!
            pred_dir = predict_new_wells(project, model_dir)
            pred_meta = json.loads((pred_dir / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(pred_meta["valid_prediction_rows"], 800)  # 400 dense depths * 2 wells
            self.assertEqual(pred_meta["wells"]["Core-1"]["count"], 20)
            self.assertEqual(pred_meta["wells"]["Core-2"]["count"], 20)
            self.assertGreater(pred_meta["wells"]["Core-1"]["r2"], 0.85)

            # Verify UI: unified model selector + live target hint + MLP compact layout
            win = MainWindow(proj_path)
            try:
                self.assertTrue(win.bundle_path.isHidden())
                self.assertIn("TOC", win.well_prediction.model_target_hint.text())
                self.assertEqual(win.library.target_alignment.currentData(), "sparse_linear")
                self.assertTrue(win.library.target_max_gap.isEnabled())

                # Selecting the trained TOC model updates dropdown label & live target hint
                win.bundle_path.setText(str(model_dir))
                win.shell.refresh_model_choices()
                self.app.processEvents()
                self.assertIn("TOC (wt%)", win.well_model_choice.currentText())
                self.assertIn("当前模型目标：TOC（wt%）", win.well_prediction.model_target_hint.text())
                self.assertFalse(win.well_prediction.library_fluid_density.isEnabled())
            finally:
                win.close()
                win.deleteLater()


if __name__ == "__main__":
    unittest.main()
