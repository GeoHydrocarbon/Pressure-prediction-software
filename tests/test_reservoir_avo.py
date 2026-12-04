"""Physics and GUI regression tests for the 4-tab Reservoir & AVO Analysis Workbench."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd

from overpressure.rock_physics.well_model import default_scheme, forward, metrics
from overpressure.rock_physics.reservoir_avo import (
    backus_upscale,
    build_rpt_grid,
    classify_avo,
    compute_attribute_separation,
    compute_avo_analysis,
    compute_fluid_scenarios,
    compute_synthetic_gather,
    export_fluid_scenarios_csv,
)


def _make_synthetic_modeling_result():
    """Create a realistic shale-caprock + porous-sand-reservoir + shale-underburden forward result."""
    scheme = default_scheme()
    scheme["well"] = "Well-AVO"
    scheme["depth_min"] = 2000.0
    scheme["depth_max"] = 2200.0
    scheme["salinity_ppm"] = 50000.0
    scheme["oil_density"] = 0.80
    scheme["gas_gravity"] = 0.65
    scheme["parameters"] = dict(soft_fraction=0.10, alpha_hard=0.18, alpha_soft=0.015, critical_porosity=0.40)

    depth = np.linspace(2000.0, 2200.0, 201)  # 1 m spacing
    in_sand = (depth >= 2070.0) & (depth <= 2130.0)
    # Caprock/underburden: low-porosity clay-rich shale; Reservoir: 22% porosity clean sand
    phi = np.where(in_sand, 0.22 + 0.02 * np.sin((depth - 2070.0) / 8.0), 0.06)
    sw = np.where(in_sand, 0.85, 1.0)
    v_qtz = np.where(in_sand, 0.88, 0.25)
    v_clay = 1.0 - v_qtz

    data = pd.DataFrame({
        "Depth": depth,
        "phi": phi,
        "sw": sw,
        "toc": np.zeros_like(depth),
        "temperature": 60.0 + 0.03 * (depth - 2000.0),
        "pressure": 22.0 + 0.01 * (depth - 2000.0),
        "vp": np.full_like(depth, np.nan),
        "vs": np.full_like(depth, np.nan),
        "rho": np.full_like(depth, np.nan),
        "volume_0": v_qtz,
        "volume_1": v_clay,
        "matrix_density": v_qtz * 2.65 + v_clay * 2.60,
        "qc_reason": ["" for _ in depth],
        "model_valid": np.ones(len(depth), dtype=bool),
    })
    out = forward(data, scheme)
    out["vp"] = out["VP_RP"] * 1.005
    out["vs"] = out["VS_RP"] * 0.995
    out["rho"] = out["DEN_RP"] + 0.005

    table = {
        "columns": list(out.columns),
        "rows": [[None if (isinstance(v, float) and not np.isfinite(v)) else v for v in row] for row in out.to_numpy().tolist()],
    }
    result = {
        "kind": "well_rock_physics",
        "title": "Well-AVO · 储层基线模型",
        "well": "Well-AVO",
        "scheme_name": "储层基线模型",
        "table": table,
        "summary": {"rows": len(out), "modeled_rows": int(out["model_valid"].sum()), "invalid_rows": 0},
        "metrics": {"all": metrics(out), "before": metrics(out), "calibration": {}, "validation": {}},
        "calibration": {"mode": "none", "evaluations": 0, "scan": []},
        "warnings": [],
        "parameters": {"adopted_scheme": scheme},
    }
    return result, scheme


class ReservoirAvoPhysicsTests(unittest.TestCase):
    def setUp(self):
        self.result, self.scheme = _make_synthetic_modeling_result()

    def test_fluid_substitution_physical_ordering_and_gassmann_shear_invariance(self):
        fr = compute_fluid_scenarios(
            self.result,
            self.scheme,
            fluid_opts={"sw_oil": 0.20, "sw_gas": 0.20, "gas_gravity": 0.65, "oil_density": 0.80, "salinity_ppm": 50000.0},
            z_top=2070.0,
            z_base=2130.0,
            reservoir_only=True,
        )
        in_z = fr["in_zone"]
        out_z = ~in_z
        sc = fr["scenarios"]

        # Textbook Gassmann physical ordering in porous sand: Vp_gas < Vp_oil < Vp_brine
        self.assertLess(np.nanmean(sc["gas"]["VP"][in_z]), np.nanmean(sc["oil"]["VP"][in_z]))
        self.assertLess(np.nanmean(sc["oil"]["VP"][in_z]), np.nanmean(sc["brine"]["VP"][in_z]))
        self.assertLess(np.nanmean(sc["gas"]["VPVS"][in_z]), np.nanmean(sc["brine"]["VPVS"][in_z]))
        self.assertLess(np.nanmean(sc["gas"]["LAMBDA_RHO"][in_z]), np.nanmean(sc["brine"]["LAMBDA_RHO"][in_z]))

        # Gassmann shear modulus invariance (G_gas == G_brine), so Vs_gas slightly > Vs_brine due to lower rho
        np.testing.assert_allclose(sc["gas"]["G"][in_z], sc["brine"]["G"][in_z], rtol=1e-6)
        self.assertGreater(np.nanmean(sc["gas"]["VS"][in_z]), np.nanmean(sc["brine"]["VS"][in_z]))

        # Reservoir-only mask keeps caprock & underburden strictly equal to in-situ
        np.testing.assert_allclose(sc["gas"]["VP"][out_z], sc["insitu"]["VP"][out_z], rtol=1e-9)

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "fluid.csv"
            export_fluid_scenarios_csv(fr, csv_path)
            exported = pd.read_csv(csv_path)
            self.assertIn("VP_gas", exported.columns)
            self.assertIn("LAMBDA_RHO_brine", exported.columns)
            self.assertEqual(len(exported), 201)

    def test_rpt_grid_and_fluid_separation_kde(self):
        fr = compute_fluid_scenarios(self.result, self.scheme, z_top=2070.0, z_base=2130.0, reservoir_only=True)
        rpt = build_rpt_grid(self.scheme, temperature=62.0, pressure=23.0, hc_fluid="gas")
        self.assertTrue(np.isfinite(rpt["sand_brine"]["IP"]).any())
        self.assertTrue(np.isfinite(rpt["sand_hc"]["VPVS"]).any())
        self.assertGreaterEqual(len(rpt["iso_phi_lines"]), 3)
        # Gas sand trend must sit at lower Vp/Vs than Brine sand trend at matching porosity
        self.assertLess(float(np.nanmean(rpt["sand_hc"]["VPVS"])), float(np.nanmean(rpt["sand_brine"]["VPVS"])))

        sep = compute_attribute_separation(fr, attr="VPVS")
        self.assertTrue(np.isfinite(sep["separation_brine_gas"]))
        self.assertGreater(sep["separation_brine_gas"], 50.0)

    def test_avo_zoeppritz_classification_and_r0_gradient(self):
        fr = compute_fluid_scenarios(self.result, self.scheme, z_top=2070.0, z_base=2130.0, reservoir_only=True)
        ar = compute_avo_analysis(fr, interface="top", cap_thickness_m=30.0, max_angle=45.0)
        curves = ar["curves"]
        self.assertEqual(set(curves.keys()), {"insitu", "brine", "oil", "gas"})
        # Exact Zoeppritz Rpp(0°) matches Aki-Richards intercept R0 closely
        self.assertAlmostEqual(float(curves["gas"]["rpp"][0]), float(curves["gas"]["r0"]), places=2)
        # Gas-charged reservoir has lower (more negative) R0 and steeper negative gradient than Brine
        self.assertLess(curves["gas"]["r0"], curves["brine"]["r0"])
        self.assertLess(curves["gas"]["gradient"], curves["brine"]["gradient"])
        self.assertIn("Class III", classify_avo(-0.10, -0.15))
        self.assertIn("Class I", classify_avo(0.10, -0.15))

    def test_backus_upscaling_and_synthetic_angle_gather(self):
        fr = compute_fluid_scenarios(self.result, self.scheme, z_top=2070.0, z_base=2130.0, reservoir_only=True)
        sc = fr["scenarios"]["brine"]
        vp_b, vs_b, rho_b = backus_upscale(fr["depth"], sc["VP"], sc["VS"], sc["DEN"], window_m=10.0)
        self.assertEqual(len(vp_b), len(fr["depth"]))
        self.assertTrue(np.isfinite(vp_b).all())
        self.assertLessEqual(float(np.std(vp_b)), float(np.std(sc["VP"])))

        sr = compute_synthetic_gather(fr, f0_hz=30.0, phase_deg=0.0, backus_window_m=10.0, max_angle=40.0, align_time=False)
        self.assertEqual(set(sr["gathers"].keys()), {"insitu", "brine", "oil", "gas"})
        self.assertEqual(sr["gathers"]["gas"].shape, (len(sr["t_ms"]), len(sr["angles"])))
        self.assertTrue(np.isfinite(sr["gathers"]["gas"]).all())
        self.assertGreater(sr["global_max"], 0.0)
        # Gas low velocity creates observable velocity push-down at base of reservoir
        self.assertGreater(sr["twt_markers"]["gas"][1], sr["twt_markers"]["brine"][1])


try:
    from PySide6.QtWidgets import QApplication
    _QT_AVAILABLE = True
except ImportError:
    _QT_AVAILABLE = False


@unittest.skipUnless(_QT_AVAILABLE, "Qt unavailable; use desktop interpreter")
class ReservoirAvoGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_workbench_all_four_tabs_render_and_integrate_with_result_view_and_panel(self):
        from overpressure.charts import FigureStyle
        from overpressure.rock_physics_panel import RockPhysicsPanel
        from overpressure.ui_style import polish_layouts
        from overpressure.well_rock_physics_view import WellRockPhysicsResultView

        result, _ = _make_synthetic_modeling_result()
        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "rp_run"
            res_dir.mkdir(parents=True, exist_ok=True)
            (res_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            owner = SimpleNamespace(
                project=SimpleNamespace(root=Path(tmp), resolve=lambda p: p, store=lambda p: str(p)),
                library=SimpleNamespace(
                    wells=[{
                        "name": "Well-AVO",
                        "curves": [],
                        "formations": [
                            {"name": "CapShale", "top_m": 2000.0, "base_m": 2070.0},
                            {"name": "MainSand", "top_m": 2070.0, "base_m": 2130.0},
                        ],
                    }],
                    refresh=lambda: None,
                ),
                rock_physics_changed=lambda *a, **k: None,
                well_rock_physics_finished=lambda *a, **k: None,
            )

            view = WellRockPhysicsResultView(res_dir, result=result, owner=owner)
            self.addCleanup(view.close)
            polish_layouts(view)
            self.assertTrue(hasattr(view, "reservoir_avo"))
            wb = view.reservoir_avo
            self.assertEqual(wb.tabs.count(), 4)
            self.assertEqual(wb.fluid_table.rowCount(), 4)
            self.assertEqual(wb.avo_table.rowCount(), 4)
            self.assertIsNotNone(wb.synth_result)

            # Switch modes across RPT, AVO, and Synthetic tabs
            wb.rpt_mode.setCurrentIndex(1)  # λρ vs μρ
            wb.rpt_scatter_mode.setCurrentIndex(3)  # formation coloring
            wb.avo_interface.setCurrentIndex(1)  # base interface
            wb.synth_display.setCurrentIndex(2)  # wiggle
            self.app.processEvents()

            # Unified in-place plot style update must work across all 4 canvases without crashing
            new_style = FigureStyle(font_family="DejaVu Sans", font_size=11.0, dpi=300)
            view._apply_style_inplace(new_style)
            self.assertEqual(wb.style.dpi, 300)

            # RockPhysicsPanel hosts '储层与 AVO 分析' before '模型工具箱'
            panel = RockPhysicsPanel(owner)
            self.addCleanup(panel.close)
            self.assertEqual(panel.workflow_tabs.count(), 3)
            self.assertEqual(panel.workflow_tabs.tabText(1), "储层与 AVO 分析")
            self.assertEqual(panel.workflow_tabs.tabText(2), "模型工具箱")
            panel.reservoir_avo.load_result(result, res_dir)
            self.assertIsNotNone(panel.reservoir_avo.fluid_result)
            self.assertIn("measured", panel.reservoir_avo.fluid_result)


if __name__ == "__main__":
    unittest.main()
