"""Unit, worker, CLI, and offscreen GUI tests for the independent 1D Basin Modeling module."""
from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import yaml

from overpressure import runtime
from overpressure.basin_modeling import (
    BASINMOD_LITHOLOGIES,
    BURNHAM_1989_TYPE_I,
    BURNHAM_1989_TYPE_II,
    BURNHAM_1989_TYPE_III,
    EasyRoModel,
    KerogenKinetics,
    mix_lithologies,
    sekiguchi_matrix_conductivity,
)
from overpressure.basin_modeling.kinetics import KINETIC_PRESETS
from overpressure.basin_modeling.service import (
    benchmark_test_well_payload,
    build_model_config,
    estimate_present_hf_from_bht,
    export_table_rows_to_file,
    import_table_rows_from_file,
    load_basin_excel,
    load_simulation_bundle,
    run_basin_job,
)
from overpressure.basin_modeling.solver import compute_rifting_heat_flow_history, run_1d_basin_model

ROOT = Path(__file__).resolve().parents[1]


class BasinModelingCoreTests(unittest.TestCase):
    def test_basinmod_eight_lithologies_and_sekiguchi_anchor(self):
        expected_k20 = {
            "Sandstone": 4.4,
            "Siltstone": 2.0,
            "Shale": 1.5,
            "Limestone": 2.9,
            "Dolomite": 4.8,
            "Evaporite": 5.4,
            "Kerogen": 0.3,
            "Igneous": 2.9,
        }
        self.assertEqual(set(BASINMOD_LITHOLOGIES.keys()), set(expected_k20.keys()))
        for name, k20 in expected_k20.items():
            self.assertAlmostEqual(BASINMOD_LITHOLOGIES[name].k_matrix_20, k20, places=6)
            # Sekiguchi (1984) must anchor exactly at 20 C
            self.assertAlmostEqual(float(sekiguchi_matrix_conductivity(k20, 20.0)), k20, places=6)

        # High-conductivity sandstone decreases with temperature; low-conductivity shale increases slightly toward 1.8418
        self.assertLess(float(sekiguchi_matrix_conductivity(4.4, 150.0)), 4.4)
        self.assertGreater(float(sekiguchi_matrix_conductivity(1.5, 150.0)), 1.5)

        mixed = mix_lithologies("TestMix", {"Sandstone": 50.0, "Shale": 50.0})
        self.assertAlmostEqual(mixed.k_matrix_20, float(np.sqrt(4.4 * 1.5)), places=5)
        self.assertGreater(mixed.beta_stress, 0.0)

        # Verify BasinMod 1D aligned defaults (phi0, exponential k, matrix density, zero-porosity evaporite/igneous)
        self.assertAlmostEqual(BASINMOD_LITHOLOGIES["Siltstone"].phi0, 0.55)
        self.assertAlmostEqual(BASINMOD_LITHOLOGIES["Limestone"].phi0, 0.60)
        self.assertAlmostEqual(BASINMOD_LITHOLOGIES["Limestone"].compaction_k, 0.22)
        self.assertAlmostEqual(BASINMOD_LITHOLOGIES["Dolomite"].phi0, 0.60)
        self.assertAlmostEqual(BASINMOD_LITHOLOGIES["Dolomite"].compaction_k, 0.22)
        self.assertEqual(BASINMOD_LITHOLOGIES["Evaporite"].phi0, 0.0)
        self.assertEqual(BASINMOD_LITHOLOGIES["Igneous"].phi0, 0.0)

        # Verify pure zero-porosity Evaporite & Igneous formations run safely without singular matrices
        p_zero = benchmark_test_well_payload()
        p_zero["events"] = [
            {"name": "TopShale", "event_type": "F", "begin_age_ma": 10.0, "top_depth_m": 0.0, "present_thick_m": 500.0, "eroded_thick_m": None, "lithology_mix": {"Shale": 100.0}},
            {"name": "PureSalt", "event_type": "F", "begin_age_ma": 20.0, "top_depth_m": 500.0, "present_thick_m": 300.0, "eroded_thick_m": None, "lithology_mix": {"Evaporite": 100.0}},
            {"name": "PureIgneous", "event_type": "F", "begin_age_ma": 30.0, "top_depth_m": 800.0, "present_thick_m": 400.0, "eroded_thick_m": None, "lithology_mix": {"Igneous": 100.0}},
        ]
        p_zero["source_rocks"] = []
        res_zero = run_1d_basin_model(build_model_config(p_zero)[0])
        self.assertTrue(np.all(np.isfinite(res_zero.present_temp_c)))
        self.assertTrue(np.all(np.isfinite(res_zero.present_pp_mpa)))
        self.assertAlmostEqual(float(np.max(res_zero.present_phi[res_zero.present_formation_idx == 1])), 0.0, places=9)
        self.assertAlmostEqual(float(np.max(res_zero.present_phi[res_zero.present_formation_idx == 2])), 0.0, places=9)

    def test_easy_ro_and_burnham_kinetics_monotonic(self):
        ro_model = EasyRoModel(2)
        ro0 = ro_model.ro()
        np.testing.assert_allclose(ro0, np.exp(-1.6), rtol=1e-6)
        ro1 = ro_model.step(np.array([20.0, 20.0]), np.array([120.0, 160.0]), dt_ma=10.0)
        self.assertTrue(np.all(ro1 > ro0))
        self.assertGreater(ro1[1], ro1[0])

        for preset in (BURNHAM_1989_TYPE_I, BURNHAM_1989_TYPE_II, BURNHAM_1989_TYPE_III):
            kin = KerogenKinetics(1, preset=preset)
            out = kin.step(
                t_start_c=np.array([90.0]),
                t_end_c=np.array([150.0]),
                dt_ma=5.0,
                toc_wt_pct=np.array([2.8]),
                hi_mg_g=np.array([preset.default_hi]),
                phi=np.array([0.15]),
                rho_matrix=np.array([2680.0]),
            )
            self.assertGreater(out["tr"][0], 0.0)
            self.assertLessEqual(out["tr"][0], 1.0)
            self.assertGreater(out["gen_mg_g_toc"][0], 0.0)
            self.assertGreater(out["oil_gen_mg_g_toc"][0], 0.0)
            self.assertGreater(out["gas_gen_mg_g_toc"][0], 0.0)
            self.assertGreater(out["oil_gen_rate_mg_g_toc_ma"][0], 0.0)
            self.assertGreater(out["gas_gen_rate_mg_g_toc_ma"][0], 0.0)
            self.assertGreater(out["hc_source_rate_s"][0], 0.0)

        # Verify high-temperature secondary oil-to-gas cracking triggers cleanly and increases gas & Q_hc
        kin_crack = KerogenKinetics(1, preset=BURNHAM_1989_TYPE_II)
        kin_nocrack = KerogenKinetics(1, preset=BURNHAM_1989_TYPE_II)
        args = dict(
            toc_wt_pct=np.array([3.0]),
            hi_mg_g=np.array([550.0]),
            phi=np.array([0.12]),
            rho_matrix=np.array([2680.0]),
            expulsion_sat_threshold=0.50,
        )
        kin_crack.step(np.array([90.0]), np.array([145.0]), dt_ma=5.0, enable_oil_cracking=True, **args)
        kin_nocrack.step(np.array([90.0]), np.array([145.0]), dt_ma=5.0, enable_oil_cracking=False, **args)
        out_c = kin_crack.step(np.array([145.0]), np.array([195.0]), dt_ma=8.0, enable_oil_cracking=True, **args)
        out_nc = kin_nocrack.step(np.array([145.0]), np.array([195.0]), dt_ma=8.0, enable_oil_cracking=False, **args)
        self.assertGreater(out_c["sec_gas_mg_g_toc"][0], 5.0)
        self.assertGreater(out_c["gas_gen_mg_g_toc"][0], out_nc["gas_gen_mg_g_toc"][0])
        self.assertLess(out_c["oil_gen_mg_g_toc"][0], out_nc["oil_gen_mg_g_toc"][0])
        self.assertGreater(out_c["hc_source_rate_s"][0], out_nc["hc_source_rate_s"][0])

    def test_benchmark_well_baseline_metrics_and_artifact_roundtrip(self):
        payload = benchmark_test_well_payload()
        with tempfile.TemporaryDirectory() as tmp:
            out_dir, summary = run_basin_job(payload, tmp, export_formats=("png", "svg"))
            # 1. Thickness error < 0.4 m
            self.assertLess(summary["max_thickness_error_m"], 0.4)
            # 2. Present bottom temperature ~ 124.2 C (with Sekiguchi & BasinMod-aligned lithology defaults)
            self.assertAlmostEqual(summary["thermal_summary"]["bottom_temp_c"], 124.21, delta=0.25)
            # 3. 9 measured Ro points RMSE ~ 0.095 %
            self.assertEqual(summary["ro_calibration"]["count"], 9)
            self.assertAlmostEqual(summary["ro_calibration"]["rmse"], 0.0946, delta=0.008)
            # 4. Es4scs present mid Ro ~ 0.733 %, TR ~ 24.8 %
            src = next(item for item in summary["source_rock_summary"] if item["formation"] == "Es4scs")
            self.assertAlmostEqual(src["present_ro_mid"], 0.733, delta=0.015)
            self.assertAlmostEqual(src["present_tr_pct"], 24.77, delta=0.8)
            # 5. Es4scs peak overpressure ~ 4.24 MPa @ 4.7 Ma
            op = next(item for item in summary["overpressure_summary"] if item["formation"] == "Es4scs")
            self.assertAlmostEqual(op["peak_overpressure_mpa"], 4.24, delta=0.2)
            self.assertAlmostEqual(op["peak_age_ma"], 4.7, delta=0.2)
            # 6. Output files exist
            for rel in (
                "summary.json",
                "present_profile.csv",
                "horizon_evolution.csv",
                "ro_calibration.csv",
                "simulation_data.npz",
            ):
                self.assertTrue((out_dir / rel).is_file(), rel)
            for fig_name in summary["files"]["figures"].values():
                self.assertTrue((out_dir / fig_name).is_file(), fig_name)
                self.assertTrue((out_dir / Path(fig_name).with_suffix(".svg")).is_file())
            # 7. Reload NPZ bundle
            reloaded_summary, reloaded_res, obs_z, obs_r, res_nosek = load_simulation_bundle(out_dir)
            self.assertEqual(reloaded_summary["well_name"], "基准测试井")
            self.assertEqual(len(obs_z), 9)
            self.assertIsNotNone(res_nosek)
            self.assertEqual(reloaded_res.formation_names, summary["formation_names"])

    def test_excel_importer_handles_standard_workbook(self):
        import openpyxl

        with tempfile.TemporaryDirectory() as tmp:
            xlsx = Path(tmp) / "well_input.xlsx"
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "沉积顶底深度"
            ws.append([None, "Formation", "Type", "Begin age", "Top Depth", "Present thick", "eroded thick"])
            ws.append(["注", "Qp", "F", 2.0, 0.0, 280.0, None])
            ws.append([None, "N2mE", "E", 4.7, None, None, -80.0])
            ws.append([None, "N2m", "F", 12.0, 280.0, 774.0, None])
            ws_ro = wb.create_sheet("Ro")
            ws_ro.append(["MD", "Ro", "TVD", "Ro"])
            ws_ro.append([3500.0, 0.62, 3369.44, 0.62])
            ws_ro.append([3600.0, 0.70, 3411.06, 0.70])
            ws_bht = wb.create_sheet("BHT")
            ws_bht.append(["TVD", "Temp"])
            ws_bht.append([1500.0, 58.5])
            ws_bht.append([3200.0, 108.2])
            wb.save(xlsx)

            imported = load_basin_excel(xlsx, existing_lithology_map={"Qp": {"Sandstone": 37.0, "Shale": 63.0}})
            self.assertEqual([e["name"] for e in imported["events"]], ["Qp", "N2mE", "N2m"])
            self.assertEqual(imported["events"][0]["lithology_mix"], {"Sandstone": 37.0, "Shale": 63.0})
            self.assertEqual(imported["events"][2]["lithology_mix"], {"Shale": 100.0})
            self.assertEqual(len(imported["observed_ro"]), 2)
            self.assertAlmostEqual(imported["observed_ro"][0]["tvd_m"], 3369.44, places=2)
            self.assertEqual(len(imported["observed_bht"]), 2)
            self.assertAlmostEqual(imported["observed_bht"][1]["temp_c"], 108.2, places=2)

    def test_worker_subprocess_protocol_and_no_qt_or_torch_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            request = {
                "config": benchmark_test_well_payload(),
                "output_dir": str(Path(tmp) / "outputs" / "basin_modeling"),
                "export_formats": ["png"],
            }
            # Verify worker whitelist in runtime
            with patch.object(runtime, "worker_python", return_value=sys.executable):
                exe, args = runtime.worker_command("overpressure.basin_modeling.worker")
            self.assertIn("overpressure.basin_modeling.worker", args)
            # Run worker with current interpreter
            proc = subprocess.run(
                [sys.executable, "-u", "-m", "overpressure.basin_modeling.worker"],
                input=json.dumps(request, ensure_ascii=False),
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=ROOT,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
            self.assertEqual(events[-1]["event"], "completed")
            self.assertTrue(Path(events[-1]["path"]).is_dir())
            self.assertLess(events[-1]["summary"]["max_thickness_error_m"], 0.4)

            # Verify worker module itself imports neither PySide6 nor torch
            chk = subprocess.run(
                [sys.executable, "-c", "import overpressure.basin_modeling.worker, sys; assert 'PySide6' not in sys.modules and 'torch' not in sys.modules"],
                capture_output=True,
                text=True,
                cwd=ROOT,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_cli_basin_run_subcommand(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = yaml.safe_load((ROOT / "project.yaml").read_text(encoding="utf-8"))
            cfg["output_dir"] = "outputs"
            proj = Path(tmp) / "project.yaml"
            proj.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "overpressure", "basin-run", "--project", str(proj), "--preset-test-well"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                cwd=ROOT,
                timeout=120,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            last_line = [line for line in proc.stdout.splitlines() if line.strip()][-1]
            payload = json.loads(last_line)
            self.assertEqual(payload["artifact"], "basin_modeling")
            self.assertTrue((Path(payload["path"]) / "summary.json").is_file())

    def test_four_thermal_models_eleven_kerogen_presets_bht_hf_and_table_io(self):
        # 1. Verify all 11 BasinMod/Tissot/Burnham kerogen presets
        self.assertGreaterEqual(len(KINETIC_PRESETS), 11)
        tr_by_name = {}
        for name, preset in KINETIC_PRESETS.items():
            kin = KerogenKinetics(1, preset=preset)
            out = kin.step(
                t_start_c=np.array([95.0]),
                t_end_c=np.array([135.0]),
                dt_ma=5.0,
                toc_wt_pct=np.array([2.5]),
                hi_mg_g=np.array([preset.default_hi]),
                phi=np.array([0.15]),
                rho_matrix=np.array([2680.0]),
            )
            self.assertGreater(out["tr"][0], 0.0, name)
            tr_by_name[name] = float(out["tr"][0])
        # High-sulfur Monterey Type II-S matures earlier than Type I Burnham '89
        self.assertGreater(tr_by_name["Type II-S (Tissot '87 Monterey)"], tr_by_name["Type I (Burnham '89)"])

        # 2. Verify all 4 thermal models (transient, steady_state, gradient, rifting)
        base = benchmark_test_well_payload()
        base["options"]["max_dt_ma"] = 1.0  # fast check for alternative modes
        for mode in ("steady_state", "gradient", "rifting"):
            p = deepcopy(base)
            p["options"]["thermal_model"] = mode
            p["options"]["gradient_c_per_100m"] = 3.1
            p["surface_temp_history"] = [{"age_ma": 0.0, "temp_c": 15.0}, {"age_ma": 50.0, "temp_c": 20.0}]
            cfg, _, _, _ = build_model_config(p)
            res = run_1d_basin_model(cfg)
            self.assertGreater(float(res.present_temp_c[-1]), 90.0, mode)
            self.assertGreater(float(res.present_ro[-1]), 0.4, mode)

        # McKenzie rifting curve (BasinMod 1-D default): anchored to present-day 0 Ma heat flow,
        # back-calculating pre-rift q0 = q(0)/F(0) and decaying post-rift toward q0.
        q_rift = compute_rifting_heat_flow_history(
            np.array([65.0, 50.0, 30.0, 15.0, 0.0]),
            [{"rift_start_ma": 65.0, "rift_end_ma": 50.0, "beta": 2.0, "present_hf_mw_m2": 42.15, "litho_thickness_km": 125.0}],
        )
        self.assertAlmostEqual(float(q_rift[-1]), 42.15, places=2)
        self.assertAlmostEqual(float(q_rift[0]), 26.79, delta=0.15)
        self.assertAlmostEqual(float(q_rift[1]), 53.58, delta=0.20)
        self.assertGreater(float(q_rift[1]), float(q_rift[2]))
        self.assertGreater(float(q_rift[2]), float(q_rift[3]))
        self.assertGreater(float(q_rift[3]), float(q_rift[4]))

        # Legacy unanchored mode (anchor_to_present=False) still respects pre-rift base_hf_mw_m2 directly
        q_rift_legacy = compute_rifting_heat_flow_history(
            np.array([60.0, 50.0, 32.0, 15.0, 0.0]),
            [{"rift_start_ma": 50.0, "rift_end_ma": 32.0, "beta": 1.6, "base_hf_mw_m2": 45.0, "litho_thickness_km": 125.0}],
            anchor_to_present=False,
        )
        self.assertAlmostEqual(float(q_rift_legacy[0]), 45.0, places=2)

        # Full benchmark well in Rifting mode (65->50 Ma, beta=2.0, present=42.15) matches
        # the transient run using BasinMod's exported heat-flow table to within ~1-2 C and 0.02% Ro.
        base_bm = benchmark_test_well_payload()
        cfg_tbm, _, _, _ = build_model_config(base_bm)
        res_tbm = run_1d_basin_model(cfg_tbm)

        rift_bm = benchmark_test_well_payload()
        rift_bm["options"]["thermal_model"] = "rifting"
        rift_bm["rifting_episodes"] = [
            {"rift_start_ma": 65.0, "rift_end_ma": 50.0, "beta": 2.0, "present_hf_mw_m2": 42.15, "litho_thickness_km": 125.0}
        ]
        cfg_rbm, _, _, _ = build_model_config(rift_bm)
        res_rbm = run_1d_basin_model(cfg_rbm)
        t_3000_r = float(np.interp(3000.0, res_rbm.present_depth_m, res_rbm.present_temp_c))
        t_3000_t = float(np.interp(3000.0, res_tbm.present_depth_m, res_tbm.present_temp_c))
        ro_3400_r = float(np.interp(3400.0, res_rbm.present_depth_m, res_rbm.present_ro))
        ro_3400_t = float(np.interp(3400.0, res_tbm.present_depth_m, res_tbm.present_ro))
        self.assertAlmostEqual(t_3000_r, t_3000_t, delta=2.0)
        self.assertAlmostEqual(float(res_rbm.present_temp_c[-1]), float(res_tbm.present_temp_c[-1]), delta=2.5)
        self.assertAlmostEqual(ro_3400_r, ro_3400_t, delta=0.03)

        # 3. Verify BHT -> present-day HF inversion
        bht_payload = benchmark_test_well_payload()
        bht_payload["observed_bht"] = [{"tvd_m": 1500.0, "temp_c": 61.5}, {"tvd_m": 3500.0, "temp_c": 119.0}]
        inv = estimate_present_hf_from_bht(bht_payload)
        self.assertTrue(30.0 <= inv["present_heat_flow_mw_m2"] <= 60.0)
        self.assertLess(inv["bht_rmse_c"], 5.0)

        # 4. Verify CSV & Excel table import/export helpers
        with tempfile.TemporaryDirectory() as tmp:
            for ext in ("csv", "xlsx"):
                out_f = Path(tmp) / f"io_test.{ext}"
                export_table_rows_to_file(out_f, ["TVD", "Ro"], [["3300", "0.62"], ["3450", "0.71"]])
                rows = import_table_rows_from_file(out_f)
                self.assertEqual(len(rows), 3)
                self.assertAlmostEqual(float(rows[2][1]), 0.71, places=3)

    def test_unified_maturity_colors_and_inplace_style(self):
        from types import SimpleNamespace
        from matplotlib.colors import to_hex
        from overpressure.basin_modeling.plotting import (
            MATURITY_RO_ALPHA,
            MATURITY_RO_COLORS,
            apply_figure_style,
            build_custom_burial_figure,
            build_x_vs_depth_figure,
            build_x_vs_time_figure,
        )

        # Verify original soft palette restored
        self.assertEqual(
            [c.lower() for c in MATURITY_RO_COLORS],
            ["#e8f4f8", "#b7e4c7", "#74c69d", "#ffd166", "#f4a261", "#e76f51"],
        )

        payload = benchmark_test_well_payload()
        payload["options"]["max_dt_ma"] = 1.0
        cfg, obs_z, obs_r, _ = build_model_config(payload)
        res = run_1d_basin_model(cfg)

        # 1. Burial History maturity fill uses exact MATURITY_RO_COLORS & right-side colorbar
        fig_bh = build_custom_burial_figure(res, {"show_maturity_windows": True, "contour_field": "ro"})
        bh_ax = fig_bh.axes[0]
        self.assertTrue(any(a.get_label() == "<colorbar>" for a in fig_bh.axes))
        bh_cmap_hex = None
        for coll in bh_ax.collections:
            if hasattr(coll, "cmap") and hasattr(coll.cmap, "colors") and len(coll.cmap.colors) == len(MATURITY_RO_COLORS):
                bh_cmap_hex = [to_hex(c).upper() for c in coll.cmap.colors]
                break
        self.assertEqual(bh_cmap_hex, [c.upper() for c in MATURITY_RO_COLORS])

        # 2. X vs. Depth (overlay & tracks) & X vs. Time (overlay & stacked) share ALL 6 colors, uniform alpha & colorbar
        expected_hex = [c.upper() for c in MATURITY_RO_COLORS]
        for fig_mat in (
            build_x_vs_depth_figure(
                res,
                {"variables": ["temp_c", "ro"], "overlay_curves": True, "ro_log_scale": True, "show_maturity_windows": True},
                obs_ro_tvd=obs_z,
                obs_ro_val=obs_r,
            ),
            build_x_vs_depth_figure(
                res,
                {"variables": ["temp_c", "ro"], "overlay_curves": False, "ro_log_scale": False, "show_maturity_windows": True},
                obs_ro_tvd=obs_z,
                obs_ro_val=obs_r,
            ),
            build_x_vs_time_figure(
                res,
                {"formation": "Es4scs", "variables": ["oil_gen_rate", "gas_gen_rate", "ro"], "overlay_curves": True, "show_maturity_windows": True},
            ),
            build_x_vs_time_figure(
                res,
                {"formation": "Es4scs", "variables": ["oil_gen_rate", "ro"], "overlay_curves": False, "show_maturity_windows": True},
            ),
        ):
            self.assertTrue(any(a.get_label() == "<colorbar>" for a in fig_mat.axes))
            band_patches = [p for ax in fig_mat.axes if ax.get_label() != "<colorbar>" for p in ax.patches]
            patch_hex = [to_hex(p.get_facecolor()).upper() for p in band_patches]
            for expected in expected_hex:
                self.assertIn(expected, patch_hex)
            for p in band_patches:
                if to_hex(p.get_facecolor()).upper() in expected_hex:
                    self.assertAlmostEqual(float(p.get_alpha()), MATURITY_RO_ALPHA, places=3)

        # Turning off maturity windows removes colorbar
        fig_no_mat = build_x_vs_time_figure(
            res,
            {"formation": "Es4scs", "variables": ["oil_gen_rate", "ro"], "overlay_curves": True, "show_maturity_windows": False},
        )
        self.assertFalse(any(a.get_label() == "<colorbar>" for a in fig_no_mat.axes))

        # 3. Verify colorbar height matches plot frame (shrink=1.0) & repeated apply_figure_style updates all typography in-place
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        fig_xd_check = build_x_vs_depth_figure(
            res,
            {"variables": ["temp_c", "ro"], "overlay_curves": True, "show_formation_grid": True},
            obs_ro_tvd=obs_z,
            obs_ro_val=obs_r,
        )
        for fig_cb in (fig_bh, fig_xd_check):
            FigureCanvasAgg(fig_cb).draw()
            main_ax = fig_cb.axes[0]
            cbar_ax = next(a for a in fig_cb.axes if a.get_label() == "<colorbar>")
            mb, cb = main_ax.get_position(), cbar_ax.get_position()
            self.assertAlmostEqual(cb.y0, mb.y0, places=2)
            self.assertAlmostEqual(cb.y1, mb.y1, places=2)
            self.assertAlmostEqual(cb.height, mb.height, places=2)

        bh_ax.set_xlim(42.0, 4.0)
        bh_ax.set_ylim(3200.0, 500.0)
        bh_fm_texts = [t for t in bh_ax.texts if getattr(t, "_basin_text_role", "") == "formation"]
        bh_cbar_ax = next(a for a in fig_bh.axes if a.get_label() == "<colorbar>")
        self.assertGreater(len(bh_fm_texts), 0)
        xd_fm_texts = [t for ax in fig_xd_check.axes for t in ax.texts if getattr(t, "_basin_text_role", "") == "formation"]
        xd_cbar_ax = next(a for a in fig_xd_check.axes if a.get_label() == "<colorbar>")
        self.assertGreater(len(xd_fm_texts), 0)
        for sz in (14.5, 18.0, 12.0, 16.5):
            st = SimpleNamespace(
                font_family="Microsoft YaHei",
                font_size=sz,
                axis_label_size=sz,
                tick_size=sz - 2.0,
                annotation_size=sz - 1.5,
                colorbar_label_size=sz - 0.5,
                colorbar_tick_size=sz - 2.5,
                legend_size=sz - 3.0,
                title_size=sz + 2.0,
                show_title=True,
                title=f"标题-{sz}",
                grid=True,
            )
            apply_figure_style(fig_bh, st)
            apply_figure_style(fig_xd_check, st)
            self.assertAlmostEqual(bh_ax.xaxis.label.get_fontsize(), sz, places=3)
            self.assertAlmostEqual(bh_fm_texts[0].get_fontsize(), sz - 1.5, places=3)
            self.assertAlmostEqual(xd_fm_texts[0].get_fontsize(), sz - 1.5, places=3)
            self.assertAlmostEqual(bh_cbar_ax.yaxis.label.get_fontsize(), sz - 0.5, places=3)
            self.assertAlmostEqual(xd_cbar_ax.yaxis.label.get_fontsize(), sz - 0.5, places=3)
            self.assertEqual(bh_ax.get_title(), f"标题-{sz}")
            self.assertEqual(bh_ax.get_xlim(), (42.0, 4.0))
            self.assertEqual(bh_ax.get_ylim(), (3200.0, 500.0))

    def test_three_mode_ro_bht_inversion_modes(self):
        from overpressure.basin_modeling.inversion import run_basin_inversion
        from overpressure.basin_modeling.plotting import build_inversion_comparison_figure

        # Build clean synthetic truth from benchmark well (fast dt=1.0)
        truth = benchmark_test_well_payload()
        truth["options"]["max_dt_ma"] = 1.0
        cfg_t, _, _, _ = build_model_config(truth)
        res_t = run_1d_basin_model(cfg_t)
        sample_depths = [1500.0, 2200.0, 2900.0, 3350.0, 3550.0]
        syn_ro = [{"tvd_m": z, "ro": round(float(np.interp(z, res_t.present_depth_m, res_t.present_ro)), 4)} for z in sample_depths]
        syn_bht = [{"tvd_m": z, "temp_c": round(float(np.interp(z, res_t.present_depth_m, res_t.present_temp_c)), 2)} for z in (1200.0, 2400.0, 3500.0)]

        # Mode 1: Fixed erosion -> invert paleo heat flow (scale_paleo)
        p1 = deepcopy(truth)
        p1["observed_ro"] = syn_ro
        for r in p1["heat_flow_history"]:
            if float(r["age_ma"]) > 0.15:
                r["heat_flow_mw_m2"] = round(float(r["heat_flow_mw_m2"]) * 1.35, 2)
        inv1 = run_basin_inversion(p1, {"mode": "paleo_hf", "hf_strategy": "scale_paleo", "scale_bounds": (0.5, 1.5)})
        self.assertLess(inv1["after_metrics"]["ro_rmse"], inv1["before_metrics"]["ro_rmse"] * 0.25)
        self.assertLess(inv1["after_metrics"]["ro_rmse"], 0.015)
        fig1 = build_inversion_comparison_figure(inv1)
        self.assertEqual(len(fig1.axes), 2)

        # Mode 1b: Rifting beta inversion
        p_rift = deepcopy(truth)
        p_rift["options"]["thermal_model"] = "rifting"
        p_rift["rifting_episodes"] = [
            {"rift_start_ma": 50.0, "rift_end_ma": 30.0, "beta": 2.1, "base_hf_mw_m2": 48.0, "litho_thickness_km": 125.0}
        ]
        cfg_r, _, _, _ = build_model_config(p_rift)
        res_r = run_1d_basin_model(cfg_r)
        p_rift["observed_ro"] = [{"tvd_m": z, "ro": round(float(np.interp(z, res_r.present_depth_m, res_r.present_ro)), 4)} for z in sample_depths]
        p_rift["rifting_episodes"][0]["beta"] = 1.25  # wrong initial guess
        inv_rift = run_basin_inversion(p_rift, {"mode": "paleo_hf", "hf_strategy": "rifting_beta", "beta_bounds": (1.05, 3.0)})
        self.assertLess(inv_rift["after_metrics"]["ro_rmse"], 0.015)
        self.assertAlmostEqual(inv_rift["updated_payload"]["rifting_episodes"][0]["beta"], 2.1, delta=0.12)

        # Mode 2: Fixed paleo HF -> invert erosion thickness
        erosion_names = [str(e["name"]) for e in truth["events"] if str(e.get("event_type", "F")).upper() == "E"]
        self.assertGreater(len(erosion_names), 0)
        target_ev_name = erosion_names[0]
        p2_truth = deepcopy(truth)
        for ev in p2_truth["events"]:
            if str(ev.get("name")) == target_ev_name:
                ev["eroded_thick_m"] = 950.0
        cfg_e, _, _, _ = build_model_config(p2_truth)
        res_e = run_1d_basin_model(cfg_e)
        p2 = deepcopy(p2_truth)
        p2["observed_ro"] = [{"tvd_m": z, "ro": round(float(np.interp(z, res_e.present_depth_m, res_e.present_ro)), 4)} for z in sample_depths]
        for ev in p2["events"]:
            if str(ev.get("name")) == target_ev_name:
                ev["eroded_thick_m"] = 150.0  # wrong initial guess
        inv2 = run_basin_inversion(
            p2,
            {"mode": "erosion", "erosion_event_names": [target_ev_name], "erosion_bounds": (0.0, 2000.0)},
        )
        recovered_erod = next(float(e["eroded_thick_m"]) for e in inv2["updated_payload"]["events"] if str(e.get("name")) == target_ev_name)
        self.assertAlmostEqual(recovered_erod, 950.0, delta=80.0)
        self.assertLess(inv2["after_metrics"]["ro_rmse"], 0.015)
        fig2 = build_inversion_comparison_figure(inv2)
        self.assertEqual(len(fig2.axes), 2)

        # Mode 3: Joint BHT + Ro inversion (perturbed both 0 Ma HF and paleo HF)
        p3 = deepcopy(truth)
        p3["observed_ro"] = syn_ro
        p3["observed_bht"] = syn_bht
        for r in p3["heat_flow_history"]:
            if float(r["age_ma"]) <= 0.15:
                r["heat_flow_mw_m2"] = round(float(r["heat_flow_mw_m2"]) + 10.0, 2)
            else:
                r["heat_flow_mw_m2"] = round(float(r["heat_flow_mw_m2"]) * 0.75, 2)
        inv3 = run_basin_inversion(
            p3,
            {"mode": "joint_bht_ro", "joint_secondary": "scale_paleo", "scale_bounds": (0.6, 1.8), "ro_metric": "log_rmse"},
        )
        self.assertLess(inv3["after_metrics"]["bht_rmse"], inv3["before_metrics"]["bht_rmse"] * 0.25)
        self.assertLess(inv3["after_metrics"]["ro_rmse"], inv3["before_metrics"]["ro_rmse"] * 0.30)
        fig3 = build_inversion_comparison_figure(inv3)
        self.assertEqual(len(fig3.axes), 3)


try:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from PySide6.QtTest import QTest
    from overpressure.gui import MainWindow, configure_application
    HAS_QT = True
except ImportError:
    HAS_QT = False


@unittest.skipUnless(HAS_QT, "Qt unavailable; run in Anaconda desktop environment")
class BasinModelingGuiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        configure_application(cls.app)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name).resolve()
        cfg = yaml.safe_load((ROOT / "project.yaml").read_text(encoding="utf-8"))
        cfg["algorithm"]["name"] = "mlp"
        cfg["physics"]["enabled"] = False
        cfg["data"].update(
            training_selection="well_library",
            development_wells=[],
            validation_wells=[],
            blind_wells=[],
            well_files=[],
            well_imports=[],
            features=["Depth", "AC", "DEN", "Ip"],
            target_curve="Pp",
        )
        cfg["project_data"] = dict(wells=[], well_assets=[], horizons=[], pressure_result="")
        cfg["seismic"].update(density_file="", impedance_file="")
        cfg["time_depth"] = dict(method="polynomial", coefficients=[0.0, 1000.0], time_unit="s", time_convention="twt", depth_unit="m", table_file="")
        cfg["workspace"] = {}
        cfg["traditional_prediction"] = {}
        cfg["rock_physics"] = {}
        cfg["basin_modeling"] = {}
        cfg["output_dir"] = "outputs"
        self.path = self.folder / "project.yaml"
        self.path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        self.window = MainWindow(self.path)
        self.addCleanup(self.window.close)
        self.window.geometry_timer.stop()
        self.window.show()
        self.app.processEvents()

    def wait(self, predicate, timeout_s: float = 90.0):
        end = time.monotonic() + timeout_s
        while not predicate() and time.monotonic() < end:
            self.app.processEvents()
            time.sleep(0.03)
        self.assertTrue(predicate(), self.window.basin_modeling.status.text())

    def test_basin_module_entry_worker_run_mdi_view_and_config_isolation(self):
        from PySide6.QtWidgets import QMenu, QTableWidgetSelectionRange
        from matplotlib.backends.backend_qtagg import NavigationToolbar2QT
        from overpressure.ui_style import AspectPreview
        from overpressure.basin_modeling.dialogs import DefaultParametersDialog, ModelPrinciplesDialog
        from overpressure.basin_modeling.editors import (
            KerogenPickerDialog,
            LithologyMixDialog,
            LithologyPickerDialog,
            RiftingHeatFlowDialog,
            SpreadsheetTable,
            StratigraphyDialog,
            ThermalOptionsDialog,
            TwoColumnCalibrationDialog,
        )
        from overpressure.basin_modeling.graph_dialogs import (
            BurialHistoryDialog,
            XvsDepthDialog,
            XvsTimeDialog,
        )
        from overpressure.basin_modeling.service import export_blank_excel_template, export_excel_workbook

        w = self.window
        panel = w.basin_modeling
        before_data = deepcopy(w.settings["data"])
        before_seismic = deepcopy(w.settings["seismic"])

        # Open via menu action (compact non-modal BasinMod 1-D bar at page 9)
        w.shell.module_actions["basin_modeling"].trigger()
        self.assertEqual(w.pages.currentIndex(), 9)
        dlg9 = w.shell.workspace.module_dialogs[9]
        self.assertTrue(dlg9.isVisible())
        self.assertFalse(dlg9.isModal())
        self.assertLessEqual(dlg9.height(), 220)

        # Verify exact 6 top menus & 11 shortcut buttons (including '标定反演') in order
        menu_titles = [act.text().split("(")[0] for act in panel.menubar.actions()]
        self.assertEqual(menu_titles, ["文件", "输入", "模型与默认参数", "绘图", "报告/导出", "帮助"])
        self.assertEqual(
            list(panel.tool_buttons.keys()),
            ["open", "save", "strat", "lith_mix", "heat_flow", "ro", "bht", "paleo_p", "calibrate", "stdbhist", "xvtime", "xvdepth"],
        )

        # Verify SpreadsheetTable multi-row/multi-column copy/paste/clear + Ctrl+Z/Y Undo/Redo
        sheet = SpreadsheetTable(2, 3)
        sheet.setHorizontalHeaderLabels(["A", "B", "C"])
        self.addCleanup(sheet.close)
        sheet.blockSignals(True)
        for r, vals in enumerate([("1", "2", "3"), ("4", "5", "6")]):
            for c, val in enumerate(vals):
                sheet.setItem(r, c, sheet.make_item(val, c))
        sheet.blockSignals(False)
        sheet.reset_undo_history()
        sheet.setRangeSelected(QTableWidgetSelectionRange(0, 0, 1, 1), True)
        tsv = sheet.copy_selection()
        self.assertEqual(tsv, "1\t2\n4\t5")
        sheet.clearSelection()
        sheet.setCurrentCell(1, 1)
        sheet.paste_selection("10\t20\n30\t40\n50\t60")
        self.assertEqual(sheet.rowCount(), 4)
        self.assertEqual(sheet.item(1, 1).text(), "10")
        self.assertEqual(sheet.item(3, 2).text(), "60")
        # Undo restores 2-row original state, Redo restores 4-row pasted state
        self.assertTrue(sheet.undo())
        self.assertEqual(sheet.rowCount(), 2)
        self.assertEqual(sheet.item(1, 1).text(), "5")
        self.assertTrue(sheet.redo())
        self.assertEqual(sheet.rowCount(), 4)
        self.assertEqual(sheet.item(3, 2).text(), "60")
        sheet.clearSelection()
        sheet.setRangeSelected(QTableWidgetSelectionRange(1, 1, 2, 2), True)
        sheet.clear_selection()
        self.assertEqual(sheet.item(1, 1).text(), "")
        self.assertEqual(sheet.item(2, 2).text(), "")
        self.assertTrue(sheet.undo())
        self.assertEqual(sheet.item(1, 1).text(), "10")

        # Verify BasinMod spreadsheet editor dialogs, Lith Mix 8 pure lithologies, pickers & Thermal Options
        cur_payload = panel.collect_well_payload()
        strat_dlg = StratigraphyDialog(cur_payload, parent=panel)
        self.addCleanup(strat_dlg.close)
        ev_out, src_out = strat_dlg.collect()
        self.assertEqual(len(ev_out), 12)
        self.assertEqual(len(src_out), 1)
        self.assertEqual(src_out[0]["formation"], "Es4scs")

        lith_dlg = LithologyMixDialog(cur_payload, parent=panel)
        self.addCleanup(lith_dlg.close)
        mix_map = lith_dlg.collect_mix_map()
        self.assertIn("Es4scs", mix_map)
        self.assertAlmostEqual(sum(mix_map["Es4scs"].values()), 100.0, places=2)
        for pure_lith in ("Sandstone", "Siltstone", "Shale", "Limestone", "Dolomite", "Evaporite", "Kerogen", "Igneous"):
            self.assertIn(pure_lith, mix_map)

        lith_picker = LithologyPickerDialog(mix_map, current_name="Es4scs", parent=panel)
        self.addCleanup(lith_picker.close)
        self.assertGreaterEqual(lith_picker.list_widget.count(), 18)

        ker_picker = KerogenPickerDialog(cur_payload["kinetic_presets"], current_name="Type II (Burnham '89)", parent=panel)
        self.addCleanup(ker_picker.close)
        self.assertGreaterEqual(ker_picker.list_widget.count(), 12)  # None + 11 presets

        th_dlg = ThermalOptionsDialog(cur_payload, parent=panel)
        self.addCleanup(th_dlg.close)
        self.assertEqual(th_dlg.model_combo.count(), 4)
        th_settings = th_dlg.collect_thermal_settings()
        self.assertEqual(th_settings["thermal_model"], "transient")
        self.assertGreaterEqual(len(th_settings["heat_flow_history"]), 2)
        self.assertAlmostEqual(th_settings["surface_temp_c"], 15.0, places=2)

        rift_dlg = RiftingHeatFlowDialog(th_settings["rifting_episodes"], parent=panel)
        self.addCleanup(rift_dlg.close)
        self.assertGreaterEqual(len(rift_dlg.collect_episodes()), 1)

        bht_dlg = TwoColumnCalibrationDialog("Measured BHT", ("TVD", "BHT"), [(1500.0, 58.0), (3500.0, 118.0)], positive_second=False, plot_kind="bht", parent=panel)
        self.addCleanup(bht_dlg.close)
        self.assertEqual(bht_dlg.collect_pairs(), [(1500.0, 58.0), (3500.0, 118.0)])

        # Edit well name and add BHT points, verify project switch guard when running
        panel.set_well_name("测试集成井")
        panel._current_payload["observed_bht"] = [{"tvd_m": 1500.0, "temp_c": 58.0}, {"tvd_m": 3500.0, "temp_c": 118.0}]
        with patch.object(panel, "process", object()), patch("overpressure.gui.QMessageBox.information") as info, patch("overpressure.gui.QFileDialog.getOpenFileName") as chooser:
            w.open_project()
            chooser.assert_not_called()
            info.assert_called_once()

        # Request StdBhist graph -> automatically runs background worker & opens custom MDI graph
        bh_dlg = BurialHistoryDialog(panel._formation_names(), parent=panel)
        self.addCleanup(bh_dlg.close)
        bh_opts = bh_dlg.options()
        with patch("overpressure.basin_modeling.panel.worker_command", return_value=(sys.executable, ["-u", "-m", "overpressure.basin_modeling.worker"])):
            panel.request_graph("burial", bh_opts)
            self.assertIsNotNone(panel.process)
            self.wait(lambda: panel.process is None and len(w.shell.workspace.basin_custom_graphs) == 1)

        # Second & third graph requests reuse cached simulation immediately (no new worker spawned)
        xvt_dlg = XvsTimeDialog(panel._formation_names(), "Es4scs", parent=panel)
        self.addCleanup(xvt_dlg.close)
        xvt_opts = xvt_dlg.options()
        self.assertTrue(xvt_opts["overlay_curves"])
        self.assertIn("oil_gen_rate", xvt_opts["variables"])
        self.assertIn("gas_gen_rate", xvt_opts["variables"])
        panel.request_graph("x_vs_time", xvt_opts)
        self.assertIsNone(panel.process)
        self.assertEqual(len(w.shell.workspace.basin_custom_graphs), 2)

        xvd_dlg = XvsDepthDialog(50.5, parent=panel)
        self.addCleanup(xvd_dlg.close)
        xvd_opts = xvd_dlg.options()
        self.assertTrue(xvd_opts["overlay_curves"])
        self.assertTrue(xvd_opts["ro_log_scale"])
        panel.request_graph("x_vs_depth", xvd_opts)
        self.assertIsNone(panel.process)
        self.assertEqual(len(w.shell.workspace.basin_custom_graphs), 3)

        # Verify custom typography/font style application on custom MDI graph
        from dataclasses import replace
        xvd_view = w.shell.workspace.basin_custom_graphs[2].widget()
        xvd_view.plot_style = replace(xvd_view.plot_style, axis_label_size=13.5, tick_size=11.0, title_size=15.0, title="自定义测试标题")
        xvd_view._style_customized = True
        xvd_view.redraw()
        self.assertAlmostEqual(xvd_view.current_figure.axes[0].xaxis.label.get_fontsize(), 13.5, places=1)
        self.assertEqual(xvd_view.current_figure._suptitle.get_text(), "自定义测试标题")

        # Verify custom MDI graph has native Matplotlib toolbar + AspectPreview drag-resize + figure & data export
        import openpyxl

        custom_view = w.shell.workspace.basin_custom_graphs[0].widget()
        self.assertIsNotNone(custom_view.current_figure)
        self.assertIsInstance(custom_view.toolbar, NavigationToolbar2QT)
        self.assertIsInstance(custom_view.aspect_preview, AspectPreview)
        custom_png = self.folder / "custom_burial.png"
        custom_view.export_figure(custom_png, dpi=100)
        self.assertTrue(custom_png.is_file() and custom_png.stat().st_size > 1000)

        # Export plotted data from Burial, XvTime, and XvDepth views (both .xlsx and .csv)
        for idx, stem in enumerate(("burial_data", "xvtime_data", "xvdepth_data")):
            gv = w.shell.workspace.basin_custom_graphs[idx].widget()
            out_xlsx = gv.export_data(self.folder / f"{stem}.xlsx")
            out_csv = gv.export_data(self.folder / f"{stem}.csv")
            self.assertTrue(out_xlsx.is_file() and out_xlsx.stat().st_size > 1000)
            self.assertTrue(out_csv.is_file() and out_csv.stat().st_size > 100)
            wb = openpyxl.load_workbook(out_xlsx, data_only=True)
            ws = wb.active
            self.assertGreater(ws.max_row, 5)
            if stem == "xvdepth_data":
                self.assertIn("实测Ro", wb.sheetnames)
                self.assertIn("实测BHT", wb.sheetnames)

        # Verify subset burial history masks isotherms & Ro strictly inside selected formations
        subset_opts = deepcopy(bh_opts)
        subset_opts["selected_formations"] = ["Es4scs", "Es4scx"]
        subset_opts["isotherm_interval_c"] = 10.0
        panel.request_graph("burial", subset_opts)
        self.assertEqual(len(w.shell.workspace.basin_custom_graphs), 4)
        subset_view = w.shell.workspace.basin_custom_graphs[3].widget()
        self.assertIsNotNone(subset_view.current_figure)
        subset_data_xlsx = subset_view.export_data(self.folder / "burial_subset.xlsx")
        wb_sub = openpyxl.load_workbook(subset_data_xlsx, data_only=True)
        sub_headers = [c.value for c in wb_sub.active[1]]
        self.assertIn("Es4scs_顶深(m)", sub_headers)
        self.assertNotIn("Qp_顶深(m)", sub_headers)

        # Verify default larger typography & repeated in-place font edits (no redraw, no crash, zoom & aspect preserved)
        import gc
        from overpressure.basin_modeling.widgets import BasinPlotStyleDialog

        bh_view = w.shell.workspace.basin_custom_graphs[0].widget()
        self.assertGreaterEqual(bh_view.plot_style.axis_label_size, 13.0)
        self.assertGreaterEqual(bh_view.plot_style.tick_size, 11.0)
        self.assertGreaterEqual(bh_view.plot_style.annotation_size, 11.0)
        self.assertGreaterEqual(bh_view.plot_style.colorbar_label_size, 12.0)
        self.assertGreaterEqual(bh_view.plot_style.colorbar_tick_size, 11.0)
        self.assertGreaterEqual(bh_view.plot_style.title_size, 14.5)

        orig_fig_id = id(bh_view.canvas.figure)
        bh_ax = bh_view.canvas.figure.axes[0]
        bh_fm_lbl = next(t for t in bh_ax.texts if getattr(t, "_basin_text_role", "") == "formation")
        bh_cbar_ax = next(a for a in bh_view.canvas.figure.axes if a.get_label() == "<colorbar>")
        bh_ax.set_xlim(45.0, 5.0)
        bh_view.aspect_preview.restore(1.18)
        dragged_ratio = bh_view.aspect_preview.ratio

        for step_idx, target_sz in enumerate((15.0, 17.5, 12.5, 19.0, 14.0)):
            dlg = BasinPlotStyleDialog(
                bh_view.plot_style,
                on_apply=bh_view.apply_plot_style_inplace,
                parent=bh_view,
            )
            dlg.sizes["axis_label_size"].setValue(target_sz)
            dlg.sizes["tick_size"].setValue(target_sz - 2.0)
            dlg.sizes["annotation_size"].setValue(target_sz - 1.5)
            dlg.sizes["colorbar_label_size"].setValue(target_sz - 0.5)
            dlg.sizes["colorbar_tick_size"].setValue(target_sz - 2.5)
            dlg.sizes["title_size"].setValue(target_sz + 2.0)
            if step_idx == 1:
                # Test live '应用' preview + '取消' rollback back to previous style (15.0)
                dlg._on_apply_clicked()
                self.assertAlmostEqual(bh_ax.xaxis.label.get_fontsize(), target_sz, places=3)
                self.assertAlmostEqual(bh_fm_lbl.get_fontsize(), target_sz - 1.5, places=3)
                self.assertAlmostEqual(bh_cbar_ax.yaxis.label.get_fontsize(), target_sz - 0.5, places=3)
                dlg._on_cancel()
                self.assertAlmostEqual(bh_ax.xaxis.label.get_fontsize(), 15.0, places=3)
                self.assertAlmostEqual(bh_fm_lbl.get_fontsize(), 13.5, places=3)
                self.assertAlmostEqual(bh_cbar_ax.yaxis.label.get_fontsize(), 14.5, places=3)
            else:
                dlg._on_apply_clicked()
                dlg._on_accept()
                self.assertIsNotNone(dlg.result_style)
                bh_view.apply_plot_style_inplace(dlg.result_style)
                self.assertAlmostEqual(bh_ax.xaxis.label.get_fontsize(), target_sz, places=3)
                self.assertAlmostEqual(bh_fm_lbl.get_fontsize(), target_sz - 1.5, places=3)
                self.assertAlmostEqual(bh_cbar_ax.yaxis.label.get_fontsize(), target_sz - 0.5, places=3)
            dlg.screen_guard.detach()
            dlg.deleteLater()
            del dlg
            self.app.processEvents()
            gc.collect()
            # Must NEVER rebuild figure, NEVER reset custom zoom, NEVER reset mouse-dragged aspect ratio
            self.assertEqual(id(bh_view.canvas.figure), orig_fig_id)
            self.assertEqual(bh_ax.get_xlim(), (45.0, 5.0))
            self.assertAlmostEqual(bh_view.aspect_preview.ratio, dragged_ratio, places=4)

        # Open full 4-chart result dashboard & verify native toolbar + AspectPreview + PNG/SVG/PDF export
        panel.open_full_result_dashboard()
        record = next(r for r in w.shell.results if r["artifact"] == "basin_modeling")
        run_dir = Path(record["path"])
        self.assertTrue((run_dir / "summary.json").is_file())
        self.assertIn("basin_modeling", str(run_dir))

        view = w.shell.workspace.basin_modeling_documents[str(run_dir.resolve())].widget()
        self.assertIsInstance(view.toolbar, NavigationToolbar2QT)
        self.assertIsInstance(view.aspect_preview, AspectPreview)
        self.assertGreaterEqual(view.plot_style.axis_label_size, 13.0)
        self.assertGreaterEqual(view.plot_style.tick_size, 11.0)
        view_fig_id = id(view.canvas.figure)
        for sz in (15.0, 17.0, 13.5):
            dlg = BasinPlotStyleDialog(view.plot_style, on_apply=view.apply_plot_style_inplace, parent=view)
            dlg.sizes["axis_label_size"].setValue(sz)
            dlg._on_accept()
            view.apply_plot_style_inplace(dlg.result_style)
            dlg.screen_guard.detach()
            dlg.deleteLater()
            self.app.processEvents()
            gc.collect()
            self.assertEqual(id(view.canvas.figure), view_fig_id)
            self.assertAlmostEqual(view.canvas.figure.axes[0].xaxis.label.get_fontsize(), sz, places=3)
        for idx in range(view.chart_combo.count()):
            view.chart_combo.setCurrentIndex(idx)
            self.app.processEvents()
            self.assertIsNotNone(view.current_figure)
        for ext in ("png", "svg", "pdf"):
            target = self.folder / f"export_test.{ext}"
            view.export_current_figure(target, dpi=100)
            self.assertTrue(target.is_file() and target.stat().st_size > 200)

        # Verify project.yaml isolation (basin_modeling persisted; data & seismic untouched)
        saved_cfg = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.assertEqual(saved_cfg["basin_modeling"]["active_well"], "测试集成井")
        self.assertIn("测试集成井", saved_cfg["basin_modeling"]["wells"])
        self.assertEqual(saved_cfg["data"], before_data)
        self.assertEqual(saved_cfg["seismic"], before_seismic)
        self.assertIn("basin_modeling", [r["artifact"] for r in saved_cfg["workspace"]["results"]])

        # Verify standalone basin well appears under top-level '1D盆地模拟' group in Project Tree
        w.shell.signature = None
        w.shell.refresh_tree()
        entries = w.shell.entries()
        self.assertIn("1D盆地模拟", entries)
        standalone_entry = next(rec for label, rec in entries["1D盆地模拟"] if label == "测试集成井")
        child_sections = [c[1]["basin_section"] for c in standalone_entry["children"]]
        self.assertEqual(child_sections, ["stratigraphy", "lith_mix", "thermal", "ro", "bht"])

        # Verify Excel report workbook & blank template export
        tpl = export_blank_excel_template(self.folder / "tpl.xlsx")
        self.assertTrue(tpl.is_file() and tpl.stat().st_size > 1000)
        wb_out = export_excel_workbook(run_dir, self.folder / "report.xlsx")
        self.assertTrue(wb_out.is_file() and wb_out.stat().st_size > 2000)

        # Verify DefaultParametersDialog (well-scope vs global-scope), ModelPrinciplesDialog & ThermalCalibrationInversionDialog
        from overpressure.basin_modeling.inversion_dialog import ThermalCalibrationInversionDialog

        cur = panel.collect_well_payload()
        inv_dlg = ThermalCalibrationInversionDialog(cur, initial_mode="paleo_hf", parent=panel)
        self.addCleanup(inv_dlg.close)
        inv_dlg.start_inversion()
        self.wait(lambda: inv_dlg.last_result is not None, timeout_s=120.0)
        self.assertTrue(inv_dlg.apply_btn.isEnabled())
        self.assertGreater(inv_dlg.param_table.rowCount(), 0)
        self.assertGreaterEqual(len(inv_dlg.canvas.figure.axes), 2)
        inv_dlg.close()

        dp_dlg = DefaultParametersDialog(
            cur["well_name"],
            cur["lithology_library"],
            cur["fluid_constants"],
            cur["kinetic_presets"],
            cur["options"],
            parent=panel,
        )
        self.addCleanup(dp_dlg.close)
        dp_dlg.lith_table.item(2, 4).setText("1.85")
        dp_dlg.guo_alpha_spin.setValue(0.88)
        dp_dlg.guo_beta_spin.setValue(0.45)
        dp_dlg.guo_expulsion_combo.setCurrentIndex(dp_dlg.guo_expulsion_combo.findData("compact_closure"))
        collected = dp_dlg.collect_result(cur["options"])
        self.assertAlmostEqual(collected["lithology_library"]["Shale"]["k_matrix_20"], 1.85, places=4)
        self.assertAlmostEqual(collected["options"]["guo_overpressure"]["oil_retention_alpha"], 0.88, places=4)
        self.assertAlmostEqual(collected["options"]["guo_overpressure"]["gas_retention_beta"], 0.45, places=4)
        self.assertEqual(collected["options"]["guo_overpressure"]["expulsion_mode"], "compact_closure")
        mp_dlg = ModelPrinciplesDialog(cur["lithology_library"], cur["fluid_constants"], cur["kinetic_presets"], parent=panel)
        self.addCleanup(mp_dlg.close)
        self.assertEqual(mp_dlg.nav.count(), 6)

        # Verify library well right-click context menu & child node mounting under '井'
        w.library.wells = [{"name": "N873", "curves": []}]
        w.shell.open_basin_for_well("N873", section="")
        w.shell.signature = None
        w.shell.refresh_tree()
        entries2 = w.shell.entries()
        well_rec = next(rec for lbl, rec in entries2["井"] if lbl == "N873")
        self.assertTrue(any(lbl == "1D盆地模拟" for lbl, _ in well_rec["children"]))
        self.assertFalse(any(lbl == "N873" for lbl, _ in entries2["1D盆地模拟"]))
        menu = QMenu()
        w.shell.build_context_menu(menu, {"well": "N873"})
        self.assertIn("1D盆地模拟…", [a.text() for a in menu.actions()])

        # Verify reopen from disk in a fresh MainWindow
        w.close()
        self.app.processEvents()
        w2 = MainWindow(self.path)
        self.addCleanup(w2.close)
        self.assertIn("测试集成井", w2.basin_modeling.wells)
        self.assertIn("N873", w2.basin_modeling.wells)
        reopened = w2.shell.workspace.open_basin_modeling(run_dir)
        self.assertEqual(reopened.summary["well_name"], "测试集成井")


class GuoOverpressureTests(unittest.TestCase):
    """Verification suite for Prof. Guo Xiaowen's oil-generation (Ch2) & gas-generation (Ch4) models."""

    def test_ch4_degenerates_identically_to_ch2_without_free_gas(self):
        from overpressure.basin_modeling.guo_overpressure import (
            guo_gas_overpressure_pre_expulsion,
            guo_oil_overpressure_pre_expulsion,
        )

        for alpha in (0.85, 0.95, 1.0):
            for ph in (0.0, 25.0, 40.0):
                mk = 2.35 * 0.0477
                hi = 763.0
                tr = 0.829
                mo = (hi * 1e-3) * tr * mk
                dp_oil = guo_oil_overpressure_pre_expulsion(
                    hi_mg_g=hi, tr=tr, mk_g_cm3=mk, phi_nc=0.10, ph_mpa=ph,
                    alpha=alpha, rho_k_g_cm3=1.20, rho_o_g_cm3=0.90,
                )
                dp_gas_zero = guo_gas_overpressure_pre_expulsion(
                    hi_mg_g=hi, tr=tr, mo_gen_g_cm3=mo, mg_gen_g_cm3=0.0, mk_g_cm3=mk,
                    phi_nc=0.10, ph_mpa=ph, temp_c=130.0, alpha=alpha, beta=1.0,
                    rho_k_g_cm3=1.20, rho_o_g_cm3=0.90,
                )
                self.assertAlmostEqual(dp_oil, dp_gas_zero, places=10)

    def test_ch2_oil_generation_sensitivity_and_post_expulsion_cases(self):
        from overpressure.basin_modeling.guo_overpressure import (
            guo_oil_overpressure_post_expulsion,
            guo_oil_overpressure_pre_expulsion,
            reciprocal_compaction_porosity,
        )

        phi = float(reciprocal_compaction_porosity(3900.0, phi0=0.62, k_per_km=2.4))
        mk = 2.35 * 0.05

        # Retention threshold alpha <= 1/D = 0.75 yields zero overpressure when Ph*Co = 0
        self.assertEqual(
            guo_oil_overpressure_pre_expulsion(
                800.0, 0.9, mk, phi, 0.0, alpha=0.75, use_ph_compression=False
            ),
            0.0,
        )
        # Monotonic increase with alpha, HI, and TOC
        dp_a85 = guo_oil_overpressure_pre_expulsion(800.0, 0.9, mk, phi, 0.0, alpha=0.85, use_ph_compression=False)
        dp_a100 = guo_oil_overpressure_pre_expulsion(800.0, 0.9, mk, phi, 0.0, alpha=1.0, use_ph_compression=False)
        self.assertGreater(dp_a100, dp_a85)
        self.assertGreater(dp_a85, 25.0)
        self.assertGreater(dp_a100, 70.0)

        # Post-expulsion: Case B (compact_closure) rebuilds higher overpressure than Case A (keep_porosity)
        dp_case_a = guo_oil_overpressure_post_expulsion(
            800.0, tr=0.90, tr_exp=0.50, mo_res_g_cm3=0.01, mk_g_cm3=mk, phi_nc=phi, ph_mpa=35.0,
            expulsion_case="keep_porosity", alpha=1.0,
        )
        dp_case_b = guo_oil_overpressure_post_expulsion(
            800.0, tr=0.90, tr_exp=0.50, mo_res_g_cm3=0.01, mk_g_cm3=mk, phi_nc=phi, ph_mpa=35.0,
            expulsion_case="compact_closure", alpha=1.0,
        )
        self.assertGreater(dp_case_b, dp_case_a)

    def test_ch4_gas_generation_thesis_benchmarks_and_standing_z(self):
        from overpressure.basin_modeling.guo_overpressure import (
            guo_gas_overpressure_pre_expulsion,
            reciprocal_compaction_porosity,
            standing_z_factor,
        )

        # Standing (1952) compressibility factor stays positive and physical across 15..350 C
        for temp_c in (15.0, 80.0, 150.0, 220.0, 350.0):
            z_val = standing_z_factor(60.0, temp_c + 273.15)
            self.assertGreater(z_val, 0.5)
            self.assertLess(z_val, 3.0)

        # Chapter 4 Section 4.2 benchmark at Z = 6000 m, grad = 31 C/km, Tsurf = 15 C, F = 0.8
        phi6 = float(reciprocal_compaction_porosity(6000.0, phi0=0.62, k_per_km=2.4))
        ph6 = 60.0
        temp6 = 15.0 + 31.0 * 6.0
        mk2 = 2.35 * 0.02
        mg_hi50 = 0.05 * 0.8 * mk2
        dp_b1 = guo_gas_overpressure_pre_expulsion(
            50.0, 0.8, 0.0, mg_hi50, mk2, phi6, ph6, temp6, beta=1.0,
        )
        dp_b02 = guo_gas_overpressure_pre_expulsion(
            50.0, 0.8, 0.0, mg_hi50, mk2, phi6, ph6, temp6, beta=0.2,
        )
        # Thesis: TOC=2%, HI=50, beta=1 -> ~60 MPa (PC ~2.0); beta=0.2 -> <15 MPa (PC <1.2)
        self.assertGreater(dp_b1, 50.0)
        self.assertLess(dp_b1, 80.0)
        self.assertGreater(dp_b02, 0.0)
        self.assertLess(dp_b02, 15.0)

    def test_integrated_1d_basin_solver_guo_oil_gas_episodic_and_plotting(self):
        from overpressure.basin_modeling.plotting import (
            build_custom_burial_figure,
            build_custom_graph_export_tables,
            build_x_vs_depth_figure,
            build_x_vs_time_figure,
        )
        from overpressure.basin_modeling.service import save_simulation_npz

        # 1. Baseline Type II Es4scs well
        p_base = benchmark_test_well_payload()
        cfg_base, obs_tvd, obs_ro, _ = build_model_config(p_base)
        res_base = run_1d_basin_model(cfg_base)
        trc_base = res_base.horizon_traces["Es4scs"]
        self.assertGreater(float(trc_base.overpressure_guo_mpa[-1]), 5.0)
        self.assertGreater(float(trc_base.pressure_coeff_guo[-1]), 1.15)
        # Non-source shallow formation Qp must stay at zero HC overpressure
        self.assertAlmostEqual(float(res_base.horizon_traces["Qp"].overpressure_guo_mpa[-1]), 0.0, places=6)

        # 2. Deep Type III well: compare closed vs episodic fracturing Case B (compact_closure)
        p_gas = benchmark_test_well_payload()
        p_gas["source_rocks"][0]["kinetic_name"] = "Type III (Burnham '89)"
        p_gas["source_rocks"][0]["toc_wt_pct"] = 2.0
        p_gas["source_rocks"][0]["hi_mg_g"] = 150.0
        for ev in p_gas["events"]:
            if ev["name"] == "Es3":
                ev["present_thick_m"] += 1800.0
        p_gas["options"]["guo_overpressure"]["expulsion_mode"] = "none"
        res_gas_closed = run_1d_basin_model(build_model_config(p_gas)[0])

        p_gas_ep = deepcopy(p_gas)
        p_gas_ep["options"]["guo_overpressure"]["expulsion_mode"] = "compact_closure"
        p_gas_ep["options"]["guo_overpressure"]["fracture_pressure_coeff"] = 2.0
        p_gas_ep["options"]["guo_overpressure"]["post_expulsion_dp_mpa"] = 0.0
        res_gas_ep = run_1d_basin_model(build_model_config(p_gas_ep)[0])

        op_closed = float(res_gas_closed.horizon_traces["Es4scs"].overpressure_guo_mpa[-1])
        op_ep_series = res_gas_ep.horizon_traces["Es4scs"].overpressure_guo_mpa
        self.assertGreater(op_closed, 80.0)
        # Episodic fracturing caps peak near fracture threshold and creates sawtooth drops
        self.assertLess(float(np.nanmax(op_ep_series)), op_closed * 0.6)
        self.assertLess(float(op_ep_series[-1]), float(np.nanmax(op_ep_series)))

        # 3. Verify plotting & export tables include Guo curves cleanly
        fig_b = build_custom_burial_figure(res_base, {"contour_field": "op_guo"})
        self.assertGreaterEqual(len(fig_b.axes), 1)
        fig_t = build_x_vs_time_figure(res_base, {"formation": "Es4scs", "variables": ["op_total", "op_guo", "pc_guo"]})
        self.assertGreaterEqual(len(fig_t.axes), 1)
        fig_d = build_x_vs_depth_figure(res_base, {"variables": ["op_total", "op_guo", "pp_guo", "pc_guo"]})
        self.assertGreaterEqual(len(fig_d.axes), 1)
        tbl_d = build_custom_graph_export_tables("x_vs_depth", {"variables": ["op_guo", "pc_guo"]}, res_base)
        self.assertIn("参数随深度剖面", tbl_d)
        self.assertGreater(len(tbl_d["参数随深度剖面"][1]), 5)

        # 4. Verify NPZ round-trip persistence AND backward compatibility with legacy NPZ lacking Guo keys
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_guo"
            run_dir.mkdir()
            (run_dir / "summary.json").write_text(
                json.dumps({"artifact": "basin_modeling", "status": "completed", "thickness_check": []}),
                encoding="utf-8",
            )
            npz_path = run_dir / "simulation_data.npz"
            save_simulation_npz(npz_path, res_base, obs_tvd, obs_ro)
            _, loaded, _, _, _ = load_simulation_bundle(run_dir)
            np.testing.assert_allclose(loaded.present_op_guo_mpa, res_base.present_op_guo_mpa, rtol=1e-6)
            np.testing.assert_allclose(
                loaded.horizon_traces["Es4scs"].overpressure_guo_mpa,
                res_base.horizon_traces["Es4scs"].overpressure_guo_mpa,
                rtol=1e-6,
            )

            # Strip all guo keys to simulate a pre-v0.22 legacy NPZ and verify clean fallback
            with np.load(npz_path, allow_pickle=True) as raw:
                legacy = {k: raw[k] for k in raw.files if "guo" not in k}
            np.savez_compressed(npz_path, **legacy)
            _, loaded_legacy, _, _, _ = load_simulation_bundle(run_dir)
            self.assertEqual(len(loaded_legacy.present_op_guo_mpa), len(loaded_legacy.present_depth_m))
            np.testing.assert_allclose(loaded_legacy.present_op_guo_mpa, 0.0)

    def test_tectonic_expulsion_constraints_unilateral_uplift_window_and_gui(self):
        from PySide6.QtWidgets import QApplication
        from overpressure.basin_modeling.editors import PaleoPressureDialog
        from overpressure.basin_modeling.plotting import (
            build_dashboard_2x2_figure,
            build_overpressure_history_figure,
            build_x_vs_time_figure,
        )

        # Build a deep Type III/II scenario based on benchmark well where Es4scs generates strong overpressure
        payload = benchmark_test_well_payload()
        payload["source_rocks"][0]["kinetic_name"] = "Type III (Burnham '89)"
        payload["source_rocks"][0]["toc_wt_pct"] = 2.0
        payload["source_rocks"][0]["hi_mg_g"] = 180.0
        for ev in payload["events"]:
            if ev["name"] == "Es3":
                ev["present_thick_m"] += 1800.0

        # Isolate tectonic expulsion testing from automatic hydraulic fracturing
        payload["options"]["guo_overpressure"]["expulsion_mode"] = "none"

        # 1) First run unconstrained to inspect exact pressures at key ages (10 Ma, 3.5 Ma during N2mE erosion)
        res_ref = run_1d_basin_model(build_model_config(payload)[0])
        trc_ref = res_ref.horizon_traces["Es4scs"]
        idx_10 = int(np.argmin(np.abs(trc_ref.ages_ma - 10.0)))
        idx_35 = int(np.argmin(np.abs(trc_ref.ages_ma - 3.5)))  # Inside N2mE erosion (4.7 -> 2.0 Ma)
        pp_ref_10 = float(trc_ref.pore_pressure_guo_mpa[idx_10])
        pp_ref_35 = float(trc_ref.pore_pressure_guo_mpa[idx_35])
        self.assertGreater(pp_ref_10, 80.0)

        # 2) Configure:
        #    (a) High target at 20 Ma (P_calc < 250 MPa) -> MUST NOT trigger ('not_reached')
        #    (b) Single-point tectonic release at 10 Ma -> drop to 65 MPa ('triggered')
        #    (c) Uplift-period tectonic release at 3.5 Ma (during N2mE erosion) with 'compact_closure'
        #        -> must auto-protect to 'keep_porosity'
        #    (d) Calibration-only point at 1.0 Ma -> 'calibration', never alters curve
        p_tec = deepcopy(payload)
        p_tec["paleo_pressure_points"] = [
            {
                "formation": "Es4scs",
                "age_ma": 20.0,
                "value": 250.0,
                "value_kind": "pp",
                "role": "tectonic_expulsion",
                "phase_strategy": "gas_first",
                "porosity_mode": "auto",
                "note": "偏高测试点（不应触发）",
            },
            {
                "formation": "Es4scs",
                "age_ma": 10.0,
                "value": 65.0,
                "value_kind": "pp",
                "role": "tectonic_expulsion",
                "phase_strategy": "gas_first",
                "porosity_mode": "auto",
                "note": "方解石脉1期构造排烃",
            },
            {
                "formation": "Es4scs",
                "age_ma": 3.5,
                "value": 58.0,
                "value_kind": "pp",
                "role": "tectonic_expulsion",
                "phase_strategy": "proportional",
                "porosity_mode": "compact_closure",
                "note": "抬升剥蚀期构造泄压",
            },
            {
                "formation": "Es4scs",
                "age_ma": 1.0,
                "value": 62.0,
                "value_kind": "pp",
                "role": "calibration",
                "note": "仅标定参考点",
            },
        ]
        res_tec = run_1d_basin_model(build_model_config(p_tec)[0])
        trc_tec = res_tec.horizon_traces["Es4scs"]
        diags = res_tec.paleo_pressure_diagnostics
        self.assertEqual(len(diags), 4)

        # Verify (a) unilateral rule: never artificially raises pressure
        self.assertEqual(diags[0]["status"], "not_reached")
        self.assertFalse(diags[0]["triggered"])
        self.assertLess(diags[0]["residual_mpa"], 0.0)

        # Verify (b) triggered single-point drop & expelled gas > 0 & dual-curve separation
        self.assertEqual(diags[1]["status"], "triggered")
        self.assertTrue(diags[1]["triggered"])
        self.assertEqual(diags[1]["trigger_count"], 1)
        self.assertAlmostEqual(diags[1]["post_pp_mpa"], 65.0, delta=0.5)
        self.assertGreater(diags[1]["expelled_gas_mg_g_toc"], 0.0)

        # Verify (c) uplift protection forced Case A ('keep_porosity') during N2mE erosion
        if diags[2]["triggered"]:
            self.assertEqual(diags[2]["porosity_mode"], "keep_porosity")

        # Verify (d) calibration point recorded cleanly
        self.assertEqual(diags[3]["status"], "calibration")
        self.assertFalse(diags[3]["triggered"])

        # Dual curves: unconstrained curve matches standalone run, constrained curve is lower
        np.testing.assert_allclose(trc_tec.overpressure_guo_unconstrained_mpa, trc_ref.overpressure_guo_mpa, rtol=1e-5)
        self.assertLess(float(trc_tec.overpressure_guo_mpa[-1]), float(trc_tec.overpressure_guo_unconstrained_mpa[-1]) - 20.0)

        # 3) Time-window tectonic expulsion [12.0 -> 8.0 Ma] caps pressure across multiple steps
        p_win = deepcopy(payload)
        p_win["paleo_pressure_points"] = [
            {
                "formation": "Es4scs",
                "age_ma": 12.0,
                "end_age_ma": 8.0,
                "value": 60.0,
                "value_kind": "pp",
                "role": "tectonic_expulsion",
                "phase_strategy": "gas_first",
                "porosity_mode": "auto",
                "note": "断裂持续开启期",
            }
        ]
        res_win = run_1d_basin_model(build_model_config(p_win)[0])
        win_diag = res_win.paleo_pressure_diagnostics[0]
        self.assertEqual(win_diag["status"], "triggered")
        self.assertGreaterEqual(win_diag["trigger_count"], 2)

        # 4) Verify plotting with dual curves & paleo markers (both layer & present-day depth tracking)
        fig_op = build_overpressure_history_figure(res_tec, ["Es4scs"])
        self.assertGreaterEqual(len(fig_op.axes), 2)
        fig_dash = build_dashboard_2x2_figure(res_tec, [], [], "Es4scs", ["Es4scs"])
        self.assertGreaterEqual(len(fig_dash.axes), 4)
        fig_xt = build_x_vs_time_figure(res_tec, {"formation": "Es4scs", "variables": ["pp_guo", "pp_guo_unc", "pc_guo"]})
        self.assertGreaterEqual(len(fig_xt.axes), 1)
        fig_xt_depth = build_x_vs_time_figure(
            res_tec,
            {"formation": "__SPECIFIED_DEPTH__", "specified_depth_m": 4950.0, "variables": ["pp_guo", "pp_guo_unc", "depth"]},
        )
        self.assertGreaterEqual(len(fig_xt_depth.axes), 1)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir, summary = run_basin_job(p_tec, Path(tmp), export_formats=("png",))
            self.assertEqual(len(summary["paleo_pressure_diagnostics"]), 4)
            self.assertTrue((run_dir / "paleo_pressure_diagnostics.csv").is_file())
            _, loaded_res, _, _, _ = load_simulation_bundle(run_dir)
            self.assertEqual(len(loaded_res.paleo_pressure_diagnostics), 4)
            np.testing.assert_allclose(
                loaded_res.horizon_traces["Es4scs"].overpressure_guo_unconstrained_mpa,
                trc_tec.overpressure_guo_unconstrained_mpa,
                rtol=1e-5,
            )

        # 5) Verify PaleoPressureDialog (with present-day depth auto-matching) & XvsTimeDialog depth radio
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        fm_depths = {"Es3": (2020.0, 2994.0), "Es4scs": (2994.0, 3386.0), "Es4scx": (3386.0, 3470.0)}
        dlg_empty = PaleoPressureDialog(
            "基准测试井",
            ["Es3", "Es4scs", "Es4scx"],
            [],
            source_formations=["Es4scs"],
            formation_ages={"Es3": 41.5, "Es4scs": 43.5, "Es4scx": 47.0},
            formation_depths=fm_depths,
        )
        # Default compact 6-column view hides cols 5..8
        self.assertFalse(dlg_empty.advanced_check.isChecked())
        for adv_c in (5, 6, 7, 8):
            self.assertTrue(dlg_empty.table.isColumnHidden(adv_c))
        dlg_empty.fill_sample_rows()
        self.assertEqual(dlg_empty.table.rowCount(), 2)
        # Typing a depth in Es3 (2500 m) auto-switches column 0 to Es3
        dlg_empty.table.item(1, 1).setText("2500")
        self.assertEqual(dlg_empty.table.cellWidget(1, 0).currentText(), "Es3")
        # Row 0 is tectonic_expulsion (advanced combos enabled), Row 1 is calibration (disabled)
        self.assertTrue(dlg_empty.table.cellWidget(0, 7).isEnabled())
        self.assertFalse(dlg_empty.table.cellWidget(1, 7).isEnabled())
        dlg_empty.advanced_check.setChecked(True)
        for adv_c in (5, 6, 7, 8):
            self.assertFalse(dlg_empty.table.isColumnHidden(adv_c))
        dlg_empty.close()
        dlg_empty.deleteLater()

        from overpressure.basin_modeling.graph_dialogs import XvsTimeDialog

        xvt = XvsTimeDialog(["Es3", "Es4scs", "Es4scx"], "Es4scs", formation_depths=fm_depths)
        self.assertFalse(xvt.spec_depth_spin.isEnabled())
        xvt.mode_depth_radio.setChecked(True)
        self.assertTrue(xvt.spec_depth_spin.isEnabled())
        xvt.spec_depth_spin.setValue(3250.0)
        self.assertIn("Es4scs", xvt.depth_match_label.text())
        self.assertEqual(xvt.options()["formation"], "__SPECIFIED_DEPTH__")
        self.assertAlmostEqual(xvt.options()["specified_depth_m"], 3250.0)
        xvt.close()
        xvt.deleteLater()

        dlg = PaleoPressureDialog("测试井", ["Es3", "Es4scs", "Es4scx"], p_tec["paleo_pressure_points"])
        collected = dlg.collect_points()
        self.assertEqual(len(collected), 4)
        self.assertEqual(collected[1]["role"], "tectonic_expulsion")
        self.assertAlmostEqual(collected[1]["value"], 65.0)
        dlg.close()
        dlg.deleteLater()
        app.processEvents()

    def test_default_hydraulic_fracturing_and_reclosing_pc_bounds(self):
        import os
        from PySide6.QtWidgets import QApplication
        from overpressure.basin_modeling.dialogs import DefaultParametersDialog
        from overpressure.basin_modeling.guo_overpressure import (
            GuoOverpressureParams,
            GuoOverpressureTracker,
        )
        from overpressure.basin_modeling.plotting import build_x_vs_time_figure

        # 1) Defaults: automatic hydraulic fracturing ON with PC_frac=2.0 -> PC_reclose=1.2
        defaults = GuoOverpressureParams()
        self.assertEqual(defaults.expulsion_mode, "keep_porosity")
        self.assertAlmostEqual(defaults.fracture_pressure_coeff, 2.0)
        self.assertEqual(defaults.reclosing_mode, "pressure_coeff")
        self.assertAlmostEqual(defaults.reclosing_pressure_coeff, 1.2)

        # 2) Legacy backward compatibility: explicit post_expulsion_dp_mpa > 0 without reclosing_mode -> fixed_dp
        legacy = GuoOverpressureParams.from_dict({"expulsion_mode": "keep_porosity", "post_expulsion_dp_mpa": 5.0})
        self.assertEqual(legacy.reclosing_mode, "fixed_dp")
        self.assertAlmostEqual(legacy.post_expulsion_dp_mpa, 5.0)

        # 3) Custom user thresholds (PC_frac=1.75 -> PC_reclose=1.25) in tracker
        custom = GuoOverpressureParams(
            mode="oil",
            expulsion_mode="keep_porosity",
            fracture_pressure_coeff=1.75,
            reclosing_mode="pressure_coeff",
            reclosing_pressure_coeff=1.25,
            kerogen_density_type1=1300.0,
        )
        tracker = GuoOverpressureTracker(n_cells=1, params=custom)
        triggered_pc = None
        for f_val in np.linspace(0.05, 0.90, 35):
            out = tracker.step(
                z_mid_m=np.array([3500.0]),
                phi_nc=np.array([0.09]),
                rho_matrix_kg_m3=np.array([2450.0]),
                p_hydro_mpa=np.array([34.5]),
                temp_c=np.array([120.0]),
                ro=np.array([0.8]),
                toc_wt_pct=np.array([5.0]),
                hi_mg_g=np.array([630.0]),
                tr=np.array([float(f_val)]),
                oil_gen_mg_g_toc=np.array([float(f_val) * 630.0]),
                gas_gen_mg_g_toc=np.array([0.0]),
                sec_gas_mg_g_toc=np.array([0.0]),
                kinetic_name="Type I (Burnham '89)",
                oil_fraction=0.90,
            )
            pc_now = float(out["pc"][0])
            self.assertLess(pc_now, 1.75 + 1e-6)
            if tracker.auto_fracture_expulsion_hits > 0 and triggered_pc is None:
                triggered_pc = pc_now
        self.assertIsNotNone(triggered_pc)
        self.assertAlmostEqual(triggered_pc, 1.25, places=2)

        # 4) End-to-end solver records guo_meta and X vs Time title reflects active model & thresholds
        p_run = benchmark_test_well_payload()
        p_run["options"]["guo_overpressure"]["fracture_pressure_coeff"] = 1.85
        p_run["options"]["guo_overpressure"]["reclosing_pressure_coeff"] = 1.25
        res = run_1d_basin_model(build_model_config(p_run)[0])
        self.assertEqual(res.guo_meta["expulsion_mode"], "keep_porosity")
        self.assertAlmostEqual(res.guo_meta["fracture_pressure_coeff"], 1.85)
        self.assertAlmostEqual(res.guo_meta["reclosing_pressure_coeff"], 1.25)
        fig = build_x_vs_time_figure(res, {"formation": "Es4scs", "variables": ["pp_guo", "pc_guo"]})
        title_txt = fig.axes[0].get_title()
        self.assertIn("1.85", title_txt)
        self.assertIn("1.25", title_txt)

        # 5) DefaultParametersDialog UI controls & boundary validation
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication.instance() or QApplication([])
        dlg = DefaultParametersDialog(
            "参数测试井",
            p_run["lithology_library"],
            p_run["fluid_constants"],
            p_run["kinetic_presets"],
            p_run["options"],
        )
        self.assertTrue(dlg.guo_frac_pc_spin.isEnabled())
        self.assertTrue(dlg.guo_reclosing_pc_spin.isEnabled())
        self.assertFalse(dlg.guo_post_dp_spin.isEnabled())
        # Invalid boundary (reclosing >= fracture) must raise ValueError
        dlg.guo_frac_pc_spin.setValue(1.50)
        dlg.guo_reclosing_pc_spin.setValue(1.60)
        with self.assertRaises(ValueError):
            dlg.collect_result(p_run["options"])
        # Valid custom boundary saves cleanly
        dlg.guo_frac_pc_spin.setValue(1.90)
        dlg.guo_reclosing_pc_spin.setValue(1.30)
        saved = dlg.collect_result(p_run["options"])
        gp_saved = saved["options"]["guo_overpressure"]
        self.assertAlmostEqual(gp_saved["fracture_pressure_coeff"], 1.90, places=4)
        self.assertAlmostEqual(gp_saved["reclosing_pressure_coeff"], 1.30, places=4)
        self.assertEqual(gp_saved["reclosing_mode"], "pressure_coeff")
        # Switching to fixed_dp toggles spinboxes properly
        dlg.guo_reclosing_mode_combo.setCurrentIndex(dlg.guo_reclosing_mode_combo.findData("fixed_dp"))
        self.assertFalse(dlg.guo_reclosing_pc_spin.isEnabled())
        self.assertTrue(dlg.guo_post_dp_spin.isEnabled())
        # Switching to none disables all threshold controls
        dlg.guo_expulsion_combo.setCurrentIndex(dlg.guo_expulsion_combo.findData("none"))
        self.assertFalse(dlg.guo_frac_pc_spin.isEnabled())
        self.assertFalse(dlg.guo_reclosing_pc_spin.isEnabled())
        self.assertFalse(dlg.guo_post_dp_spin.isEnabled())
        dlg.close()
        dlg.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    unittest.main()
