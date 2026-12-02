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
            # 2. Present bottom temperature ~ 122.31 C (with Sekiguchi)
            self.assertAlmostEqual(summary["thermal_summary"]["bottom_temp_c"], 122.31, delta=0.15)
            # 3. 9 measured Ro points RMSE ~ 0.0747 %
            self.assertEqual(summary["ro_calibration"]["count"], 9)
            self.assertAlmostEqual(summary["ro_calibration"]["rmse"], 0.0747, delta=0.005)
            # 4. Es4scs present mid Ro ~ 0.718 %, TR ~ 18.72 %
            src = next(item for item in summary["source_rock_summary"] if item["formation"] == "Es4scs")
            self.assertAlmostEqual(src["present_ro_mid"], 0.718, delta=0.01)
            self.assertAlmostEqual(src["present_tr_pct"], 18.72, delta=0.5)
            # 5. Es4scs peak overpressure ~ 4.56 MPa @ 4.7 Ma
            op = next(item for item in summary["overpressure_summary"] if item["formation"] == "Es4scs")
            self.assertAlmostEqual(op["peak_overpressure_mpa"], 4.56, delta=0.1)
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

        # McKenzie rifting curve peaks at rift_end and decays toward q0
        q_rift = compute_rifting_heat_flow_history(
            np.array([60.0, 50.0, 32.0, 15.0, 0.0]),
            [{"rift_start_ma": 50.0, "rift_end_ma": 32.0, "beta": 1.6, "base_hf_mw_m2": 45.0, "litho_thickness_km": 125.0}],
        )
        self.assertAlmostEqual(float(q_rift[0]), 45.0, places=2)
        self.assertGreater(float(q_rift[2]), float(q_rift[3]))
        self.assertGreater(float(q_rift[3]), float(q_rift[4]))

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

    def wait(self, predicate, timeout_s: float = 45.0):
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
            ["open", "save", "strat", "lith_mix", "heat_flow", "ro", "bht", "calibrate", "stdbhist", "xvtime", "xvdepth"],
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
        self.wait(lambda: inv_dlg.last_result is not None, timeout_s=45.0)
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
        collected = dp_dlg.collect_result(cur["options"])
        self.assertAlmostEqual(collected["lithology_library"]["Shale"]["k_matrix_20"], 1.85, places=4)
        mp_dlg = ModelPrinciplesDialog(cur["lithology_library"], cur["fluid_constants"], cur["kinetic_presets"], parent=panel)
        self.addCleanup(mp_dlg.close)
        self.assertEqual(mp_dlg.nav.count(), 5)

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


if __name__ == "__main__":
    unittest.main()
