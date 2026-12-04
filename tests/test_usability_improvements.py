"""Regression tests for software usability improvements:
- Global >= 300 DPI export defaults
- GitHub Releases update checker & user preferences
- Global plot style presets, broadcast apply, high-DPI clipboard copy, hover data cursor
- Recent projects, project tree search, Excel/CSV block paste & undo
- 1D Basin Modeling <-> Project Well Library curve registration
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from matplotlib import rcParams
from matplotlib.figure import Figure

from overpressure.basin_modeling.service import (
    benchmark_test_well_payload,
    build_model_config,
    export_present_depth_curves_csv,
)
from overpressure.basin_modeling.solver import run_1d_basin_model
from overpressure.charts import FigureStyle
from overpressure.preferences import (
    add_recent_project,
    clear_recent_projects,
    load_preferences,
    save_preferences,
)
from overpressure.update_checker import (
    is_newer_version,
    parse_release_payload,
    parse_version,
    should_auto_check_updates,
)


class UsabilityCoreTests(unittest.TestCase):
    def test_global_default_dpi_is_at_least_300(self):
        self.assertGreaterEqual(FigureStyle().dpi, 300)
        self.assertGreaterEqual(float(rcParams["savefig.dpi"]), 300)

    def test_update_checker_semver_and_release_payload_parsing(self):
        self.assertEqual(parse_version("v0.21.0"), (0, 21, 0))
        self.assertEqual(parse_version("0.20.1-beta.1"), (0, 20, 1))
        self.assertTrue(is_newer_version("v0.21.0", "0.20.0"))
        self.assertTrue(is_newer_version("0.20.1", "0.20.0"))
        self.assertFalse(is_newer_version("v0.20.0", "0.20.0"))
        self.assertFalse(is_newer_version("v0.19.9", "0.20.0"))

        payload = {
            "tag_name": "v0.21.0",
            "name": "v0.21.0 Usability Release",
            "published_at": "2026-12-03T12:00:00Z",
            "html_url": "https://github.com/GeoHydrocarbon/Pressure-prediction-software/releases/tag/v0.21.0",
            "body": "### What's New\n- Global 300+ DPI exports",
            "assets": [
                {
                    "name": "overpressure-v0.21.0-source.zip",
                    "browser_download_url": "https://example.com/source.zip",
                    "size": 1024,
                },
                {
                    "name": "overpressure-v0.21.0-win64-cpu.zip",
                    "browser_download_url": "https://example.com/win64-cpu.zip",
                    "size": 360 * 1024 * 1024,
                },
            ],
        }
        info = parse_release_payload(payload)
        self.assertEqual(info.version, "0.21.0")
        self.assertEqual(info.published_at, "2026-12-03")
        self.assertEqual(info.asset_name, "overpressure-v0.21.0-win64-cpu.zip")
        self.assertEqual(info.download_url, "https://example.com/win64-cpu.zip")

    def test_preferences_recent_projects_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefs_file = Path(tmp) / "prefs.json"
            p1 = Path(tmp) / "a.yaml"
            p2 = Path(tmp) / "b.yaml"
            p1.write_text("name: a\n", encoding="utf-8")
            p2.write_text("name: b\n", encoding="utf-8")

            add_recent_project(p1, prefs_file)
            add_recent_project(p2, prefs_file)
            add_recent_project(p1, prefs_file)  # Re-opening moves p1 to top without duplication

            items = load_preferences(prefs_file)["recent_projects"]
            self.assertEqual(len(items), 2)
            self.assertEqual(Path(items[0]).resolve(), p1.resolve())
            self.assertEqual(Path(items[1]).resolve(), p2.resolve())

            clear_recent_projects(prefs_file)
            self.assertEqual(load_preferences(prefs_file)["recent_projects"], [])

    def test_basin_export_present_depth_curves_csv_for_well_library(self):
        cfg = build_model_config(benchmark_test_well_payload())[0]
        res = run_1d_basin_model(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path, refs = export_present_depth_curves_csv(res, "Well-Test-1", Path(tmp) / "basin_curves.csv")
            self.assertTrue(csv_path.is_file())
            df = pd.read_csv(csv_path, encoding="utf-8-sig")
            self.assertGreater(len(df), 5)
            self.assertIn("Pp_basin", df.columns)
            self.assertIn("Temp_basin", df.columns)
            self.assertIn("EasyRo_basin", df.columns)
            self.assertFalse(df["Depth"].round(6).duplicated().any())
            ref_names = {r["name"] for r in refs}
            self.assertIn("Pp_basin", ref_names)
            self.assertIn("Overpressure_basin", ref_names)
            self.assertIn("EasyRo_basin", ref_names)
            for ref in refs:
                self.assertEqual(ref["depth_unit"], "m")
                self.assertEqual(ref["well_value"], "Well-Test-1")


try:
    from PySide6.QtWidgets import QApplication
    _QT_AVAILABLE = True
except ImportError:
    _QT_AVAILABLE = False


@unittest.skipUnless(_QT_AVAILABLE, "Qt unavailable; use desktop interpreter")
class UsabilityGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_basin_default_dpi_and_hover_readout(self):
        from overpressure.basin_modeling.view import BasinModelingResultView
        from overpressure.basin_modeling.widgets import default_basin_figure_style, format_basin_burial_hover
        from overpressure.slice_panel import SlicePanel

        self.assertGreaterEqual(default_basin_figure_style().dpi, 300)
        sp = SlicePanel(lambda *a, **k: None)
        self.assertGreaterEqual(sp.image_dpi, 300)
        sp.deleteLater()

        view = BasinModelingResultView()
        self.assertGreaterEqual(view.plot_style.dpi, 300)
        view.deleteLater()

        cfg = build_model_config(benchmark_test_well_payload())[0]
        res = run_1d_basin_model(cfg)
        mid_z = float(np.median(res.present_depth_m))
        text = format_basin_burial_hover(res, 0.0, mid_z)
        self.assertIsNotNone(text)
        self.assertIn("地温", text)
        self.assertIn("Easy%Ro", text)
        self.app.processEvents()

    def test_style_presets_broadcast_clipboard_and_hover_cursor(self):
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from overpressure.plot_settings import (
            BUILTIN_STYLE_PRESETS,
            all_style_presets,
            apply_style_to_all_open_plots,
            copy_figure_to_clipboard,
            delete_custom_style_preset,
            install_hover_cursor,
            register_plot_style_target,
            save_custom_style_preset,
        )

        # All built-in presets enforce >= 300 DPI
        for name, st in BUILTIN_STYLE_PRESETS.items():
            self.assertGreaterEqual(st.dpi, 300, msg=f"Preset {name} must have DPI >= 300")

        with tempfile.TemporaryDirectory() as tmp:
            prefs = Path(tmp) / "prefs.json"
            custom = FigureStyle(font_family="Arial", axis_label_size=13.0, tick_size=11.0, title_size=15.0, dpi=450)
            save_custom_style_preset("MyTestPreset", custom, prefs_path=prefs)
            loaded = all_style_presets(prefs_path=prefs)
            self.assertIn("MyTestPreset", loaded)
            self.assertEqual(loaded["MyTestPreset"].dpi, 450)
            delete_custom_style_preset("MyTestPreset", prefs_path=prefs)
            self.assertNotIn("MyTestPreset", all_style_presets(prefs_path=prefs))

        # High-DPI clipboard copy preserves on-screen DPI & size and writes PNG + Image MIME data
        from unittest.mock import patch
        captured_meta = []
        fig = Figure(figsize=(6, 4), dpi=100)
        ax = fig.subplots()
        ax.imshow(np.array([[10.0, 20.0], [30.0, 40.0]]), extent=[0, 10, 0, 10])
        ax.set_xlabel("Crossline")
        ax.set_ylabel("Time (ms)")
        canvas = FigureCanvasQTAgg(fig)
        canvas.resize(600, 400)
        orig_clip = QApplication.clipboard()
        class _SpyClipboard:
            def setMimeData(self, mime):
                captured_meta.append((mime.hasImage(), mime.hasFormat("image/png"), int(mime.data("image/png").size())))
                if orig_clip is not None:
                    orig_clip.setMimeData(mime)
        with patch("overpressure.plot_settings.QApplication.clipboard", return_value=_SpyClipboard()):
            w_px, h_px, out_dpi = copy_figure_to_clipboard(canvas, FigureStyle(width_cm=15.0, height_cm=10.0, dpi=300))
        self.assertEqual(out_dpi, 300)
        self.assertGreater(w_px, 1500)
        self.assertGreater(h_px, 1000)
        self.assertAlmostEqual(fig.dpi, 100.0, places=1)
        self.assertEqual(len(captured_meta), 1)
        has_img, has_png, png_size = captured_meta[0]
        self.assertTrue(has_img)
        self.assertTrue(has_png)
        self.assertGreater(png_size, 1000)

        # Hover data cursor samples image value without redraw crash
        seen = []
        cursor = install_hover_cursor(canvas, status_callback=seen.append)
        cursor._on_move(SimpleNamespace(inaxes=ax, xdata=2.5, ydata=7.5))
        self.assertTrue(cursor.badge.isVisibleTo(canvas))
        self.assertIn("Crossline", cursor.badge.text())
        self.assertIn("值:", cursor.badge.text())
        self.assertTrue(len(seen) >= 1)
        cursor._on_leave()
        self.assertFalse(cursor.badge.isVisibleTo(canvas))

        # Broadcast style target
        received = []
        class _DummyPlot:
            def apply(self, st):
                received.append(st)
        dummy = _DummyPlot()
        register_plot_style_target(dummy, "apply")
        cnt = apply_style_to_all_open_plots(FigureStyle(font_family="Arial", title="ShouldBeStripped", dpi=350))
        self.assertGreaterEqual(cnt, 1)
        self.assertEqual(received[-1].font_family, "Arial")
        self.assertEqual(received[-1].title, "")
        self.assertEqual(received[-1].dpi, 350)

        canvas.deleteLater()
        self.app.processEvents()

    def test_spreadsheet_table_excel_and_csv_paste_and_undo(self):
        from overpressure.basin_modeling.editors import SpreadsheetTable

        tbl = SpreadsheetTable(1, 2)
        tbl.setItem(0, 0, tbl.make_item("1000", 0))
        tbl.setItem(0, 1, tbl.make_item("0.50", 1))
        tbl.reset_undo_history()
        tbl.setCurrentCell(0, 0)

        # Paste CSV comma & Chinese comma rows with auto row expansion
        pasted = tbl.paste_selection('"1200", 0.62\n1800，0.85\n2400\t1.15\n')
        self.assertEqual(pasted, 6)
        self.assertEqual(tbl.rowCount(), 3)
        self.assertEqual(tbl.item(0, 0).text(), "1200")
        self.assertEqual(tbl.item(1, 1).text(), "0.85")
        self.assertEqual(tbl.item(2, 0).text(), "2400")
        self.assertEqual(tbl.item(2, 1).text(), "1.15")

        # Undo must restore original 1-row state
        self.assertTrue(tbl.undo())
        self.assertEqual(tbl.rowCount(), 1)
        self.assertEqual(tbl.item(0, 0).text(), "1000")
        self.assertEqual(tbl.item(0, 1).text(), "0.50")
        tbl.deleteLater()
        self.app.processEvents()

    def test_update_dialog_skip_and_help_dialog_lifecycle(self):
        from overpressure.update_checker import HelpQuickstartDialog, ReleaseInfo, UpdateNotificationDialog

        with tempfile.TemporaryDirectory() as tmp:
            prefs_file = Path(tmp) / "prefs.json"
            info = ReleaseInfo(
                version="9.9.9",
                tag_name="v9.9.9",
                name="v9.9.9",
                body="Test notes",
                html_url="https://github.com/GeoHydrocarbon/Pressure-prediction-software/releases",
            )
            dlg = UpdateNotificationDialog(info, current_version="0.20.0", prefs_path=prefs_file)
            dlg._skip_version()
            self.assertEqual(load_preferences(prefs_file)["skipped_version"], "9.9.9")
            dlg.screen_guard.detach()
            dlg.deleteLater()

            help_dlg = HelpQuickstartDialog()
            help_dlg.screen_guard.detach()
            help_dlg.deleteLater()
        self.app.processEvents()

    def test_tree_search_filter_and_basin_library_registration(self):
        import yaml
        from overpressure.gui import MainWindow
        from overpressure.runtime import default_project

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

            # Register 1D basin curves into project WellLibrary
            cfg = build_model_config(benchmark_test_well_payload())[0]
            res = run_1d_basin_model(cfg)
            csv_path, refs = export_present_depth_curves_csv(res, "BasinLinkWell", Path(tmp) / "basin_link.csv")
            win.register_basin_curves_to_library("BasinLinkWell", refs, open_viewer=False)
            self.app.processEvents()

            well_names = [w["name"] for w in win.library.wells]
            self.assertIn("BasinLinkWell", well_names)

            # Tree search filters down to BasinLinkWell and restores cleanly when cleared
            win.shell.tree_search.setText("BasinLinkWell")
            self.app.processEvents()
            visible_tops = [
                win.shell.tree.topLevelItem(i).text(0)
                for i in range(win.shell.tree.topLevelItemCount())
                if not win.shell.tree.topLevelItem(i).isHidden()
            ]
            self.assertTrue(any("井" in t for t in visible_tops))

            win.shell.tree_search.setText("")
            self.app.processEvents()
            hidden_after_clear = [
                i for i in range(win.shell.tree.topLevelItemCount())
                if win.shell.tree.topLevelItem(i).isHidden()
            ]
            self.assertEqual(hidden_after_clear, [])

            win.close()
            win.deleteLater()
            self.app.processEvents()


if __name__ == "__main__":
    unittest.main()
