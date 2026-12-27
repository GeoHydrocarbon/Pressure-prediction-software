"""Regression tests for P2 improvements and UI layout fixes."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import yaml

from overpressure.autosave import clear_autosave, find_recovery_snapshot, write_autosave
from overpressure.config import Project


class AutosaveTests(unittest.TestCase):
    def test_write_recover_and_clear_autosave_snapshot(self):
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            proj_path = tmp / "demo.yaml"
            proj_path.write_text("schema_version: 1\nname: demo\n", encoding="utf-8")
            snap_dir = tmp / "autosave"

            cfg = {"schema_version": 1, "name": "demo", "custom_flag": "unsaved_work"}
            snap = write_autosave(proj_path, cfg, custom_dir=snap_dir)
            self.assertTrue(snap.is_file())

            recovered = find_recovery_snapshot(proj_path, custom_dir=snap_dir)
            self.assertIsNotNone(recovered)
            self.assertEqual(recovered["settings"]["custom_flag"], "unsaved_work")

            clear_autosave(proj_path, custom_dir=snap_dir)
            self.assertIsNone(find_recovery_snapshot(proj_path, custom_dir=snap_dir))


try:
    from PySide6.QtWidgets import QApplication
    _QT = True
except ImportError:
    _QT = False


@unittest.skipUnless(_QT, "Qt unavailable; use desktop interpreter")
class P2AndUiLayoutGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_unified_toolbar_and_fluid_property_inheritance_override(self):
        from types import SimpleNamespace
        from overpressure.plot_settings import UnifiedPlotToolbar
        from overpressure.reservoir_avo_view import ReservoirAvoWorkbench
        from tests.test_reservoir_avo import _make_synthetic_modeling_result

        result, _ = _make_synthetic_modeling_result()
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            settings = {"output_dir": "outputs"}
            owner = SimpleNamespace(
                project=Project(path=tmp / "project.yaml", settings=settings),
                settings=settings,
                library=SimpleNamespace(wells=[{"name": "Well-AVO", "curves": [], "formations": []}], refresh=lambda: None),
            )
            wb = ReservoirAvoWorkbench(owner=owner, result=result, standalone=False)
            self.addCleanup(wb.close)

            # All 4 tabs use UnifiedPlotToolbar without duplicate native Save/Customize icons
            for tb in (wb.fluid_toolbar, wb.rpt_toolbar, wb.avo_toolbar, wb.synth_toolbar):
                self.assertIsInstance(tb, UnifiedPlotToolbar)
                names = [a.text() for a in tb.actions()]
                self.assertIn("字体/样式…", names)
                self.assertIn("复制图", names)
                self.assertIn("导出…", names)

            # Fluid properties inherit from modeling scheme by default, show override badge when edited, and reset cleanly
            self.assertFalse(wb.fluid_props_overridden())
            self.assertIn("继承方案", wb.fluid_props_btn.text())
            wb.oil_den_spin.setValue(0.92)
            self.assertTrue(wb.fluid_props_overridden())
            self.assertIn("已覆盖", wb.fluid_props_btn.text())
            wb.reset_fluid_props_to_scheme()
            self.assertFalse(wb.fluid_props_overridden())
            self.assertIn("继承方案", wb.fluid_props_btn.text())

    def test_main_window_ui_layout_fixes_and_well_right_click_navigation(self):
        from overpressure.gui import MainWindow, configure_application

        configure_application(self.app)
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            # Build a clean blank project so we never touch workspace project.yaml
            blank = Path(__file__).resolve().parents[1] / "outputs" / "releases" / "v0.21.0" / "source" / "project.example.yaml"
            proj_file = tmp / "ui_test.yaml"
            if blank.is_file():
                proj_file.write_text(blank.read_text(encoding="utf-8"), encoding="utf-8")
            else:
                from overpressure.config import load_project
                cfg = load_project(Path(__file__).resolve().parents[1] / "project.yaml").settings
                proj_file.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")

            w = MainWindow(str(proj_file))
            self.addCleanup(w.close)
            w.resize(1360, 820)
            w.show()
            self.app.processEvents()

            # 1) Task log dock starts collapsed when idle and expands on demand
            self.assertFalse(w.log.isVisible())
            self.assertLessEqual(w.shell.task_dock.maximumHeight(), 80)
            w.shell.set_task_log_expanded(True)
            self.assertTrue(w.log.isVisible())
            w.shell.set_task_log_expanded(False)
            self.assertFalse(w.log.isVisible())

            # 2) 1D Basin Modeling dialog stays compact (no 650px blank vertical stretch)
            basin_dlg = w.shell.workspace.module_dialogs[9]
            self.assertLessEqual(basin_dlg.maximumHeight(), 200)

            # 3) Rock Physics mineral table uses readable non-crushed column widths
            minerals = w.rock_physics.workflow.minerals
            self.assertGreaterEqual(minerals.columnWidth(0), 75)
            self.assertGreaterEqual(minerals.columnWidth(1), 110)

            # 4) Well right-click navigation helper opens Rock Physics / AVO for target well
            w.library.wells.append({"name": "Well-Nav", "curves": [], "formations": []})
            w.library.refresh()
            w.shell.open_rock_physics_for_well("Well-Nav", tab="modeling")
            self.assertEqual(w.rock_physics.workflow.well.currentText(), "Well-Nav")
            self.assertIs(w.rock_physics.workflow_tabs.currentWidget(), w.rock_physics.workflow)
            w.shell.open_rock_physics_for_well("Well-Nav", tab="avo")
            self.assertIs(w.rock_physics.workflow_tabs.currentWidget(), w.rock_physics.reservoir_avo)

            # 5) WindowBoundsGuard allows user to drag a window partially off-screen without snapping back
            w.move(-180, 40)
            self.app.processEvents()
            self.assertLess(w.x(), -100)

            # 6) Single-clicking a well curve plots it AND right-click menu offers '绘制该曲线'
            from PySide6.QtWidgets import QMenu, QTreeWidgetItem
            from PySide6.QtCore import Qt
            from unittest.mock import patch
            fake_item = QTreeWidgetItem(["AC"])
            fake_item.setData(0, Qt.ItemDataRole.UserRole, {"well": "Well-Nav", "curve": "AC", "page": 0})
            menu = QMenu()
            w.shell.build_context_menu(menu, {"well": "Well-Nav", "curve": "AC", "page": 0}, fake_item)
            self.assertIn("绘制该曲线", [a.text() for a in menu.actions()])
            with patch.object(w.shell, "open_record") as mocked_open:
                w.shell.on_tree_item_clicked(fake_item, 0)
                mocked_open.assert_called_once()

    def test_window_bounds_guard_teardown_never_raises_slot_or_attr_error(self):
        import gc
        import sys
        from PySide6.QtCore import QEvent, Qt
        from PySide6.QtWidgets import QDialog
        from overpressure.ui_style import WindowBoundsGuard

        captured = []
        old_hook = sys.excepthook

        def _capture(exc_type, exc_val, exc_tb):
            captured.append((exc_type, str(exc_val)))

        sys.excepthook = _capture
        try:
            # 1) Repeatedly open, show, move, close (WA_DeleteOnClose + deleteLater), and GC
            #    WITHOUT ever calling screen_guard.detach() manually.
            for _ in range(8):
                dlg = QDialog()
                dlg.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
                dlg.screen_guard = WindowBoundsGuard(dlg)
                dlg.resize(420, 300)
                dlg.show()
                self.app.processEvents()
                dlg.move(-120, 50)
                self.app.processEvents()
                dlg.close()
                del dlg
                self.app.processEvents()
                gc.collect()
                self.app.processEvents()

            # 2) Simulate Shiboken clearing guard.__dict__ while C++ still dispatches events
            dlg2 = QDialog()
            guard = WindowBoundsGuard(dlg2)
            guard.__dict__.clear()
            self.assertFalse(guard.eventFilter(dlg2, QEvent(QEvent.Type.Show)))
            self.assertFalse(guard.eventFilter(dlg2, QEvent(QEvent.Type.Hide)))
            dlg2.close()
            dlg2.deleteLater()
            del dlg2
            self.app.processEvents()
            gc.collect()
            self.app.processEvents()
        finally:
            sys.excepthook = old_hook

        self.assertEqual(captured, [], f"Unexpected Qt teardown exceptions: {captured}")

    def test_window_bounds_guard_never_reparents_or_invalidates_qscreen_or_cycles(self):
        import gc
        import weakref
        import shiboken6
        from PySide6.QtCore import QCoreApplication, QEvent, QTimer
        from PySide6.QtWidgets import QDialog, QMainWindow
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from overpressure.plot_settings import install_hover_cursor
        from overpressure.ui_style import WindowBoundsGuard, cleanup_dialog

        scr = self.app.primaryScreen()
        self.assertIsNotNone(scr)
        self.assertTrue(shiboken6.isValid(scr))

        host = QMainWindow()
        host.screen_guard = WindowBoundsGuard(host)
        host.show()
        self.app.processEvents()

        try:
            for _ in range(10):
                dlg = QDialog(host)
                dlg.screen_guard = WindowBoundsGuard(dlg)
                dlg_ref = weakref.ref(dlg)
                QTimer.singleShot(5, dlg.accept)
                dlg.exec()
                cleanup_dialog(dlg)
                del dlg
                QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
                self.app.processEvents()
                gc.collect()
                self.app.processEvents()
                self.assertTrue(shiboken6.isValid(scr), "QScreen wrapper was invalidated by transient QDialog!")
                self.assertNotIn("parent", shiboken6.dump(scr), "QScreen wrapper was re-parented to a transient QDialog!")
                self.assertIsNone(dlg_ref(), "Modal QDialog leaked via strong reference cycle!")
            self.assertEqual(host.findChildren(QDialog), [])

            # Verify HoverDataCursor does not create a canvas <-> cursor cycle
            canvas = FigureCanvasQTAgg(Figure())
            cursor = install_hover_cursor(canvas)
            canvas_ref = weakref.ref(canvas)
            cursor.detach()
            del cursor, canvas
            self.app.processEvents()
            gc.collect()
            self.assertIsNone(canvas_ref())
        finally:
            host.screen_guard.detach()
            host.close()
            host.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()

    def test_basin_x_depth_edit_heat_flow_redraw_regression(self):
        import gc
        import shutil
        import time
        import shiboken6
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QDialog
        from overpressure.gui import MainWindow

        scr = self.app.primaryScreen()
        with tempfile.TemporaryDirectory() as tmp:
            proj = Path(tmp) / "project.yaml"
            shutil.copy2(Path(__file__).resolve().parents[1] / "project.yaml", proj)
            w = MainWindow(proj)
            w.show()
            self.app.processEvents()
            w.shell.workspace.show_page("basin_modeling")
            self.app.processEvents()
            bm = w.basin_modeling

            def _accept_modal(keyword, edit_fn=None):
                def _tick():
                    for d in self.app.topLevelWidgets():
                        if isinstance(d, QDialog) and d.isVisible() and keyword in d.windowTitle():
                            if edit_fn is not None:
                                edit_fn(d)
                            d.accept()
                            return
                    QTimer.singleShot(30, _tick)
                QTimer.singleShot(30, _tick)

            try:
                # 1) First X-Depth draw
                _accept_modal("Depth")
                bm.open_x_vs_depth_dialog()
                t0 = time.time()
                while time.time() - t0 < 45:
                    self.app.processEvents()
                    if bm.process is None and bm.last_run_dir is not None and len(w.shell.workspace.basin_custom_graphs) >= 1:
                        break
                    time.sleep(0.05)
                self.assertEqual(len(w.shell.workspace.basin_custom_graphs), 1)
                first_dir = bm.last_run_dir
                gc.collect()
                self.app.processEvents()

                # 2) Edit heat flow value via ThermalOptionsDialog
                _accept_modal("Thermal", lambda d: d.present_hf_spin.setValue(d.present_hf_spin.value() + 3.0))
                bm.open_heat_flow_dialog()
                gc.collect()
                self.app.processEvents()

                # 3) Second X-Depth draw after modifying heat flow
                _accept_modal("Depth")
                bm.open_x_vs_depth_dialog()
                t0 = time.time()
                while time.time() - t0 < 45:
                    self.app.processEvents()
                    if bm.process is None and bm.last_run_dir != first_dir and len(w.shell.workspace.basin_custom_graphs) >= 2:
                        break
                    time.sleep(0.05)
                self.assertEqual(len(w.shell.workspace.basin_custom_graphs), 2)
                self.assertNotEqual(bm.last_run_dir, first_dir)
                if scr is not None:
                    self.assertTrue(shiboken6.isValid(scr))
                    self.assertNotIn("parent", shiboken6.dump(scr))
            finally:
                bm.stop()
                w.close()
                self.app.processEvents()

    def test_native_faulthandler_log_included_in_diagnostic_bundle(self):
        import zipfile
        from overpressure.crash_handler import (
            disable_native_faulthandler,
            enable_native_faulthandler,
            export_diagnostic_bundle,
        )

        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp) / "logs"
            path = enable_native_faulthandler(log_dir=log_dir)
            try:
                self.assertIsNotNone(path)
                self.assertTrue(path.is_file())
                zip_path = export_diagnostic_bundle(Path(tmp) / "diag.zip", log_dir=log_dir)
                with zipfile.ZipFile(zip_path) as zf:
                    self.assertIn("logs/native_crash.log", zf.namelist())
            finally:
                disable_native_faulthandler()


if __name__ == "__main__":
    unittest.main()
