import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication,QMenu
from PySide6.QtCore import Qt
from overpressure.runtime import worker_python
from overpressure.well_seismic_dialog import WellSeismicDialog


class WellSeismicGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QApplication.instance() or QApplication([])
        cls.fixture=tempfile.TemporaryDirectory();cls.addClassCleanup(cls.fixture.cleanup)
        script='''
import json,shutil,sys
from pathlib import Path
from tests.test_well_overlays import WellOverlayTests
f=WellOverlayTests();f.setUp()
dest=Path(sys.argv[1]);old=str(f.folder)
for p in f.folder.iterdir():
    if p.is_file():shutil.copyfile(p,dest/p.name)
cfg=json.loads(json.dumps(f.config).replace(old.replace('\\\\','\\\\\\\\'),str(dest).replace('\\\\','\\\\\\\\')))
cfg['label']='Pressure';cfg['unit']='MPa'
(dest/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
f.doCleanups()
'''
        run=subprocess.run([worker_python(),'-c',script,cls.fixture.name],capture_output=True,encoding='utf-8',timeout=30)
        if run.returncode:raise RuntimeError(run.stderr)
        cls.config=json.loads((Path(cls.fixture.name)/'config.json').read_text(encoding='utf-8'))

    def setUp(self):
        from tests.test_gui_contracts import GuiContractTests
        GuiContractTests.setUp(self)
        self.window.library.receive(self.config['well_library'])
        self.window.library.wells[0]['time_depth_id']=self.config['well_library'][0]['time_depth_id']
        self.window.catalog.assets=self.config['well_assets']
        self.window.shell.time_depth_relations=self.config['time_depth_relations']
        self.window.shell.map_sources=lambda:[self.config]
        self.dialog=WellSeismicDialog(self.window.shell,'A');self.dialog.auto.setChecked(False)
        self.addCleanup(self.dialog.deleteLater);self.addCleanup(self.dialog.temporary.cleanup)
        self.addCleanup(lambda:self.dialog.cancel_work(quiet=True))

    def run_extract(self):
        self.dialog.start();limit=time.monotonic()+25
        while self.dialog.process is not None and time.monotonic()<limit:
            self.app.processEvents();time.sleep(.01)
        self.assertIsNone(self.dialog.process,'worker timed out')
        self.assertIsNotNone(self.dialog.result,self.dialog.status.text())

    def test_async_extract_axis_switch_mixed_tracks_save_and_reopen(self):
        d=self.dialog;d.show();self.run_extract()
        self.assertTrue(d.save.isEnabled());self.assertEqual(d.viewer.mode.currentIndex(),1)
        rows=d.viewer.setting_rows();rows[0]['track']=1;rows[1]['track']=1
        d.viewer.apply_plot_settings(rows);self.assertEqual(len(d.viewer.groups()),1)
        d.axis.setCurrentIndex(1);self.assertEqual(d.viewer.base_axes[0].get_ylabel(),'TWT (ms)')
        self.assertEqual(d.viewer.mode.currentIndex(),2);self.assertEqual(len(d.viewer.groups()),1)
        with patch('overpressure.well_seismic_dialog.QMessageBox.warning') as warning:
            d.save_result();warning.assert_not_called()
        saved=next(r for r in self.window.library.wells[0]['curves'] if r.get('method')=='well_seismic')
        self.assertTrue(Path(saved['path']).is_file())
        self.assertIn('well_seismic',Path(self.window.project.path).read_text(encoding='utf-8'))
        # Native close/reopen recreates clean state, rather than retaining a dead process.
        d.close();other=WellSeismicDialog(self.window.shell,'A');other.auto.setChecked(False)
        other.show();self.app.processEvents();self.assertIsNone(other.process)
        other.close();other.deleteLater()

    def test_parameter_change_disables_stale_export_and_cancel_stops_worker(self):
        self.run_extract();d=self.dialog;d.distance.setValue(30)
        self.assertIsNone(d.result);self.assertFalse(d.export.isEnabled());self.assertFalse(d.save.isEnabled())
        d.start();d.cancel_work();self.app.processEvents();self.assertIsNone(d.process);self.assertFalse(d.cancel.isEnabled())

    def test_right_click_entry_and_multiple_attributes_request(self):
        menu=QMenu();self.window.shell.build_context_menu(menu,dict(well='A'))
        self.assertIn('井震曲线对比…',[a.text() for a in menu.actions()])
        d=self.dialog;pair=d.table.cellWidget(0,3);pair.setCurrentIndex(pair.findData('Pp'))
        # Pair selection requires selecting the same well curve for the plot.
        d.curves.item(0).setCheckState(Qt.CheckState.Checked)
        request=d.request();self.assertEqual(request['sources'][0]['pair'],'Pp')
        self.assertEqual(request['sources'][0]['config']['well_library'][0]['time_depth_id'],d.relation.currentData())
        d.relation.setCurrentIndex(0)
        with self.assertRaisesRegex(ValueError,'时深关系'):d.request()

    def tearDown(self):self.app.processEvents()
