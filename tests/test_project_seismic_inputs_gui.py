from copy import deepcopy
from pathlib import Path
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import unittest
from unittest.mock import patch
from PySide6.QtWidgets import QApplication,QMessageBox
from overpressure.seismic_import import LEGACY,STANDARD
from overpressure.volume_reader import stamp


class ProjectSeismicGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        from tests.test_gui_contracts import GuiContractTests
        GuiContractTests.setUp(self);self.w=self.window;self.w.shell.timer.stop()
        self.paths=[self.w.project.path.parent/'density.sgy',self.w.project.path.parent/'impedance.sgy']
        self.entries=[]
        for path,headers in zip(self.paths,(LEGACY,STANDARD)):
            path.write_bytes(b'synthetic')
            preview=dict(passed=True,stamp=stamp(path),inline=[10,11],crossline=[20,21],traces=4,headers=deepcopy(headers))
            self.entries.append(dict(path=str(path),label=path.stem,unit='Amplitude',headers=deepcopy(headers),time_convention='twt',preflight=preview))
        self.w.shell.extra_volumes=self.entries;self.w.refresh_project_seismic_inputs()
        for kind,path in zip(('density','impedance'),self.paths):
            c=self.w.project_seismic_choices[kind];c.setCurrentIndex(c.findData(str(path)))
        entry=self.w.shell.remember_time_depth(dict(method='polynomial',coefficients=[0,1800],time_unit='s',time_convention='twt',depth_unit='m'))
        self.w.seismic_time_depth_choice.setCurrentIndex(self.w.seismic_time_depth_choice.findData(entry['id']))
    def units(self):self.w.den_unit.setCurrentText('kg/m3');self.w.ip_unit.setCurrentText('kg/m3*m/s')
    def test_project_objects_require_units_then_save_exact_bindings(self):
        self.assertEqual(self.w.den_unit.currentIndex(),-1)
        with self.assertRaisesRegex(ValueError,'源单位'):self.w.collect_settings('seismic')
        self.units();cfg=self.w.collect_settings('seismic')
        self.assertEqual(cfg['seismic']['density_file'],str(self.paths[0]));self.assertEqual(cfg['seismic']['input_headers']['impedance'],STANDARD)
        self.assertEqual(cfg['seismic']['header_fields'],LEGACY)
        self.assertTrue(self.w.save_settings('seismic'));self.w.shell.project_changed()
        self.assertEqual(self.w.project_seismic_choices['density'].currentData(),str(self.paths[0]))
        self.w.use_project_seismic_input('density');self.assertEqual(self.w.den_unit.currentText(),'kg/m3')
    def test_header_range_reuses_preflight_without_starting_worker(self):
        self.units()
        with patch('overpressure.gui.worker_command') as worker:self.w.refresh_seismic_geometry();worker.assert_not_called()
        self.assertIn('复用',self.w.data_geometry_label.text());self.assertIsNone(self.w.geometry_process)
    def test_changed_files_and_time_conventions_are_not_silently_reused(self):
        self.units();self.paths[0].write_bytes(b'changed content')
        with self.assertRaisesRegex(ValueError,'已改变'):self.w.collect_settings('seismic')
        self.entries[0]['preflight']['stamp']=stamp(self.paths[0]);self.entries[1]['time_convention']='owt'
        with self.assertRaisesRegex(ValueError,'不一致'):self.w.collect_settings('seismic')
    def test_remove_selected_object_clears_picker_and_path(self):
        self.units()
        with patch('overpressure.workstation.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes),patch('overpressure.workstation.QMessageBox.warning') as warning:
            self.w.shell.remove_reference(dict(seismic_source=True,path=str(self.paths[0])));warning.assert_not_called()
        self.assertFalse(self.w.den_path.text());self.assertFalse(self.w.project_seismic_choices['density'].currentData());self.assertTrue(self.paths[0].exists())
    def tearDown(self):self.app.processEvents()
