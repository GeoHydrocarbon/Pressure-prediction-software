from copy import deepcopy
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
import unittest
from unittest.mock import patch
import yaml
import pandas as pd
from PySide6.QtWidgets import QApplication,QMenu,QMessageBox
from overpressure.time_depth import TimeDepth
from overpressure.config import Project


class ProjectObjectsGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.app=QApplication.instance() or QApplication([])
    def setUp(self):
        from tests.test_gui_contracts import GuiContractTests
        GuiContractTests.setUp(self);self.w=self.window;self.shell=self.w.shell;self.shell.timer.stop()
        self.folder=self.w.project.path.parent
    def relation(self,coefficients=(0.,1800.)):
        return self.shell.remember_time_depth(dict(method='polynomial',coefficients=list(coefficients),time_unit='s',time_convention='twt',depth_unit='m'))
    def remove(self,record):
        with patch('overpressure.workstation.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes),patch('overpressure.workstation.QMessageBox.warning') as warning:
            self.shell.remove_reference(record)
            warning.assert_not_called()
    def test_prediction_requires_explicit_choice_and_uses_selected_config(self):
        self.w.den_path.setText('density.sgy');self.w.ip_path.setText('impedance.sgy')
        entry=self.relation();self.w.coefficients.setText('0, 1000')
        with self.assertRaisesRegex(ValueError,'明确选择'):self.w.collect_settings('seismic')
        self.w.seismic_time_depth_choice.setCurrentIndex(self.w.seismic_time_depth_choice.findData(entry['id']))
        cfg=self.w.collect_settings('seismic');self.assertEqual(cfg['time_depth']['coefficients'],[0.,1800.])
        self.assertEqual(cfg['seismic']['time_depth_id'],entry['id']);self.assertIn('1800',self.w.seismic_time_depth_summary.text())
        self.w.coefficients.setText('unfinished unrelated edit')
        self.assertEqual(self.w.collect_settings('seismic')['time_depth']['coefficients'],[0.,1800.])
        self.assertTrue(self.w.save_settings('seismic'));self.shell.project_changed()
        self.assertEqual(self.w.seismic_time_depth_choice.currentData(),entry['id'])
        self.shell.open_saved_time_depth(entry['id']);self.shell.time_depth_dialog.hide()
        self.assertEqual(self.w.seismic_time_depth_choice.currentData(),entry['id'])
        self.w.coefficients.setText('0, 1900');self.assertFalse(self.w.seismic_time_depth_choice.currentData())
        self.w.seismic_time_depth_choice.setCurrentIndex(self.w.seismic_time_depth_choice.findData(entry['id']))
        self.w.seismic_convention.setCurrentText('owt')
        with self.assertRaisesRegex(ValueError,'不一致'):self.w.collect_settings('seismic')
    def test_table_selection_and_deletion_clears_links_and_does_not_reappear(self):
        self.w.den_path.setText('density.sgy');self.w.ip_path.setText('impedance.sgy')
        table=self.folder/'td.csv';pd.DataFrame(dict(time=[0.,2.],depth=[0.,4000.])).to_csv(table,index=False)
        entry=self.shell.remember_time_depth(dict(method='table',table_file=str(table),time_unit='s',time_convention='twt',depth_unit='m'))
        self.shell.open_saved_time_depth(entry['id']);self.shell.time_depth_dialog.hide()
        self.w.library.wells=[dict(name='A',curves=[],time_depth_id=entry['id'])]
        self.w.seismic_time_depth_choice.setCurrentIndex(self.w.seismic_time_depth_choice.findData(entry['id']))
        self.assertEqual(self.w.collect_settings('seismic')['time_depth']['table_file'],str(table))
        self.remove(dict(relation_id=entry['id'],time_depth=True))
        self.assertTrue(table.is_file());self.assertNotIn('time_depth_id',self.w.library.wells[0])
        self.assertFalse(self.w.seismic_time_depth_choice.currentData());self.assertEqual(self.w.coefficients.text(),'');self.assertEqual(self.w.td_file.text(),'')
        self.assertTrue(self.w.save_settings());self.shell.project_changed()
        self.assertNotIn(entry['id'],[e['id'] for e in self.shell.time_depth_relations])
        with self.assertRaisesRegex(ValueError,'尚未设置'):TimeDepth(self.w.project)
    def test_model_and_result_removal_is_persistent_and_preserves_files(self):
        model=self.folder/'model';model.mkdir();(model/'weights.pt').write_bytes(b'synthetic model')
        result=self.folder/'pressure';result.mkdir();historical=result/'result.json';historical.write_text('{"time_depth":{"coefficients":[0,999]}}')
        self.shell.results=[dict(path=str(model),artifact='final_model'),dict(path=str(result),artifact='seismic_volume')]
        self.w.bundle_path.setText(str(model));self.w.seismic_bundle.setText(str(model));self.w.pressure_result.setText(str(result))
        self.remove(dict(model=True,path=str(model)))
        self.assertEqual(self.shell.model_paths(),[]);self.assertTrue((model/'weights.pt').is_file())
        self.remove(dict(result='seismic_volume',path=str(result)))
        self.assertFalse(self.w.pressure_result.text());self.assertEqual(historical.read_text(),'{"time_depth":{"coefficients":[0,999]}}')
        cfg=yaml.safe_load(self.w.project.path.read_text(encoding='utf-8'));self.assertEqual(cfg['workspace']['results'],[])
    def test_curve_and_well_removal_keep_raw_data_and_unlink_child_safely(self):
        path=self.folder/'well.csv';pd.DataFrame(dict(Depth=[100,101],Pp=[1,2])).to_csv(path,index=False)
        from overpressure.well_library import inspect_curve_file
        self.w.library.receive(inspect_curve_file(path,forced_well='A'))
        entry=self.relation();self.w.library.wells[0]['time_depth_id']=entry['id']
        self.remove(dict(well='A',well_time_depth=True))
        self.assertEqual(len(self.w.library.wells),1);self.assertNotIn('time_depth_id',self.w.library.wells[0])
        self.remove(dict(well='A',curve='Pp',path=str(path)))
        self.assertEqual([c['name'] for c in self.w.library.wells[0]['curves']],['Depth'])
        self.remove(dict(well='A'));self.assertEqual(self.w.library.wells,[]);self.assertTrue(path.is_file())
    def test_cancel_and_disk_failure_leave_project_and_widgets_unchanged(self):
        entry=self.relation();before=self.w.project.path.read_bytes()
        with patch('overpressure.workstation.QMessageBox.question',return_value=QMessageBox.StandardButton.No):self.shell.remove_reference(dict(relation_id=entry['id']))
        self.assertEqual(self.w.project.path.read_bytes(),before);self.assertIn(entry,self.shell.time_depth_relations)
        with patch('overpressure.workstation.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes),patch.object(Path,'replace',side_effect=OSError('disk unavailable')),patch('overpressure.workstation.QMessageBox.warning') as warning:
            self.shell.remove_reference(dict(relation_id=entry['id']));warning.assert_called_once()
        self.assertEqual(self.w.project.path.read_bytes(),before);self.assertIn(entry,self.shell.time_depth_relations)
    def test_seismic_input_removes_all_references_and_saved_draft_can_be_cleared(self):
        source=self.folder/'density.sgy';source.write_bytes(b'original data')
        self.w.den_path.setText(str(source));self.shell.extra_volumes=[dict(path=str(source),label='density')]
        self.remove(dict(seismic_source=True,path=str(source)))
        self.assertEqual(self.w.den_path.text(),'');self.assertEqual(self.shell.extra_volumes,[]);self.assertEqual(source.read_bytes(),b'original data')
        self.w.coefficients.setText('10, 1700');self.remove(dict(time_depth=True))
        self.assertEqual(self.w.coefficients.text(),'');self.assertTrue(self.w.save_settings())
        self.assertEqual(self.w.project.settings['time_depth']['method'],'unset')
    def test_spatial_asset_and_loaded_layer_removals_are_persistent(self):
        heads=self.folder/'heads.csv';heads.write_text('well,X,Y\nA,1,2\nB,3,4\n')
        self.w.library.wells=[dict(name='A',curves=[]),dict(name='B',curves=[])]
        self.w.catalog.assets=[dict(path=str(heads),kind='coordinates',columns=dict(well='well',x='X',y='Y'),wells=['A','B'])]
        self.remove(dict(asset=0,well='A',path=str(heads)))
        self.assertEqual(self.w.catalog.assets[0]['wells'],['B']);self.assertTrue(heads.is_file())
        hfile=self.folder/'horizons.csv';hfile.write_text('synthetic original')
        self.w.catalog.horizons=[dict(path=str(hfile))]
        from overpressure.horizon_layers import add_layers
        self.w.slices.horizon_entries=add_layers({},dict(source=str(hfile),path=str(self.folder/'cache.npz'),names=['H1','H2']))
        ident=next(k for k,e in self.w.slices.horizon_entries.items() if e['name']=='H1')
        self.remove(dict(layer=ident,path=str(hfile)))
        self.assertEqual([e['name'] for e in self.w.slices.horizon_entries.values()],['H2'])
        stored=yaml.safe_load(self.w.project.path.read_text(encoding='utf-8'))
        self.assertEqual(stored['project_data']['horizons'][0]['excluded_layers'],['H1']);self.assertTrue(hfile.is_file())
    def test_running_task_blocks_removal(self):
        entry=self.relation();self.w.process=object()
        try:
            with patch('overpressure.workstation.QMessageBox.information') as message,patch('overpressure.workstation.QMessageBox.question') as confirm:
                self.shell.remove_reference(dict(relation_id=entry['id']));message.assert_called_once();confirm.assert_not_called()
        finally:self.w.process=None
        self.assertIn(entry,self.shell.time_depth_relations)
    def test_all_object_types_have_removal_menu_and_groups_do_not(self):
        records=[dict(well='A'),dict(well='A',curve='Pp'),dict(well='A',well_time_depth=True),dict(asset=0,path='a'),dict(horizon=0,path='h'),
            dict(layer='layer',path='h'),dict(model=True,path='model'),dict(result='seismic_volume',path='r'),dict(seismic_source=True,path='s'),dict(time_depth=True),dict(relation_id='id',time_depth=True)]
        for record in records:
            menu=QMenu();self.shell.build_context_menu(menu,record)
            self.assertTrue(any('移除引用' in a.text() or a.text()=='解除时深关系关联' for a in menu.actions()),record)
        menu=QMenu();self.shell.build_context_menu(menu,dict(group='井'))
        self.assertFalse(any('移除引用' in a.text() for a in menu.actions()))
    def tearDown(self):self.app.processEvents()
