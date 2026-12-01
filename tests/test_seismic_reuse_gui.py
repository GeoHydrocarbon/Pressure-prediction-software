from copy import deepcopy
import json
from pathlib import Path
import time
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMenu
from tests.test_well_seismic_gui import WellSeismicGuiTests
from overpressure.well_seismic_dialog import WellSeismicDialog


class SeismicReuseGuiTests(WellSeismicGuiTests):
    def test_switch_wells_preserves_sources_and_separate_relations_and_reopen(self):
        d=self.dialog;d.show();ident=d.relation.currentData();d.distance.setValue(42)
        d.table.cellWidget(0,2).setText('kPa');d.table.cellWidget(0,3).setCurrentIndex(1)
        d.well.setCurrentText('B')
        self.assertIsNone(d.relation.currentData())
        self.assertEqual(d.table.cellWidget(0,2).text(),'kPa');self.assertEqual(d.distance.value(),42)
        d.relation.setCurrentIndex(d.relation.findData(ident));d.well.setCurrentText('A');d.well.setCurrentText('B')
        self.assertEqual(d.relation.currentData(),ident)
        d.close();other=WellSeismicDialog(self.window.shell,'B');other.auto.setChecked(False)
        try:
            self.assertEqual(other.relation.currentData(),ident)
            self.assertEqual(other.table.cellWidget(0,2).text(),'kPa');self.assertEqual(other.distance.value(),42)
            saved=self.window.settings['workspace']['well_seismic'];self.assertIn('B',saved['wells'])
        finally:other.close();other.deleteLater()

    def test_repeated_extract_uses_same_worker_and_batch_saves_plot_ready_curves(self):
        d=self.dialog;self.run_extract();worker=d.reader_worker;pid=worker.processId()
        self.run_extract();self.assertIs(d.reader_worker,worker);self.assertEqual(worker.processId(),pid)
        d.start_batch(['A','B']);limit=time.monotonic()+25
        while d.process is not None and time.monotonic()<limit:self.app.processEvents();time.sleep(.01)
        self.assertIsNone(d.process,d.status.text())
        wells={w['name']:w for w in self.window.library.wells}
        self.assertTrue(any(c.get('method')=='well_seismic' for c in wells['A']['curves']))
        ref=next(c for c in wells['B']['curves'] if c.get('method')=='well_seismic')
        self.assertEqual(ref['axis_domain'],'time');self.assertTrue(Path(ref['raw_time_path']).is_file())
        viewer=self.window.shell.curve_viewer;viewer.show_curves('B',[ref]);limit=time.monotonic()+10
        while viewer.worker is not None and time.monotonic()<limit:self.app.processEvents();time.sleep(.01)
        self.assertEqual(viewer.axis_label,'TWT (ms)');self.assertTrue(viewer.datasets)
        # Binding later converts this small stored trace without opening SEG-Y.
        wells['B']['time_depth_id']=d.relations[0]['id'];viewer.show_curves('B',[ref]);limit=time.monotonic()+10
        while viewer.worker is not None and time.monotonic()<limit:self.app.processEvents();time.sleep(.01)
        self.assertEqual(viewer.axis_label,'Depth (m)')

    def test_project_has_extraction_entry_and_slice_open_reuses_active_reader(self):
        menu=QMenu();self.window.shell.build_context_menu(menu,dict(group='井'))
        self.assertIn('提取井旁地震道…',[a.text() for a in menu.actions()])
        panel=self.window.slices
        from types import SimpleNamespace
        from PySide6.QtCore import QProcess
        index=Path(self.tmp.name)/'volume_index.npz';panel.result_dir.setText(self.tmp.name)
        panel.remote=True;panel.view=SimpleNamespace(path=index);panel.base_context='测试'
        proc=SimpleNamespace(state=lambda:QProcess.ProcessState.Running);panel.reader_process=proc
        try:
            with patch('overpressure.volume_reader.require_fresh'),patch.object(panel,'start_task') as start:
                panel.load_result();start.assert_not_called()
                panel.load_result(force=True);self.assertIn('--force',start.call_args.args[1])
        finally:panel.reader_process=None;panel.view=None;panel.remote=False

    def test_extracted_curve_rename_keeps_file_and_changes_project_reference(self):
        self.run_extract();self.dialog.save_result()
        ref=next(c for c in self.window.library.wells[0]['curves'] if c.get('method')=='well_seismic')
        path=ref['path'];record=dict(well='A',curve=ref['name'])
        with patch('overpressure.workstation.QInputDialog.getText',return_value=('井旁压力方案二',True)):
            self.window.shell.rename_extracted_curve(record)
        ref=next(c for c in self.window.library.wells[0]['curves'] if c.get('method')=='well_seismic')
        self.assertEqual(ref['name'],'井旁压力方案二');self.assertEqual(ref['path'],path)
        self.assertIn('井旁压力方案二',Path(self.window.project.path).read_text(encoding='utf-8'))
