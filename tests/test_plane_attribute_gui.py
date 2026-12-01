import json
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt,QPoint,QPointF
from PySide6.QtGui import QDragEnterEvent,QDropEvent
from PySide6.QtWidgets import QMessageBox
from tests import test_well_seismic_gui as fixture_ui
from overpressure.plane_attribute_dialog import PlaneAttributeDialog
from overpressure.project_drag import MIME,records_from


class PlaneAttributeGuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):fixture_ui.WellSeismicGuiTests.setUpClass.__func__(cls)

    def setUp(self):
        fixture_ui.WellSeismicGuiTests.setUp(self)
        self.plane=PlaneAttributeDialog(self.window.shell);self.addCleanup(lambda:self.plane.done(0));self.addCleanup(self.plane.deleteLater)
        self.plane.time.setValue(1004);self.plane.name.setText('压力平面')

    def wait(self,predicate):
        limit=time.monotonic()+30
        while not predicate() and time.monotonic()<limit:self.app.processEvents();time.sleep(.01)
        self.assertTrue(predicate(),'operation timed out')

    def extract(self):
        self.plane.start();self.wait(lambda:self.plane.process is None)
        self.assertTrue(self.window.shell.plane_attributes,self.plane.status.text())
        return self.window.shell.plane_attributes[0]

    def drag(self,target,data):
        enter=QDragEnterEvent(QPoint(10,10),Qt.DropAction.CopyAction,data,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(target,enter);self.assertTrue(enter.isAccepted())
        drop=QDropEvent(QPointF(10,10),Qt.DropAction.CopyAction,data,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(target,drop);self.assertTrue(drop.isAccepted())

    def plane_item(self):
        tree=self.window.shell.tree
        group=next(tree.topLevelItem(i) for i in range(tree.topLevelItemCount()) if (tree.topLevelItem(i).data(0,Qt.ItemDataRole.UserRole) or {}).get('group')=='平面属性')
        return group.child(0)

    def test_extract_register_drag_style_persist_and_remove_keep_data(self):
        record=self.extract();shell=self.window.shell;panel=shell.workspace.map;shell.workspace.show_map()
        data=shell.tree.mimeData([self.plane_item()]);self.assertEqual(records_from(data,self.window)[0]['plane_attribute'],record['id'])
        self.drag(panel.canvas,data);self.assertEqual(len(panel.plane_layers),1)
        panel.layer_alpha.setValue(.4);panel.layer_cmap.setCurrentText('coolwarm');panel.layer_auto.setChecked(False)
        panel.layer_low.setValue(-10);panel.layer_high.setValue(0)
        self.assertEqual(panel.plane_layers[0]['alpha'],.4);self.assertEqual(panel.plane_layers[0]['high'],0)
        shell.persist_workspace();saved=self.window.settings['workspace']['map']['plane_layers'];self.assertEqual(saved[0]['cmap'],'coolwarm')
        shell.workspace.map_window.close();shell.workspace.show_map();self.assertEqual(len(panel.plane_layers),1)
        with patch('overpressure.workstation.QInputDialog.getText',return_value=('压力平面二',True)):
            shell.rename_plane(dict(plane_attribute=record['id']))
        self.assertEqual(shell.plane_attributes[0]['name'],'压力平面二')
        with patch('overpressure.workstation.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes):
            shell.remove_reference(dict(plane_attribute=record['id'],path=record['path']))
        self.assertEqual(shell.plane_attributes,[]);self.assertEqual(panel.plane_layers,[])
        self.assertTrue((Path(record['path'])/'values.npy').is_file())

    def test_curve_drop_uses_saved_curve_data_and_same_well_tracks(self):
        from PySide6.QtCore import QMimeData
        shell=self.window.shell;viewer=shell.curve_viewer;shell.show_page(0)
        data=QMimeData();records=[dict(well='A',curve=name) for name in ('AC','Pp')]
        data.setData(MIME,json.dumps(dict(project=str(self.window.project.path.resolve()),records=records)).encode())
        self.drag(viewer.canvas,data);self.wait(lambda:viewer.worker is None)
        self.assertEqual({row['name'] for row in viewer.datasets},{'AC','Pp'})
        data.setData(MIME,json.dumps(dict(project=str(self.window.project.path.parent/'another.yaml'),records=records)).encode())
        self.assertEqual(records_from(data,self.window),[])

    def test_saved_plane_reopens_as_layer_without_reextracting(self):
        record=self.extract();shell=self.window.shell;shell.workspace.map.add_plane(record);shell.persist_workspace()
        saved=shell.workspace_settings();panel=shell.workspace.map
        panel.restore_plane_layers([])
        with patch('overpressure.plane_attribute.extract_planes',side_effect=AssertionError('unexpected extraction')):
            panel.restore_plane_layers(saved['map']['plane_layers'])
        self.assertEqual(panel.plane_layers[0]['path'],record['path'])
        self.assertEqual(panel.layer_list.count(),1)

    def test_section_is_saved_as_view_parameters_and_can_be_reopened(self):
        self.window.show()
        shell=self.window.shell;panel=shell.workspace.map;shell.refresh_map_sources()
        self.wait(lambda:panel.metadata is not None)
        panel.create_line('inline',position=10)
        ident=panel.active_line;self.wait(lambda:ident in shell.workspace.sections)
        self.assertTrue(any(row['id']==ident for row in shell.section_views))
        sub=shell.workspace.sections[ident];sub.close()
        shell.open_section_view(dict(section_view=ident));self.wait(lambda:sub.isVisible())
        shell.persist_workspace();self.assertTrue(self.window.settings['workspace']['section_views'])

    def test_same_plane_in_separate_maps_has_independent_styles_and_view_references(self):
        self.window.show();record=self.extract();workspace=self.window.shell.workspace
        first,a=workspace.new_plane_map(record);second,b=workspace.new_plane_map(record)
        a.layer_alpha.setValue(.3);self.assertEqual(a.plane_layers[0]['alpha'],.3);self.assertEqual(b.plane_layers[0]['alpha'],1)
        states=workspace.plane_map_states()
        workspace.restore_plane_maps(states);self.assertEqual(len(workspace.plane_maps),2)
        self.assertEqual(next(iter(workspace.plane_maps.values()))[1].plane_layers[0]['alpha'],.3)
        ident=next(iter(workspace.plane_maps))
        with patch('overpressure.workstation.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes):self.window.shell.remove_reference(dict(plane_map_view=ident))
        self.assertEqual(len(workspace.plane_maps),1);self.assertEqual(len(self.window.shell.plane_attributes),1)

    def test_one_plane_has_independent_styles_in_multiple_saved_windows(self):
        self.window.show();record=self.extract();shell=self.window.shell
        with patch('overpressure.map_view.worker_command',side_effect=AssertionError('saved plane must not load SEG-Y')):
            a,first=shell.workspace.new_plane_map(record);b,second=shell.workspace.new_plane_map(record)
        first.layer_alpha.setValue(.3);self.assertEqual(second.plane_layers[0]['alpha'],1)
        states=shell.workspace.plane_map_states();self.assertEqual(len(states),2)
        shell.workspace.restore_plane_maps(states)
        self.assertEqual(len(shell.workspace.plane_maps),2)
        panels=[panel for _,panel in shell.workspace.plane_maps.values()]
        self.assertEqual([panel.plane_layers[0]['alpha'] for panel in panels],[.3,1])
        shell.persist_workspace();self.assertEqual(len(self.window.settings['workspace']['plane_map_views']),2)
