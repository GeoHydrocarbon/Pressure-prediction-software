"""Shared entry point for the windowed application and console worker."""
import os
import runpy
import sys


def main():
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='replace')
    if len(sys.argv) > 1 and sys.argv[1] == "--pressure-worker":
        module = sys.argv[2]
        if module not in ("overpressure", "overpressure.slice_worker", "overpressure.seismic_geometry", "overpressure.browser_worker", "overpressure.rock_physics.worker", "overpressure.basin_modeling.worker", "overpressure.well_seismic", "overpressure.plane_attribute"):
            raise ValueError("Unknown worker module")
        sys.argv = [module, *sys.argv[3:]]
        runpy.run_module(module, run_name="__main__")
        return 0
    if len(sys.argv) > 1 and sys.argv[1] == "--gui-smoke":
        import json
        from pathlib import Path
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from overpressure.gui import MainWindow, configure_application
        report = Path(sys.argv[2])
        app = QApplication([])
        configure_application(app)
        window = MainWindow()
        window.show()
        def finish():
            try:
                import numpy as np
                from PySide6.QtCore import QEventLoop,QRect
                def wait_for(predicate):
                    loop=QEventLoop();poll=QTimer();timeout=QTimer();timeout.setSingleShot(True)
                    poll.timeout.connect(lambda:loop.quit() if predicate() else None)
                    timeout.timeout.connect(loop.quit);poll.start(20);timeout.start(45000);loop.exec()
                    poll.stop();timeout.stop();assert predicate(),'Frozen GUI operation timed out'
                from overpressure import __version__
                from overpressure.curve_settings import CurveSettingsDialog
                from overpressure.legend_settings import LegendSettingsDialog
                assert not window.library.wells and not window.shell.results
                assert not window.bundle_path.text() and not window.seismic_bundle.text()
                assert not window.traditional.applied_trends
                assert 7 in window.shell.workspace.module_dialogs
                viewer=window.shell.curve_viewer
                z=np.array([1000.,1001.,1002.])
                data=[dict(name=name,well='Synthetic GUI',source='synthetic',unit=unit,z=z,x=np.array(values,dtype=float),points=points)
                      for name,unit,values,points in [('AC','us/ft',[90,91,92],False),
                          ('Eaton pressure','MPa',[20,21,22],False),('Measured','MPa',[20.1,21.1,22.1],True)]]
                viewer.render(data)
                dialog=CurveSettingsDialog(viewer,viewer.setting_rows());rows=dialog.values();dialog.deleteLater()
                for row in rows:row['track']=1 if row['name']=='AC' else 2
                viewer.apply_plot_settings(rows)
                labels={row['name']:row['name'] for row in rows}
                legend_dialog=LegendSettingsDialog(viewer,viewer.legend_rows(),labels)
                legends,labels=legend_dialog.values();legend_dialog.deleteLater()
                legends[1]['settings']['position']='above'
                viewer.apply_legend_settings(legends,labels)
                window.shell.show_page(0);app.processEvents()
                sub=window.shell.workspace.documents[0];sub.close();window.shell.show_page(0)
                assert viewer.canvas.isVisible() and len(viewer.base_axes)==2
                assert len(viewer.base_axes[1].collections)==1 and len(viewer.base_axes[1].lines)==1
                viewer.canvas.figure.savefig(report.with_suffix('.png'))
                result=dict(gui='passed',version=__version__,title=window.windowTitle(),blank_project=True,
                            traditional_module=True,mixed_tracks=True,curve_styles=True,legend_settings=True,reopen_plot=True)
                import pandas as pd
                from overpressure.well_library import inspect_curve_file
                source=report.parent/'rp_synthetic.csv'
                pd.DataFrame(dict(Depth=np.linspace(100,200,20),POR=np.linspace(.08,.18,20),VP=np.linspace(4300,4000,20))).to_csv(source,index=False)
                window.library.wells=inspect_curve_file(source,forced_well='RP_synthetic',definitions=[dict(name='POR',column='POR',unit='fraction'),dict(name='VP',column='VP',unit='m/s')]);window.library.refresh()
                rp=window.rock_physics.workflow
                window.shell.workspace.module_dialogs[8].screen_guard.available_rect=lambda:QRect(0,0,1600,1050)
                window.shell.show_page(8);wait_for(lambda:rp.live.result.result is not None)
                assert rp.live.result.result['summary']['modeled_rows']==20
                result['rock_physics_live']=True
                window.shell.workspace.module_dialogs[8].grab().save(str(report.with_name(report.stem+'_rock_physics.png')))
                rp.start();wait_for(lambda:window.rock_physics.process is None and bool(window.shell.workspace.rock_physics_documents))
                result['rock_physics_save']=True
                window.shell.workspace.module_dialogs[8].hide()
                if len(sys.argv)>3:
                    from PySide6.QtCore import QEventLoop,QRect
                    from overpressure.seismic_import import SeismicImportDialog,STANDARD
                    def wait_for(predicate):
                        loop=QEventLoop();poll=QTimer();timeout=QTimer();timeout.setSingleShot(True)
                        poll.timeout.connect(lambda:loop.quit() if predicate() else None)
                        timeout.timeout.connect(loop.quit);poll.start(20);timeout.start(30000);loop.exec()
                        poll.stop();timeout.stop();assert predicate(),'SEG-Y GUI probe timed out'
                    source=Path(sys.argv[3]).resolve();before=source.stat()
                    dialog=SeismicImportDialog(window,source,dict(headers=STANDARD))
                    dialog.screen_guard.available_rect=lambda:QRect(0,0,1600,1050)
                    dialog.show();app.processEvents();assert dialog.process is None and not dialog.preview_complete
                    dialog.preview_button.click();wait_for(lambda:dialog.preview_complete)
                    if not dialog.checked:
                        dialog.presets.setCurrentIndex(2);dialog.preview_button.click()
                        wait_for(lambda:dialog.preview_complete)
                    assert dialog.checked is not None,dialog.summary.toPlainText()
                    dialog.resize(800,900);app.processEvents()
                    dialog.grab().save(str(report.with_name(report.stem+'_segy_import.png')))
                    settings=dialog.values();dialog.accept()
                    window.shell.extra_volumes.append(settings);window.shell.refresh_tree()
                    window.shell.open_map_source(str(source));panel=window.shell.workspace.map
                    wait_for(lambda:panel.metadata is not None)
                    panel.create_line('inline',position=panel.metadata['inline_range'][0])
                    wait_for(lambda:bool(window.shell.workspace.sections))
                    section=next(iter(window.shell.workspace.sections.values())).widget().section
                    assert np.isfinite(section.values).any()
                    window.screen_guard.available_rect=lambda:QRect(0,0,1600,1050)
                    window.screen_guard.fit();window.resize(1440,940);window.shell.workspace.tile();app.processEvents()
                    window.grab().save(str(report.with_name(report.stem+'_segy_map.png')))
                    after=source.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns)
                    result['segy_import']=dict(passed=True,headers=settings['headers'],traces=panel.metadata['traces'],
                        inline=panel.metadata['inline_range'],crossline=panel.metadata['crossline_range'],section=True,manual_preflight=True)
                if len(sys.argv)>4:
                    from copy import deepcopy
                    from overpressure.well_seismic_dialog import WellSeismicDialog
                    comparison=json.loads(Path(sys.argv[4]).read_text(encoding='utf-8'))
                    window.library.wells=deepcopy(comparison['well_library']);window.library.refresh()
                    window.catalog.assets=deepcopy(comparison['well_assets']);window.shell.time_depth_relations=deepcopy(comparison['time_depth_relations'])
                    original_sources=window.shell.map_sources;window.shell.map_sources=lambda:[comparison]
                    comparison_dialog=WellSeismicDialog(window.shell,'Comparison');comparison_dialog.auto.setChecked(False)
                    try:
                        comparison_dialog.screen_guard.available_rect=lambda:QRect(0,0,1600,1050)
                        comparison_dialog.show();comparison_dialog.resize(1400,900)
                        pair=comparison_dialog.table.cellWidget(0,3);pair.setCurrentIndex(pair.findData('Pp'))
                        comparison_dialog.start();wait_for(lambda:comparison_dialog.process is None)
                        assert comparison_dialog.result is not None,comparison_dialog.status.text()
                        assert comparison_dialog.result['statistics'][0]['count']==9
                        assert len(comparison_dialog.viewer.groups())==2
                        comparison_dialog.axis.setCurrentIndex(1);assert comparison_dialog.viewer.base_axes[0].get_ylabel()=='TWT (ms)'
                        comparison_dialog.save_result()
                        saved=[c for c in window.library.wells[0]['curves'] if c.get('method')=='well_seismic'];assert len(saved)==1,comparison_dialog.status.text()
                        assert Path(saved[0]['path']).is_file()
                        comparison_dialog.grab().save(str(report.with_name(report.stem+'_well_seismic.png')))
                        result['well_seismic']=True
                    finally:
                        comparison_dialog.close();comparison_dialog.deleteLater();window.shell.map_sources=original_sources
                    from overpressure.plane_attribute_dialog import PlaneAttributeDialog
                    from overpressure.project_drag import MIME
                    from PySide6.QtCore import QMimeData,QPoint,QPointF,Qt
                    from PySide6.QtGui import QDragEnterEvent,QDropEvent
                    window.shell.map_sources=lambda:[comparison]
                    plane_dialog=PlaneAttributeDialog(window.shell)
                    try:
                        plane_dialog.time.setValue(1004);plane_dialog.name.setText('Synthetic plane')
                        plane_dialog.start();wait_for(lambda:plane_dialog.process is None)
                        assert window.shell.plane_attributes,plane_dialog.status.text()
                        record=window.shell.plane_attributes[-1];panel=window.shell.workspace.map
                        mime=QMimeData();mime.setData(MIME,json.dumps(dict(project=str(window.project.path.resolve()),
                            records=[dict(plane_attribute=record['id'],path=record['path'])])).encode())
                        enter=QDragEnterEvent(QPoint(10,10),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
                        app.sendEvent(panel.canvas,enter);assert enter.isAccepted()
                        drop=QDropEvent(QPointF(10,10),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
                        app.sendEvent(panel.canvas,drop);assert drop.isAccepted()
                        panel.layer_alpha.setValue(.4);panel.layer_cmap.setCurrentText('coolwarm')
                        assert panel.plane_layers[-1]['alpha']==.4
                        window.shell.workspace.map_window.close();window.shell.workspace.show_map()
                        assert len(panel.plane_layers)==1
                        window.shell.persist_workspace();assert window.settings['workspace']['map']['plane_layers']
                        panel.grab().save(str(report.with_name(report.stem+'_plane_map.png')))
                        result['plane_objects']=True
                    finally:
                        plane_dialog.done(0);plane_dialog.deleteLater();window.shell.map_sources=original_sources
                # Exercise the actual selector and reference removal in the frozen UI.
                from PySide6.QtWidgets import QMessageBox
                relation=window.shell.remember_time_depth(dict(method='polynomial',coefficients=[50.,1600.],time_unit='s',time_convention='twt',depth_unit='m'))
                for kind,path in (('density',Path(sys.argv[3])),('impedance',Path(sys.argv[3]).parent/'impedance.sgy')):
                    existing=window.project_seismic_entry(str(path))
                    if existing is None:
                        dialog=SeismicImportDialog(window,path,dict(headers=STANDARD));dialog.show();dialog.preview_button.click()
                        wait_for(lambda:dialog.preview_complete);assert dialog.checked is not None,dialog.summary.toPlainText()
                        window.shell.extra_volumes.append(dialog.values());dialog.accept()
                    window.refresh_project_seismic_inputs()
                    choice=window.project_seismic_choices[kind];choice.setCurrentIndex(choice.findData(str(path)))
                window.den_unit.setCurrentText('kg/m3');window.ip_unit.setCurrentText('kg/m3*m/s')
                window.refresh_seismic_geometry();assert window.geometry_process is None and '复用' in window.data_geometry_label.text()
                result['project_seismic_inputs']=True
                assert not window.seismic_time_depth_choice.currentData()
                try:window.collect_settings('seismic')
                except ValueError as exc:assert '明确选择' in str(exc)
                else:raise AssertionError('Prediction accepted an implicit time-depth relation')
                window.seismic_time_depth_choice.setCurrentIndex(window.seismic_time_depth_choice.findData(relation['id']))
                selected=window.collect_settings('seismic');assert selected['time_depth']['coefficients']==[50.,1600.]
                assert selected['seismic']['time_depth_id']==relation['id']
                window.shell.workspace.module_dialogs[5].screen_guard.available_rect=lambda:QRect(0,0,1600,1050)
                window.shell.show_page(5);app.processEvents()
                window.shell.workspace.module_dialogs[5].grab().save(str(report.with_name(report.stem+'_prediction_relation.png')))
                window.shell.workspace.module_dialogs[5].hide()
                window.library.wells[0]['time_depth_id']=relation['id']
                question,warning=QMessageBox.question,QMessageBox.warning;warnings=[]
                QMessageBox.question=lambda *_args:QMessageBox.StandardButton.Yes
                QMessageBox.warning=lambda *_args:warnings.append(str(_args[-1]))
                try:
                    window.shell.remove_reference(dict(relation_id=relation['id'],time_depth=True))
                    assert not warnings,warnings
                    assert not window.seismic_time_depth_choice.currentData()
                    assert relation['id'] not in [e['id'] for e in window.shell.time_depth_relations]
                    assert 'time_depth_id' not in window.library.wells[0]
                    dummy=report.parent/'reference_only_model';dummy.mkdir();weights=dummy/'weights.pt';weights.write_bytes(b'synthetic reference')
                    window.shell.results.append(dict(path=str(dummy),artifact='final_model'))
                    window.bundle_path.setText(str(dummy));window.seismic_bundle.setText(str(dummy))
                    window.shell.remove_reference(dict(model=True,path=str(dummy)))
                    assert not warnings,warnings
                    assert not window.bundle_path.text() and not window.seismic_bundle.text()
                    assert weights.read_bytes()==b'synthetic reference'
                finally:QMessageBox.question,QMessageBox.warning=question,warning
                result['seismic_time_depth_selection']=True;result['project_object_removal']=True
                # Verify 1D Basin Modeling module opens, runs frozen worker, renders burial graph & in-place style
                window.shell.show_page(9);app.processEvents()
                bm_panel=window.basin_modeling
                bm_panel.load_benchmark_preset()
                bm_panel._current_payload['options']['max_dt_ma']=1.0
                bm_panel.request_graph('burial',{'show_burial_curve':True,'show_isotherms':True,'show_maturity_windows':True,'contour_field':'ro'})
                wait_for(lambda:bm_panel.process is None and bool(window.shell.workspace.basin_custom_graphs))
                bm_view=window.shell.workspace.basin_custom_graphs[-1].widget()
                assert bm_view.current_figure is not None and any(a.get_label()=='<colorbar>' for a in bm_view.canvas.figure.axes)
                window.shell.workspace.module_dialogs[9].hide()
                result['basin_modeling']=True
                report.write_text(json.dumps(result,ensure_ascii=False),encoding='utf-8')
            except BaseException as exc:
                import traceback
                report.write_text(json.dumps(dict(gui='failed',error=str(exc),traceback=traceback.format_exc())),encoding='utf-8')
                app.exit(1)
                return
            finally:window.close()
            app.quit()
        QTimer.singleShot(1500, finish)
        return app.exec()
    from overpressure.gui import main as gui_main
    return gui_main()


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
