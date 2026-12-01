"""Well/seismic comparison editor with isolated extraction and reusable tracks."""
from copy import deepcopy
from pathlib import Path
import codecs
import json
import tempfile
from uuid import uuid4
import numpy as np
from PySide6.QtCore import Qt, QTimer, QProcess, QProcessEnvironment
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,
    QPushButton,QListWidget,QListWidgetItem,QCheckBox,QDoubleSpinBox,QTableWidget,QTableWidgetItem,
    QSplitter,QWidget,QLineEdit,QFileDialog,QMessageBox,QScrollArea,QHeaderView,QDialogButtonBox)
from .well_curve_viewer import CurveViewer
from .runtime import worker_command, application_root
from .well_seismic import export_frame,save_curves
from .config import UNITS


class WellSeismicDialog(QDialog):
    def __init__(self,shell,well=''):
        super().__init__(shell.w);self.shell=shell;self.owner=shell.w
        self.setWindowTitle('井震曲线对比');self.resize(1250,820)
        self.result=None;self.process=None;self.buffer='';self.error='';self.completed=False
        self.reader_worker=None;self.current_id=None;self.batch_active=False;self.restoring=True;self.active_well=None
        self.worker_busy=False;self.pending_payload=None
        self.extraction_only=False
        self.state=deepcopy(getattr(shell,'well_seismic_state',{}));common=self.state.get('common',{})
        self.temporary=tempfile.TemporaryDirectory(prefix='pressure_well_seismic_')
        self.output=Path(self.temporary.name)/'preview.json'
        self.project_key=str(self.owner.project.path.resolve())
        self.sources=shell.map_sources();self.library=deepcopy(self.owner.library.wells)
        self.relations=deepcopy(shell.time_depth_relations)
        self.timer=QTimer(self);self.timer.setSingleShot(True);self.timer.setInterval(600);self.timer.timeout.connect(self.start)
        layout=QVBoxLayout(self);split=QSplitter(Qt.Orientation.Horizontal);self.split=split;layout.addWidget(split,1)
        controls=QWidget();left=QVBoxLayout(controls);left.setContentsMargins(6,6,6,6)
        form=QFormLayout();left.addLayout(form)
        self.well=QComboBox();self.well.addItems([w['name'] for w in self.library]);self.well.setCurrentText(well or self.well.currentText());form.addRow('井',self.well)
        self.relation=QComboBox();form.addRow('时深关系',self.relation)
        self.axis=QComboBox();self.axis.addItem('深度（m）','depth');self.axis.addItem('双程时间（ms）','time');form.addRow('纵轴',self.axis)
        self.curves_label=QLabel('井曲线（勾选后参与绘图）');left.addWidget(self.curves_label)
        self.curves=QListWidget();self.curves.setMaximumHeight(150);left.addWidget(self.curves)
        self.sources_label=QLabel('地震属性（单位可修改；配对后计算地震－井差值）');left.addWidget(self.sources_label)
        self.table=QTableWidget(0,4);self.table.setHorizontalHeaderLabels(['提取','地震属性','源单位','配对井曲线'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True);self.table.setMinimumHeight(165);left.addWidget(self.table)
        self.advanced=QCheckBox('展开提取设置');left.addWidget(self.advanced)
        self.options=QWidget();options=QFormLayout(self.options);options.setContentsMargins(0,0,0,0)
        self.mode=QComboBox();self.mode.addItem('井口位置最近完整道','nearest');self.mode.addItem('沿井轨迹采样','trajectory');options.addRow('提取方式',self.mode)
        self.distance=QDoubleSpinBox();self.distance.setRange(0,1e8);self.distance.setDecimals(2);self.distance.setValue(self.owner.catalog.distance.value());options.addRow('最大距离（坐标单位）',self.distance)
        left.addWidget(self.options);self.options.hide();self.advanced.toggled.connect(self.options.setVisible)
        hint=QLabel('井与地震须使用相同平面坐标系、深度基准及深度类型。时深表范围外留空；公式按地震时间范围校验。时间轴统一为双程时间。');hint.setWordWrap(True);left.addWidget(hint)
        row=QHBoxLayout();left.addLayout(row);self.auto=QCheckBox('自动更新');self.auto.setChecked(True);row.addWidget(self.auto)
        self.run=QPushButton('更新对比');row.addWidget(self.run);self.cancel=QPushButton('取消');row.addWidget(self.cancel);self.cancel.setEnabled(False)
        self.prefix=QLineEdit('井旁提取');form2=QFormLayout();form2.addRow('保存命名前缀',self.prefix);left.addLayout(form2)
        self.save=QPushButton('保存提取曲线到井对象');left.addWidget(self.save)
        self.batch=QPushButton('批量提取到井曲线…');left.addWidget(self.batch);self.batch.clicked.connect(self.choose_batch)
        self.bind=QPushButton('将所选时深关系应用到当前井');left.addWidget(self.bind);self.bind.clicked.connect(self.bind_relation)
        self.export=QPushButton('导出全部对比 CSV');left.addWidget(self.export)
        self.image=QPushButton('导出当前对比图');left.addWidget(self.image)
        self.status=QLabel('选择井、地震属性和井曲线。');self.status.setWordWrap(True);self.status.setMaximumHeight(110);layout.addWidget(self.status);left.addStretch()
        scroll=QScrollArea();self.controls_scroll=scroll;scroll.setWidgetResizable(True);scroll.setWidget(controls);scroll.setMinimumWidth(0);split.addWidget(scroll)
        self.viewer=CurveViewer(self.owner);self.viewer.mode.setCurrentIndex(1);split.addWidget(self.viewer);split.setStretchFactor(1,1);split.setSizes([420,830])
        self.viewer.list_toggle.setChecked(False)
        self.viewer.mode.setToolTip('支持分道、同框叠加或自定义分道；相同单位共用横轴，不同单位使用独立横轴。')
        self.run.clicked.connect(self.start);self.cancel.clicked.connect(self.cancel_work)
        self.save.clicked.connect(self.save_result);self.export.clicked.connect(self.export_data);self.image.clicked.connect(self.export_image)
        self.well.currentTextChanged.connect(self.populate_well)
        self.axis.currentIndexChanged.connect(self.render)
        self.curves.itemChanged.connect(self.changed)
        for signal in (self.relation.currentIndexChanged,self.mode.currentIndexChanged,self.distance.valueChanged,self.auto.toggled):signal.connect(self.changed)
        self.axis.setCurrentIndex(max(0,self.axis.findData(common.get('axis','depth'))))
        self.mode.setCurrentIndex(max(0,self.mode.findData(common.get('mode','nearest'))))
        self.distance.setValue(common.get('distance',self.distance.value()));self.auto.setChecked(common.get('auto',True));self.prefix.setText(common.get('prefix','井旁提取'))
        self.viewer.mode.setCurrentIndex(common.get('plot_mode',1));self.advanced.setChecked(common.get('advanced',False))
        self.restoring=False;self.populate_well();self.table.itemChanged.connect(self.changed);self.buttons(False)
        from .ui_style import WindowBoundsGuard
        self.screen_guard=WindowBoundsGuard(self)

    def buttons(self,ready):
        for button in (self.save,self.export,self.image):button.setEnabled(ready)

    def populate_well(self,*_):
        if self.restoring:return
        self.remember_state();self.restoring=True
        self.timer.stop();self.invalidate_request()
        well=next((w for w in self.library if w['name']==self.well.currentText()),{})
        prefs=self.state.get('wells',{}).get(well.get('name'),{})
        common=self.state.get('common',{});selected=prefs.get('curves',common.get('curves',['Pp','Ip']))
        self.curves.blockSignals(True);self.curves.clear()
        refs=[r for r in well.get('curves',[]) if r['name']!='Depth']
        self.missing_curves=[name for name in selected if name not in {r['name'] for r in refs}]
        for ref in refs:
            item=QListWidgetItem(ref['name']+' ['+ref.get('unit','')+']');item.setData(Qt.ItemDataRole.UserRole,ref)
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Checked if ref['name'] in selected else Qt.CheckState.Unchecked);self.curves.addItem(item)
        if self.curves.count() and not self.checked_curves():self.curves.item(0).setCheckState(Qt.CheckState.Checked)
        self.curves.blockSignals(False)
        self.relation.blockSignals(True);self.relation.clear();self.relation.addItem('请选择已导入的时深关系',None)
        for entry in self.relations:self.relation.addItem(entry['name'],entry['id'])
        bound=well.get('time_depth_id');ident=bound if self.relation.findData(bound)>0 else prefs.get('relation')
        index=self.relation.findData(ident);self.relation.setCurrentIndex(max(0,index));self.relation.blockSignals(False)
        self.table.setRowCount(0)
        for number,source in enumerate(self.sources):
            source_prefs=prefs.get('sources',{}).get(source['path'],common.get('sources',{}).get(source['path'],{}))
            self.table.insertRow(number);check=QTableWidgetItem();check.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked if source_prefs.get('checked',number==0) else Qt.CheckState.Unchecked);self.table.setItem(number,0,check)
            title=QTableWidgetItem(source.get('label',Path(source['path']).name));title.setFlags(Qt.ItemFlag.ItemIsEnabled);title.setToolTip(source['path']);self.table.setItem(number,1,title)
            unit=QLineEdit(source_prefs.get('unit',source.get('unit','')));self.table.setCellWidget(number,2,unit);unit.textChanged.connect(self.changed)
            if Path(source['path']).is_dir():unit.setReadOnly(True)
            pair=QComboBox();pair.addItem('不计算差值','')
            physical=next((key for key,units in UNITS.items() if source.get('unit') in units),None)
            for ref in refs:
                suggested=physical is not None and ref.get('unit') in UNITS[physical]
                pair.addItem(ref['name']+('（建议同属性配对）' if suggested else ''),ref['name'])
            pair.setToolTip('按源单位提示同属性候选；请确认实际物理属性，再选择配对并勾选对应井曲线。')
            self.table.setCellWidget(number,3,pair);pair.currentIndexChanged.connect(self.changed)
            pair.setCurrentIndex(max(0,pair.findData(source_prefs.get('pair',''))))
        self.active_well=well.get('name');self.restoring=False
        self.changed()
        if self.missing_curves:self.status.setText('当前井缺少：'+'、'.join(self.missing_curves)+'；已保留其余公共设置。')

    def remember_state(self):
        if self.restoring or not self.active_well:return
        sources={s['path']:dict(checked=self.table.item(i,0).checkState()==Qt.CheckState.Checked,unit=self.table.cellWidget(i,2).text(),pair=self.table.cellWidget(i,3).currentData()) for i,s in enumerate(self.sources)}
        prefs=dict(curves=[r['name'] for r in self.checked_curves()],relation=self.relation.currentData(),sources=sources)
        self.state.setdefault('wells',{})[self.active_well]=deepcopy(prefs)
        automatic=self.state.get('common',{}).get('auto',True) if self.extraction_only else self.auto.isChecked()
        self.state['common']=dict(prefs,axis=self.axis.currentData(),mode=self.mode.currentData(),distance=self.distance.value(),auto=automatic,prefix=self.prefix.text(),plot_mode=self.viewer.mode.currentIndex(),advanced=self.advanced.isChecked())
        if self.viewer.datasets:self.state['plot_settings']=self.viewer.setting_rows()
        self.shell.well_seismic_state=deepcopy(self.state)

    def bind_relation(self):
        ident=self.relation.currentData()
        if not ident:return
        old=deepcopy(self.owner.library.wells)
        try:
            for well in self.owner.library.wells:
                if well['name']==self.well.currentText():well['time_depth_id']=ident
            self.remember_state();self.shell.persist_workspace()
            for well in self.library:
                if well['name']==self.well.currentText():well['time_depth_id']=ident
            self.status.setText('已应用到当前井并保存。')
        except Exception as exc:
            self.owner.library.wells=old;QMessageBox.warning(self,'关联未保存',str(exc))

    def set_extraction_mode(self):
        self.extraction_only=True;self.auto.setChecked(False);self.timer.stop()
        self.setWindowTitle('提取井旁地震道');self.resize(720,760)
        for widget in (self.viewer,self.curves,self.curves_label,self.axis,self.auto,self.run,self.save,self.export,self.image):widget.hide()
        # The axis is inside the first nested form, not the outer VBox.
        for layout in self.findChildren(QFormLayout):
            label=layout.labelForField(self.axis)
            if label:label.hide()
        self.table.setColumnHidden(3,True);self.advanced.setChecked(True)
        self.sources_label.setText('项目地震体（勾选提取，并核对源单位）')
        self.batch.setText('提取并保存到井曲线…')
        self.status.setText('选择地震体和提取设置后，点击“提取并保存到井曲线”选择一口或多口井。')

    def checked_curves(self):
        return [deepcopy(self.curves.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.curves.count()) if self.curves.item(i).checkState()==Qt.CheckState.Checked]

    def changed(self,*_):
        if self.restoring:return
        self.remember_state()
        self.result=None;self.buttons(False);self.invalidate_request();self.status.setText('参数已更新，等待提取。')
        if self.auto.isChecked() and not self.extraction_only:self.timer.start()
        else:self.timer.stop()

    def request(self):
        if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，请重新打开井震对比')
        if not self.relation.currentData():raise ValueError('请先给井应用或选择已导入的时深关系')
        curves=self.checked_curves()
        if not curves:raise ValueError('请至少勾选一条井曲线')
        sources=[]
        for number,config in enumerate(self.sources):
            if self.table.item(number,0).checkState()!=Qt.CheckState.Checked:continue
            config=deepcopy(config)
            for well in config['well_library']:
                if well['name']==self.well.currentText():well['time_depth_id']=self.relation.currentData()
            sources.append(dict(config=config,unit=self.table.cellWidget(number,2).text().strip(),pair=self.table.cellWidget(number,3).currentData()))
        if not sources:raise ValueError('请至少勾选一个地震属性体；可先从数据菜单导入 SEG-Y')
        return dict(well=self.well.currentText(),sources=sources,curves=curves,mode=self.mode.currentData(),max_distance=self.distance.value(),output_file=str(self.output))

    def well_directory(self,name):
        import re,hashlib
        safe=re.sub(r'[<>:"/\\|?*\x00-\x1f]','_',name).strip(' .')[:80] or 'well'
        safe+='_'+hashlib.sha256(name.encode()).hexdigest()[:8]
        return self.owner.project.resolve(self.owner.settings['output_dir'])/'well_data'/safe/'井旁地震道'

    def choose_batch(self):
        self.timer.stop();self.invalidate_request();self.remember_state()
        dialog=QDialog(self);dialog.setWindowTitle('选择批量提取的井');dialog.resize(430,480)
        layout=QVBoxLayout(dialog);hint=QLabel('使用当前勾选的地震体、源单位、提取方式和距离。每口井使用自己绑定／记住的时深关系；最近完整道可先提取时间数据。');hint.setWordWrap(True);layout.addWidget(hint)
        wells=QListWidget();layout.addWidget(wells)
        for well in self.library:
            item=QListWidgetItem(well['name']);item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if well['name']==self.well.currentText() else Qt.CheckState.Unchecked);wells.addItem(item)
        all_button=QPushButton('全选');layout.addWidget(all_button)
        all_button.clicked.connect(lambda:[wells.item(i).setCheckState(Qt.CheckState.Checked) for i in range(wells.count())])
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel);layout.addWidget(buttons);buttons.accepted.connect(dialog.accept);buttons.rejected.connect(dialog.reject)
        if dialog.exec()!=QDialog.DialogCode.Accepted:return
        selected=[wells.item(i).text() for i in range(wells.count()) if wells.item(i).checkState()==Qt.CheckState.Checked]
        try:self.start_batch(selected)
        except Exception as exc:self.status.setText('无法提取：'+str(exc))

    def start_batch(self,wells):
        if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，请重新打开提取窗口')
        if not wells:raise ValueError('请至少选择一口井')
        self.remember_state();sources=[]
        for i,source in enumerate(self.sources):
            if self.table.item(i,0).checkState()!=Qt.CheckState.Checked:continue
            config=deepcopy(source)
            for well in config['well_library']:
                remembered=self.state.get('wells',{}).get(well['name'],{}).get('relation')
                if not well.get('time_depth_id') and remembered:well['time_depth_id']=remembered
            sources.append(dict(config=config,unit=self.table.cellWidget(i,2).text().strip(),pair=''))
        if not sources:raise ValueError('请至少勾选一个项目地震体')
        self.invalidate_request();self.result=None;self.buttons(False)
        self.dispatch(dict(wells=wells,sources=sources,mode=self.mode.currentData(),max_distance=self.distance.value(),batch_directory=str(Path(self.temporary.name)/'batch')))
        for widget in (self.well,self.relation,self.table,self.curves,self.mode,self.distance,self.run,self.bind):widget.setEnabled(False)

    def receive_batch(self,result):
        if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，未登记提取成果')
        incoming=[]
        for path in result['batch_files']:
            item=json.loads(Path(path).read_text(encoding='utf-8'));well=next((w for w in self.owner.library.wells if w['name']==item['well']),None)
            if well is None:continue
            existing=[r['name'] for r in well['curves']];prefix=self.prefix.text().strip() or '井旁提取';number=1
            while any((prefix+' · '+c['name']) in existing for c in item['curves'] if c['kind']=='seismic'):
                number+=1;prefix=(self.prefix.text().strip() or '井旁提取')+f' ({number})'
            refs,_=save_curves(item,self.well_directory(well['name']),prefix,existing);incoming.append(dict(name=well['name'],curves=refs))
        old=deepcopy(self.owner.library.wells)
        try:
            if incoming:self.owner.library.receive(incoming);self.shell.persist_workspace();self.library=deepcopy(self.owner.library.wells)
        except Exception:
            self.owner.library.wells=old;self.owner.library.refresh();raise
        errors=[name+'：'+'；'.join(messages) for name,messages in result.get('errors',{}).items()]
        self.status.setText(f'已保存 {len(incoming)}/{result["wells"]} 口井的提取曲线。到左侧井对象选择曲线即可成图。'+(('\n'+'\n'.join(errors)) if errors else ''))
        self.status.setToolTip(self.status.text())

    def start(self):
        self.timer.stop();self.invalidate_request();self.result=None;self.buttons(False)
        try:request=self.request()
        except Exception as exc:self.status.setText(str(exc));return
        self.dispatch(request)

    def dispatch(self,request):
        self.current_id=uuid4().hex;request=dict(request,id=self.current_id,output_file=str(Path(self.temporary.name)/(self.current_id+'.json')))
        self.error='';self.stderr='';self.completed=False;self.batch_active=bool(request.get('wells'))
        payload=(json.dumps(request,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
        self.cancel.setEnabled(True);self.batch.setEnabled(False);self.status.setText('正在定位井旁道；复用已有地震索引…')
        if self.reader_worker is not None and self.reader_worker.state()!=QProcess.ProcessState.NotRunning:
            self.process=self.reader_worker
            if self.worker_busy:
                self.pending_payload=payload;return
            self.worker_busy=True
            if self.reader_worker.state()==QProcess.ProcessState.Starting:
                self.reader_worker.started.connect(lambda p=self.reader_worker,data=payload:p.write(data))
            else:self.reader_worker.write(payload)
            return
        process=QProcess(self);self.reader_worker=process;self.process=process
        self.worker_busy=True
        self.buffer='';self.decoder=codecs.getincrementaldecoder('utf-8')('replace')
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONIOENCODING','utf-8');process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(application_root()))
        process.started.connect(lambda:process.write(payload))
        process.readyReadStandardOutput.connect(lambda:self.read_output(process))
        process.readyReadStandardError.connect(lambda:self.read_error(process))
        process.finished.connect(lambda code,*_:self.finished(process,code) if getattr(self,'reader_worker',None) is process else None)
        process.errorOccurred.connect(lambda error:self.failed_start(process) if error==QProcess.ProcessError.FailedToStart else None)
        process.start(*worker_command('overpressure.well_seismic',['--serve']))

    def read_output(self,process):
        if process is not self.reader_worker:return
        self.buffer+=self.decoder.decode(bytes(process.readAllStandardOutput()))
        lines=self.buffer.split('\n');self.buffer=lines.pop()
        for line in lines:
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('event') in ('completed','error'):
                self.worker_busy=False
                if self.pending_payload is not None:
                    payload=self.pending_payload;self.pending_payload=None;self.worker_busy=True;process.write(payload)
            if event.get('id')!=self.current_id:continue
            if event.get('event')=='stage':self.status.setText(event['message'])
            elif event.get('event')=='error':
                self.error=event['message'];self.process=None;self.cancel.setEnabled(False);self.batch.setEnabled(True);self.status.setText('提取失败：'+self.error)
                self.unlock_batch()
            elif event.get('event')=='completed':
                self.completed=True;self.process=None;self.cancel.setEnabled(False);self.batch.setEnabled(True)
                try:
                    result=json.loads(Path(event['path']).read_text(encoding='utf-8'))
                    if self.batch_active:self.receive_batch(result)
                    else:self.result=result;self.render();self.buttons(True)
                except Exception as exc:self.result=None;self.status.setText('结果读取失败：'+str(exc))
                finally:self.unlock_batch()

    def unlock_batch(self):
        self.batch_active=False
        for widget in (self.well,self.relation,self.table,self.curves,self.mode,self.distance,self.run,self.bind):widget.setEnabled(True)

    def read_error(self,process):
        self.stderr=(self.stderr+bytes(process.readAllStandardError()).decode('utf-8',errors='replace'))[-4000:]

    def failed_start(self,process):
        if process is self.process:self.error=process.errorString();self.finished(process,1)

    def finished(self,process,code):
        if process is not self.reader_worker:return
        self.read_output(process);busy=self.process is not None;self.reader_worker=None;self.process=None;self.worker_busy=False;self.pending_payload=None;self.cancel.setEnabled(False);self.batch.setEnabled(True);self.unlock_batch();process.deleteLater()
        if busy:self.status.setText('提取失败：'+(self.error or self.stderr or '后台读取进程已退出'))

    def render(self,*_):
        if self.result is None:return
        axis=self.axis.currentData();self.viewer.axis_label='Depth (m)' if axis=='depth' else 'TWT (ms)'
        data=[dict(name=c['name'],well=self.result['well'],source=c['kind']+c['key'],column=c['key'],
            x=np.asarray(c['values'],float),z=np.asarray(c[axis],float),unit=c['unit'],points=c['points']) for c in self.result['curves']]
        old_names={d['name'] for d in self.viewer.datasets}
        custom=self.viewer.setting_rows() if self.viewer.mode.currentIndex()==2 else None
        self.viewer.render(data)
        saved=self.state.get('plot_settings',[])
        if custom and {row['name'] for row in custom}=={d['name'] for d in data}:self.viewer.apply_plot_settings(custom)
        elif saved and {row['name'] for row in saved}=={d['name'] for d in data}:self.viewer.apply_plot_settings(saved)
        elif old_names!={d['name'] for d in data} and any(c['kind']=='difference' for c in self.result['curves']):
            rows=self.viewer.setting_rows();track=1
            for row,c in zip(rows,self.result['curves']):
                if c['kind']=='difference':track+=1;row['track']=track
                else:row['track']=1
            self.viewer.apply_plot_settings(rows)
        self.viewer.caption.setToolTip('地震按原始时间采样提取；井曲线保留原始采样。差值在有效深度范围内线性配对，不跨缺失区或大间隔。')
        lines=['提取完成。差值仅用于结果对比；井压力为实测时才具有实测验证含义。']
        for stat in self.result['statistics']:
            line=f"{stat['well_curve']}：配对 {stat['count']} 点"
            if stat['count']:line+=f"；平均差 {stat['mean']:.3g}；MAE {stat['mae']:.3g}；RMS差 {stat['rmse']:.3g} {stat['unit']}"
            lines.append(line)
        lines.extend(dict.fromkeys(self.result['warnings']));self.status.setText('\n'.join(lines));self.status.setToolTip('\n'.join(lines))
        if self.missing_curves:self.status.setText(self.status.text()+'\n当前井缺少：'+'、'.join(self.missing_curves))

    def cancel_work(self,*_,quiet=False):
        self.timer.stop();self.current_id=None;self.process=None
        process=self.reader_worker;self.reader_worker=None
        self.worker_busy=False;self.pending_payload=None
        if process is not None:
            process.blockSignals(True);process.kill();process.waitForFinished(1000);process.deleteLater()
        self.cancel.setEnabled(False);self.batch.setEnabled(True)
        self.unlock_batch()
        if not quiet:self.status.setText('已取消提取。')

    def invalidate_request(self):
        self.timer.stop();self.current_id=None;self.process=None;self.pending_payload=None
        self.cancel.setEnabled(False);self.batch.setEnabled(True)

    def save_result(self):
        if self.result is None:return
        try:
            if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，请重新打开井震对比')
            if not self.prefix.text().strip():raise ValueError('请填写保存命名前缀')
            well=next(w for w in self.owner.library.wells if w['name']==self.result['well'])
            refs,folder=save_curves(self.result,self.well_directory(well['name']),self.prefix.text(),[r['name'] for r in well['curves']])
            old=deepcopy(self.owner.library.wells)
            try:
                self.owner.library.receive([dict(name=self.result['well'],curves=refs)]);self.shell.persist_workspace()
            except Exception:
                self.owner.library.wells=old;self.owner.library.refresh();raise
            self.status.setText('已保存到井对象：'+str(folder))
            self.library=deepcopy(self.owner.library.wells)
        except Exception as exc:QMessageBox.warning(self,'无法保存提取曲线',str(exc))

    def export_data(self):
        if self.result is None:return
        path,_=QFileDialog.getSaveFileName(self,'导出井震对比数据','well_seismic_comparison.csv','CSV (*.csv)')
        if path:
            try:
                export_frame(self.result).to_csv(path,index=False,encoding='utf-8-sig')
                Path(path).with_suffix('.metadata.json').write_text(json.dumps(self.result,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8')
            except Exception as exc:QMessageBox.warning(self,'导出失败',str(exc))

    def export_image(self):
        path,_=QFileDialog.getSaveFileName(self,'导出当前对比图','well_seismic_comparison.png','PNG (*.png);;PDF (*.pdf);;SVG (*.svg)')
        if path:
            try:self.viewer.canvas.figure.savefig(path,dpi=300)
            except Exception as exc:QMessageBox.warning(self,'导出失败',str(exc))

    def finish_dialog(self):
        if getattr(self,'resources_closed',False):return
        self.resources_closed=True
        self.remember_state()
        if str(self.owner.project.path.resolve())==self.project_key:
            try:self.shell.persist_workspace()
            except Exception as exc:QMessageBox.warning(self,'对比设置未保存',str(exc))
        self.cancel_work();self.viewer.stop();self.temporary.cleanup()

    def closeEvent(self,event):
        self.finish_dialog();super().closeEvent(event)

    def done(self,code):
        self.finish_dialog();super().done(code)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,'controls_scroll'):return
        if self.extraction_only:
            self.controls_scroll.setMaximumHeight(16777215)
            self.split.setOrientation(Qt.Orientation.Horizontal)
            return
        narrow=self.width()<1050;orientation=Qt.Orientation.Vertical if narrow else Qt.Orientation.Horizontal
        if self.split.orientation()!=orientation:
            self.split.setOrientation(orientation)
            self.controls_scroll.setMaximumHeight(260 if narrow else 16777215)
            self.split.setSizes([240,max(300,self.height()-300)] if narrow else [420,max(550,self.width()-440)])
