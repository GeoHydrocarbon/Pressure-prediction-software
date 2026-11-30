"""Well/seismic comparison editor with isolated extraction and reusable tracks."""
from copy import deepcopy
from pathlib import Path
import codecs
import json
import tempfile
import numpy as np
from PySide6.QtCore import Qt, QTimer, QProcess, QProcessEnvironment
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,
    QPushButton,QListWidget,QListWidgetItem,QCheckBox,QDoubleSpinBox,QTableWidget,QTableWidgetItem,
    QSplitter,QWidget,QLineEdit,QFileDialog,QMessageBox,QScrollArea,QHeaderView)
from .well_curve_viewer import CurveViewer
from .runtime import worker_command, application_root
from .well_seismic import export_frame,save_curves
from .config import UNITS


class WellSeismicDialog(QDialog):
    def __init__(self,shell,well=''):
        super().__init__(shell.w);self.shell=shell;self.owner=shell.w
        self.setWindowTitle('井震曲线对比');self.resize(1250,820)
        self.result=None;self.process=None;self.buffer='';self.error='';self.completed=False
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
        left.addWidget(QLabel('井曲线（勾选后参与绘图）'))
        self.curves=QListWidget();self.curves.setMaximumHeight(150);left.addWidget(self.curves)
        left.addWidget(QLabel('地震属性（单位可修改；配对后计算地震－井差值）'))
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
        self.populate_well();self.table.itemChanged.connect(self.changed);self.buttons(False)
        from .ui_style import WindowBoundsGuard
        self.screen_guard=WindowBoundsGuard(self)

    def buttons(self,ready):
        for button in (self.save,self.export,self.image):button.setEnabled(ready)

    def populate_well(self,*_):
        self.timer.stop();self.cancel_work(quiet=True)
        well=next((w for w in self.library if w['name']==self.well.currentText()),{})
        self.curves.blockSignals(True);self.curves.clear()
        refs=[r for r in well.get('curves',[]) if r['name']!='Depth']
        for ref in refs:
            item=QListWidgetItem(ref['name']+' ['+ref.get('unit','')+']');item.setData(Qt.ItemDataRole.UserRole,ref)
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Checked if ref['name'] in ('Pp','Ip') else Qt.CheckState.Unchecked);self.curves.addItem(item)
        if self.curves.count() and not self.checked_curves():self.curves.item(0).setCheckState(Qt.CheckState.Checked)
        self.curves.blockSignals(False)
        self.relation.blockSignals(True);self.relation.clear();self.relation.addItem('请选择已导入的时深关系',None)
        for entry in self.relations:self.relation.addItem(entry['name'],entry['id'])
        index=self.relation.findData(well.get('time_depth_id'));self.relation.setCurrentIndex(max(0,index));self.relation.blockSignals(False)
        self.table.setRowCount(0)
        for number,source in enumerate(self.sources):
            self.table.insertRow(number);check=QTableWidgetItem();check.setFlags(Qt.ItemFlag.ItemIsEnabled|Qt.ItemFlag.ItemIsUserCheckable)
            check.setCheckState(Qt.CheckState.Checked if number==0 else Qt.CheckState.Unchecked);self.table.setItem(number,0,check)
            title=QTableWidgetItem(source.get('label',Path(source['path']).name));title.setFlags(Qt.ItemFlag.ItemIsEnabled);title.setToolTip(source['path']);self.table.setItem(number,1,title)
            unit=QLineEdit(source.get('unit',''));self.table.setCellWidget(number,2,unit);unit.textChanged.connect(self.changed)
            if Path(source['path']).is_dir():unit.setReadOnly(True)
            pair=QComboBox();pair.addItem('不计算差值','')
            physical=next((key for key,units in UNITS.items() if source.get('unit') in units),None)
            for ref in refs:
                suggested=physical is not None and ref.get('unit') in UNITS[physical]
                pair.addItem(ref['name']+('（建议同属性配对）' if suggested else ''),ref['name'])
            pair.setToolTip('按源单位提示同属性候选；请确认实际物理属性，再选择配对并勾选对应井曲线。')
            self.table.setCellWidget(number,3,pair);pair.currentIndexChanged.connect(self.changed)
        self.changed()

    def checked_curves(self):
        return [deepcopy(self.curves.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(self.curves.count()) if self.curves.item(i).checkState()==Qt.CheckState.Checked]

    def changed(self,*_):
        self.result=None;self.buttons(False);self.cancel_work(quiet=True);self.status.setText('参数已更新，等待提取。')
        if self.auto.isChecked():self.timer.start()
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

    def start(self):
        self.timer.stop();self.cancel_work(quiet=True);self.result=None;self.buttons(False)
        try:request=self.request();command=worker_command('overpressure.well_seismic')
        except Exception as exc:self.status.setText(str(exc));return
        self.error='';self.buffer='';self.stderr='';self.completed=False;self.decoder=codecs.getincrementaldecoder('utf-8')('replace')
        process=QProcess(self);self.process=process
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONIOENCODING','utf-8');process.setProcessEnvironment(env)
        process.setWorkingDirectory(str(application_root()));self.cancel.setEnabled(True);self.status.setText('正在读取井与地震属性…')
        process.started.connect(lambda:(process.write(json.dumps(request,ensure_ascii=False,allow_nan=False).encode('utf-8')),process.closeWriteChannel()))
        process.readyReadStandardOutput.connect(lambda:self.read_output(process))
        process.readyReadStandardError.connect(lambda:self.read_error(process))
        process.finished.connect(lambda code,*_:self.finished(process,code))
        process.errorOccurred.connect(lambda error:self.failed_start(process) if error==QProcess.ProcessError.FailedToStart else None)
        process.start(*command)

    def read_output(self,process):
        if process is not self.process:return
        self.buffer+=self.decoder.decode(bytes(process.readAllStandardOutput()))
        lines=self.buffer.split('\n');self.buffer=lines.pop()
        for line in lines:
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('event')=='stage':self.status.setText(event['message'])
            elif event.get('event')=='error':self.error=event['message']
            elif event.get('event')=='completed':self.completed=True

    def read_error(self,process):
        self.stderr=(self.stderr+bytes(process.readAllStandardError()).decode('utf-8',errors='replace'))[-4000:]

    def failed_start(self,process):
        if process is self.process:self.error=process.errorString();self.finished(process,1)

    def finished(self,process,code):
        if process is not self.process:return
        self.read_output(process);self.process=None;self.cancel.setEnabled(False);process.deleteLater()
        if code or not self.completed:self.status.setText('提取失败：'+(self.error or self.stderr or '后台未返回完整结果'));return
        try:self.result=json.loads(self.output.read_text(encoding='utf-8'));self.render();self.buttons(True)
        except Exception as exc:self.result=None;self.status.setText('结果读取失败：'+str(exc))

    def render(self,*_):
        if self.result is None:return
        axis=self.axis.currentData();self.viewer.axis_label='Depth (m)' if axis=='depth' else 'TWT (ms)'
        data=[dict(name=c['name'],well=self.result['well'],source=c['kind']+c['key'],column=c['key'],
            x=np.asarray(c['values'],float),z=np.asarray(c[axis],float),unit=c['unit'],points=c['points']) for c in self.result['curves']]
        old_names={d['name'] for d in self.viewer.datasets}
        custom=self.viewer.setting_rows() if self.viewer.mode.currentIndex()==2 else None
        self.viewer.render(data)
        if custom and {row['name'] for row in custom}=={d['name'] for d in data}:self.viewer.apply_plot_settings(custom)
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

    def cancel_work(self,*_,quiet=False):
        self.timer.stop();process=self.process;self.process=None
        if process is not None:
            process.blockSignals(True);process.kill();process.waitForFinished(1000);process.deleteLater()
        self.cancel.setEnabled(False)
        if not quiet:self.status.setText('已取消提取。')

    def save_result(self):
        if self.result is None:return
        try:
            if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，请重新打开井震对比')
            if not self.prefix.text().strip():raise ValueError('请填写保存命名前缀')
            well=next(w for w in self.owner.library.wells if w['name']==self.result['well'])
            refs,folder=save_curves(self.result,self.owner.project.resolve(self.owner.settings['output_dir'])/'well_seismic',self.prefix.text(),[r['name'] for r in well['curves']])
            old=deepcopy(self.owner.library.wells)
            try:
                self.owner.library.receive([dict(name=self.result['well'],curves=refs)]);self.shell.persist_workspace()
            except Exception:
                self.owner.library.wells=old;self.owner.library.refresh();raise
            self.status.setText('已保存到井对象：'+str(folder))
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

    def closeEvent(self,event):
        self.cancel_work(quiet=True);self.viewer.stop();self.temporary.cleanup();super().closeEvent(event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if not hasattr(self,'controls_scroll'):return
        narrow=self.width()<1050;orientation=Qt.Orientation.Vertical if narrow else Qt.Orientation.Horizontal
        if self.split.orientation()!=orientation:
            self.split.setOrientation(orientation)
            self.controls_scroll.setMaximumHeight(260 if narrow else 16777215)
            self.split.setSizes([240,max(300,self.height()-300)] if narrow else [420,max(550,self.width()-440)])
