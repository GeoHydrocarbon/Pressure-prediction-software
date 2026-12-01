"""Create data objects first; plotting is a separate project operation."""
from copy import deepcopy
from pathlib import Path
import codecs
import json
import tempfile

from PySide6.QtCore import QProcess,QProcessEnvironment
from PySide6.QtWidgets import (QDialog,QVBoxLayout,QFormLayout,QLabel,QLineEdit,QComboBox,
    QDoubleSpinBox,QSpinBox,QCheckBox,QPushButton,QHBoxLayout,QScrollArea,QWidget)

from .runtime import worker_command,application_root
from .ui_style import WindowBoundsGuard
from .plane_attribute import STATISTICS


class PlaneAttributeDialog(QDialog):
    def __init__(self,shell,source_path=''):
        super().__init__(shell.w);self.shell=shell;self.owner=shell.w;self.project_key=str(self.owner.project.path.resolve())
        self.setWindowTitle('提取平面属性');self.resize(710,760)
        self.process=None;self.closing=False;self.temporary=tempfile.TemporaryDirectory(prefix='pressure_plane_')
        self.output=Path(self.temporary.name)/'result.json';self.cancel_file=Path(self.temporary.name)/'cancel'
        self.sources=shell.map_sources();self.horizons=self.owner.catalog.horizon_configs();self.operation=None
        layout=QVBoxLayout(self);body=QWidget();form=QFormLayout(body);self.form=form
        self.name=QLineEdit('平面属性');form.addRow('成果名称',self.name)
        self.source=QComboBox()
        for item in self.sources:self.source.addItem(item.get('label',Path(item['path']).name),item)
        if source_path:
            for i,item in enumerate(self.sources):
                if str(Path(item['path']).resolve())==str(Path(source_path).resolve()):self.source.setCurrentIndex(i)
        form.addRow('项目地震体',self.source)
        self.unit=QLineEdit();form.addRow('源单位',self.unit)
        self.mode=QComboBox();self.mode.addItem('固定时间平面','time');self.mode.addItem('沿层位平面','horizon');form.addRow('提取类型',self.mode)
        self.time=self.number(-1e9,1e9,0);form.addRow('固定时间（ms）',self.time)
        self.horizon=QComboBox()
        for config in self.horizons:self.horizon.addItem(config.get('display_name',Path(config['path']).name),config)
        form.addRow('项目层位文件',self.horizon)
        self.horizon_name=QComboBox();form.addRow('层位名称',self.horizon_name)
        self.range_on=QCheckBox('限制 Inline / Crossline 范围');form.addRow(self.range_on)
        self.bounds=[]
        for title in ('Inline 起始','Inline 结束','Crossline 起始','Crossline 结束'):
            edit=QSpinBox();edit.setRange(-2147483648,2147483647);edit.setEnabled(False);self.bounds.append(edit);form.addRow(title,edit)
        self.range_on.toggled.connect(lambda on:[edit.setEnabled(on) for edit in self.bounds])
        self.range_on.toggled.connect(self.range_changed)
        self.window=self.number(0,50,0);form.addRow('居中时间窗总宽（ms）',self.window)
        self.statistic=QComboBox()
        for key,title in STATISTICS.items():self.statistic.addItem(title,key)
        form.addRow('窗口统计方式',self.statistic)
        self.fraction=self.number(.01,100,100);self.fraction.setSuffix(' %');form.addRow('至少有效采样比例',self.fraction)
        self.shift=self.number(-1e9,1e9,0);self.increment=self.number(-1e9,1e9,1)
        form.addRow('起始偏移（ms）',self.shift);form.addRow('平面间隔（ms）',self.increment)
        self.count=QSpinBox();self.count.setRange(1,256);form.addRow('平面数量',self.count)
        self.count.valueChanged.connect(lambda value:self.form.setRowVisible(self.increment,value>1))
        self.hint=QLabel();self.hint.setWordWrap(True);form.addRow(self.hint)
        note=QLabel('时间、窗口和偏移均使用所选地震体的单/双程时间。窗口为 0 时，在相邻有效样点间取值；窗口大于 0 时统计窗口内原始样点。缺失位置留空，不做空间补值。')
        note.setWordWrap(True);form.addRow(note)
        scroll=QScrollArea();self.scroll=scroll;scroll.setWidgetResizable(True);scroll.setWidget(body);layout.addWidget(scroll)
        row=QHBoxLayout();self.run=QPushButton('提取并保存成果');self.cancel=QPushButton('取消提取');self.cancel.setEnabled(False)
        row.addWidget(self.run);row.addWidget(self.cancel);layout.addLayout(row)
        self.status=QLabel('提取完成后，成果出现在左侧“平面属性”；拖到底图显示。');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.run.clicked.connect(self.start);self.cancel.clicked.connect(self.cancel_work)
        self.source.currentIndexChanged.connect(self.source_changed);self.mode.currentIndexChanged.connect(self.mode_changed);self.horizon.currentIndexChanged.connect(self.load_names)
        self.window.valueChanged.connect(self.window_changed)
        self.source_changed();self.mode_changed();self.window_changed();self.range_changed(False);self.form.setRowVisible(self.increment,False);self.guard=WindowBoundsGuard(self)

    @staticmethod
    def number(low,high,value):
        edit=QDoubleSpinBox();edit.setRange(low,high);edit.setDecimals(3);edit.setValue(value);edit.setKeyboardTracking(False);return edit

    def source_changed(self,*_):
        config=deepcopy(self.source.currentData() or {})
        if config.get('path') and Path(config['path']).is_dir():
            try:
                report=json.loads((Path(config['path'])/'result.json').read_text(encoding='utf-8'))
                config['unit']='MPa';config['time_convention']=report['project']['seismic']['time_convention']
                if report.get('predicted_time_range_seconds'):self.time.setValue(sum(report['predicted_time_range_seconds'])/2*1000)
                self.source.setItemData(self.source.currentIndex(),config)
            except (OSError,ValueError,KeyError):pass
        self.unit.setText(config.get('unit',''))
        self.unit.setReadOnly(Path(config.get('path','')).is_dir())
        pre=config.get('preflight',{});bounds=pre.get('inline',[])+pre.get('crossline',[])
        if len(bounds)==4:
            for edit,value in zip(self.bounds,bounds):edit.setValue(int(value))
        if pre.get('time_range'):self.time.setValue(sum(pre['time_range'])/2)
        panel=self.shell.workspace.map
        if panel.metadata and panel.metadata.get('path')==config.get('path'):self.time.setValue(panel.time.value())
        convention=config.get('time_convention','twt')
        self.hint.setText('当前时间类型：'+('双程时间 TWT' if convention=='twt' else '单程时间 OWT')+'；平面保存完整实际道取值，底图显示时按需抽稀。')

    def window_changed(self,*_):
        self.statistic.setEnabled(self.window.value()>0);self.fraction.setEnabled(self.window.value()>0)
        self.form.setRowVisible(self.statistic,self.window.value()>0);self.form.setRowVisible(self.fraction,self.window.value()>0)

    def range_changed(self,on):
        for edit in self.bounds:self.form.setRowVisible(edit,on)

    def mode_changed(self,*_):
        horizon=self.mode.currentData()=='horizon';self.time.setEnabled(not horizon);self.horizon.setEnabled(horizon);self.horizon_name.setEnabled(horizon)
        self.form.setRowVisible(self.time,not horizon);self.form.setRowVisible(self.horizon,horizon);self.form.setRowVisible(self.horizon_name,horizon)
        if horizon:self.load_names()

    def load_names(self,*_):
        if self.mode.currentData()!='horizon' or self.process is not None:return
        config=self.horizon.currentData();self.horizon_name.clear()
        if not config:self.status.setText('请先从项目对象导入层位文件。');return
        known=[entry['name'] for entry in self.owner.slices.horizon_entries.values() if str(Path(entry['source']).resolve())==str(Path(config['path']).resolve())]
        if known:self.horizon_name.addItems(list(dict.fromkeys(known)));return
        self.launch(dict(operation='horizon_names',horizon=config))

    def request(self):
        if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，请重新打开提取窗口')
        if not self.source.currentData():raise ValueError('请先导入项目地震体')
        request=dict(name=self.name.text().strip(),source=deepcopy(self.source.currentData()),unit=self.unit.text().strip(),mode=self.mode.currentData(),
            time_ms=self.time.value(),window_ms=self.window.value(),statistic=self.statistic.currentData(),min_valid_fraction=self.fraction.value()/100,
            start_shift_ms=self.shift.value(),increment_ms=self.increment.value(),count=self.count.value(),output_dir=str(self.owner.project.resolve(self.owner.settings['output_dir'])/'plane_attributes'))
        if not request['name']:raise ValueError('请填写成果名称')
        if self.range_on.isChecked():request['line_range']=[edit.value() for edit in self.bounds]
        if request['mode']=='horizon':
            if not self.horizon.currentData() or not self.horizon_name.currentText():raise ValueError('请选择已导入的层位及名称')
            request.update(horizon=deepcopy(self.horizon.currentData()),horizon_name=self.horizon_name.currentText())
        return request

    def start(self):
        if self.process is not None:return
        try:self.launch(self.request())
        except Exception as exc:self.status.setText(str(exc))

    def export_existing(self,path,target):
        self.setWindowTitle('导出平面数据');self.scroll.hide();self.run.hide();self.resize(650,190)
        self.launch(dict(operation='export',plane_path=str(path),target=str(target)))

    def launch(self,request):
        if self.cancel_file.exists():self.cancel_file.unlink()
        request=dict(request,output_file=str(self.output),cancel_file=str(self.cancel_file));self.operation=request.get('operation','extract')
        self.error='';self.buffer='';self.completed=False;self.decoder=codecs.getincrementaldecoder('utf-8')('replace')
        proc=QProcess(self);self.process=proc;self.run.setEnabled(False);self.cancel.setEnabled(True)
        for widget in (self.source,self.horizon,self.mode):widget.setEnabled(False)
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONIOENCODING','utf-8');proc.setProcessEnvironment(env);proc.setWorkingDirectory(str(application_root()))
        proc.started.connect(lambda:(proc.write(json.dumps(request,ensure_ascii=False).encode('utf-8')),proc.closeWriteChannel()))
        proc.readyReadStandardOutput.connect(lambda:self.read_output(proc));proc.finished.connect(lambda code,*_:self.finished(proc,code))
        proc.errorOccurred.connect(lambda error:self.finished(proc,1) if error==QProcess.ProcessError.FailedToStart else None)
        proc.start(*worker_command('overpressure.plane_attribute'))

    def read_output(self,proc):
        if proc is not self.process:return
        self.buffer+=self.decoder.decode(bytes(proc.readAllStandardOutput()))
        lines=self.buffer.split('\n');self.buffer=lines.pop()
        for line in lines:
            try:event=json.loads(line)
            except ValueError:continue
            if event.get('event')=='stage':self.status.setText(event['message'])
            elif event.get('event')=='error':self.error=event['message']
            elif event.get('event')=='completed':self.completed=True

    def finished(self,proc,code):
        if proc is not self.process:return
        self.read_output(proc);stderr=bytes(proc.readAllStandardError()).decode('utf-8',errors='replace')
        self.process=None;proc.deleteLater();self.run.setEnabled(True);self.cancel.setEnabled(False);self.source.setEnabled(True);self.mode.setEnabled(True)
        self.horizon.setEnabled(self.mode.currentData()=='horizon')
        if code or not self.completed:self.status.setText('未完成：'+(self.error or stderr or proc.errorString()));return
        try:
            result=json.loads(self.output.read_text(encoding='utf-8'))
            if self.operation=='horizon_names':self.horizon_name.addItems(result['names']);self.status.setText('已读取层位名称。');return
            if self.operation=='export':self.status.setText('已导出完整平面数据：'+result['csv']);return
            if str(self.owner.project.path.resolve())!=self.project_key:raise ValueError('项目已切换，未登记成果')
            self.shell.register_planes(result['planes'])
            invalid=sum(item.get('valid_points',1)==0 for item in result['planes'])
            self.status.setText(f'已保存 {len(result["planes"])} 个平面。拖动左侧“平面属性”对象到底图即可显示。'+(f'其中 {invalid} 个平面没有有效值，请检查时间和覆盖范围。' if invalid else ''))
        except Exception as exc:self.status.setText('成果登记失败：'+str(exc))

    def cancel_work(self):
        if self.process is not None:self.cancel_file.write_text('cancel',encoding='ascii');self.status.setText('正在取消提取…');self.cancel.setEnabled(False)

    def stop(self):
        if self.process is not None:
            proc=self.process;self.process=None;proc.blockSignals(True);proc.kill();proc.waitForFinished(1000);proc.deleteLater()
        self.temporary.cleanup()

    def closeEvent(self,event):self.stop();super().closeEvent(event)
    def done(self,code):self.stop();super().done(code)
