"""Map display layers refer to saved planes, never to source SEG-Y handles."""
from collections import OrderedDict
from pathlib import Path
import json
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QListWidget,QListWidgetItem,QComboBox,
    QDoubleSpinBox,QCheckBox,QPushButton,QLabel,QDialog,QDialogButtonBox)
from .flow_layout import FlowLayout
from .plane_attribute import load_preview


class PlaneLayers:
    def init_plane_layers(self,layout):
        self.plane_layers=[];self.plane_cache=OrderedDict();self.updating_layers=False
        self.plane_controls=QWidget();box=QVBoxLayout(self.plane_controls);box.setProperty('preserveMargins',True);box.setContentsMargins(0,0,0,0);box.setSpacing(3)
        header=QHBoxLayout();header.addWidget(QLabel('平面属性图层'),1);self.layer_style_button=QPushButton('图层样式与顺序…');header.addWidget(self.layer_style_button);box.addLayout(header)
        self.layer_list=QListWidget();self.layer_list.setMaximumHeight(54);box.addWidget(self.layer_list)
        self.style_dialog=QDialog(self);self.style_dialog.setWindowTitle('平面图层样式');self.style_dialog.resize(620,250)
        style_layout=QVBoxLayout(self.style_dialog);self.style_caption=QLabel();self.style_caption.setWordWrap(True);style_layout.addWidget(self.style_caption)
        row=FlowLayout();style_layout.addLayout(row)
        self.layer_cmap=QComboBox();self.layer_cmap.addItems(['viridis','turbo','coolwarm','gray','jet','plasma']);row.addWidget(self.layer_cmap)
        self.layer_alpha=QDoubleSpinBox();self.layer_alpha.setRange(0,1);self.layer_alpha.setSingleStep(.1);self.layer_alpha.setValue(1);self.layer_alpha.setPrefix('不透明度 ');row.addWidget(self.layer_alpha)
        self.layer_auto=QCheckBox('自动色标');self.layer_auto.setChecked(True);row.addWidget(self.layer_auto)
        self.layer_auto.setToolTip('根据显示样点的 1%～99% 分位设置色标；成果数据不截断。关闭后可手动指定范围。')
        self.layer_low=QDoubleSpinBox();self.layer_high=QDoubleSpinBox()
        for edit in (self.layer_low,self.layer_high):edit.setRange(-1e20,1e20);edit.setDecimals(6);edit.setKeyboardTracking(False);row.addWidget(edit)
        for label,callback in [('上移',lambda:self.move_plane(-1)),('下移',lambda:self.move_plane(1)),('移除显示',self.remove_current_plane)]:
            button=QPushButton(label);button.clicked.connect(callback);row.addWidget(button)
        self.layer_low.setPrefix('最小 ');self.layer_high.setPrefix('最大 ')
        close=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);close.rejected.connect(self.style_dialog.hide);style_layout.addWidget(close)
        self.layer_style_button.clicked.connect(self.style_dialog.show)
        from .ui_style import WindowBoundsGuard
        self.style_dialog.screen_guard=WindowBoundsGuard(self.style_dialog)
        layout.addWidget(self.plane_controls);self.plane_controls.hide()
        self.layer_list.currentRowChanged.connect(self.select_plane);self.layer_list.itemChanged.connect(self.check_plane)
        for signal in (self.layer_cmap.currentTextChanged,self.layer_alpha.valueChanged,self.layer_auto.toggled,self.layer_low.valueChanged,self.layer_high.valueChanged):signal.connect(self.style_plane)

    def plane_preview(self,path):
        path=str(Path(path).resolve())
        # load_preview verifies small-file stamps on every explicit open.
        if path in self.plane_cache:
            from .volume_reader import stamp
            meta,_=self.plane_cache[path];folder=Path(path)
            if stamp(folder/'values.npy')!=meta.get('_display_value_stamp',meta['files']['values.npy']):self.plane_cache.pop(path)
        if path not in self.plane_cache:self.plane_cache[path]=load_preview(path)
        self.plane_cache.move_to_end(path)
        while len(self.plane_cache)>8:self.plane_cache.popitem(last=False)
        return self.plane_cache[path]

    def planes_have_xy(self):
        for layer in self.plane_layers:
            try:
                if self.plane_preview(layer['path'])[0]['xy_available']:return True
            except (OSError,ValueError,KeyError):continue
        return False

    def add_plane(self,record):
        path=str(self.owner.project.resolve(record['path']))
        meta,data=load_preview(path);self.plane_cache[path]=(meta,data)
        while len(self.plane_cache)>8:self.plane_cache.popitem(last=False)
        existing=next((i for i,layer in enumerate(self.plane_layers) if layer['path']==path),None)
        if existing is not None:
            self.layer_list.setCurrentRow(existing);self.layer_list.item(existing).setCheckState(Qt.CheckState.Checked);return
        if sum(layer['checked'] for layer in self.plane_layers)>=8:raise ValueError('底图最多同时显示 8 个平面，请先关闭部分图层显示')
        layer=dict(path=path,name=record.get('name',meta['name']),checked=True,cmap='viridis',alpha=1.,auto=True,low=None,high=None)
        self.plane_layers.insert(0,layer)
        if not self.metadata:
            self.coordinates.blockSignals(True);self.coordinates.model().item(1).setEnabled(meta['xy_available']);self.coordinates.setCurrentIndex(1 if meta['xy_available'] else 0);self.coordinates.blockSignals(False)
        if self.coordinates.currentData()=='xy' and not meta['xy_available']:
            self.plane_layers.remove(layer);raise ValueError('该平面没有有效 XY 坐标，请切换线号底图或在单独窗口查看')
        self.rebuild_plane_list();self.draw_map();self.status.setText('已显示平面：'+layer['name']+'；拖入其它平面可叠加，数据不会重新提取。');self.schedule_layer_save()

    def schedule_layer_save(self):
        shell=getattr(self.owner,'shell',None)
        if shell and hasattr(shell,'view_save_timer'):shell.view_save_timer.start()

    def rebuild_plane_list(self):
        self.updating_layers=True;self.layer_list.clear()
        for layer in self.plane_layers:
            item=QListWidgetItem(layer['name']);item.setData(Qt.ItemDataRole.UserRole,layer['path']);item.setToolTip(layer['path'])
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Checked if layer['checked'] else Qt.CheckState.Unchecked);self.layer_list.addItem(item)
        self.updating_layers=False;self.plane_controls.setVisible(bool(self.plane_layers))
        row_height=max(24,self.layer_list.sizeHintForRow(0))
        self.layer_list.setFixedHeight(min(3,max(1,len(self.plane_layers)))*row_height+2*self.layer_list.frameWidth()+4)
        if not self.plane_layers:self.style_dialog.hide()
        if self.plane_layers:self.layer_list.setCurrentRow(0)

    def select_plane(self,index):
        if self.updating_layers or not 0<=index<len(self.plane_layers):return
        layer=self.plane_layers[index];self.updating_layers=True
        self.layer_cmap.setCurrentText(layer['cmap']);self.layer_alpha.setValue(layer['alpha']);self.layer_auto.setChecked(layer['auto'])
        try:meta,data=self.plane_preview(layer['path'])
        except (OSError,ValueError,KeyError) as exc:self.updating_layers=False;self.status.setText('图层不可用：'+str(exc));return
        values=data['values'];finite=values[np.isfinite(values)]
        self.style_caption.setText(layer['name']+' ['+meta['unit']+']；列表上方的图层优先显示。')
        low,high=np.quantile(finite,[.01,.99]) if len(finite) else (0.,1.)
        self.layer_low.setValue(layer['low'] if layer['low'] is not None else float(low));self.layer_high.setValue(layer['high'] if layer['high'] is not None else float(high))
        self.layer_low.setEnabled(not layer['auto']);self.layer_high.setEnabled(not layer['auto']);self.updating_layers=False
        self.draw_map(preserve=True)

    def check_plane(self,item):
        if self.updating_layers:return
        index=self.layer_list.row(item);layer=self.plane_layers[index]
        checked=item.checkState()==Qt.CheckState.Checked
        if checked and sum(row['checked'] for row in self.plane_layers)>=8 and not layer['checked']:
            self.updating_layers=True;item.setCheckState(Qt.CheckState.Unchecked);self.updating_layers=False;self.status.setText('最多同时显示 8 个平面。');return
        layer['checked']=checked;self.draw_map(preserve=True);self.schedule_layer_save()

    def style_plane(self,*_):
        index=self.layer_list.currentRow()
        if self.updating_layers or not 0<=index<len(self.plane_layers):return
        layer=self.plane_layers[index]
        if not self.layer_auto.isChecked() and self.layer_low.value()>=self.layer_high.value():self.status.setText('色标最小值必须小于最大值。');return
        layer.update(cmap=self.layer_cmap.currentText(),alpha=self.layer_alpha.value(),auto=self.layer_auto.isChecked(),low=self.layer_low.value(),high=self.layer_high.value())
        self.layer_low.setEnabled(not layer['auto']);self.layer_high.setEnabled(not layer['auto']);self.draw_map(preserve=True);self.schedule_layer_save()

    def move_plane(self,direction):
        index=self.layer_list.currentRow();other=index+direction
        if not 0<=index<len(self.plane_layers) or not 0<=other<len(self.plane_layers):return
        self.plane_layers[index],self.plane_layers[other]=self.plane_layers[other],self.plane_layers[index]
        self.rebuild_plane_list();self.layer_list.setCurrentRow(other);self.draw_map(preserve=True);self.schedule_layer_save()

    def remove_current_plane(self):
        index=self.layer_list.currentRow()
        if 0<=index<len(self.plane_layers):self.remove_plane_path(self.plane_layers[index]['path'])

    def remove_plane_path(self,path):
        path=str(Path(path).resolve());self.plane_layers=[layer for layer in self.plane_layers if layer['path'].casefold()!=path.casefold()]
        for key in list(self.plane_cache):
            if key.casefold()==path.casefold():self.plane_cache.pop(key,None)
        self.rebuild_plane_list();self.draw_map(preserve=True);self.schedule_layer_save()

    def draw_plane_layers(self):
        image=None;label='';active_image=None;active_label='';footprint=False;xy=self.coordinates.currentData()=='xy'
        selected=self.layer_list.currentRow();active=self.plane_layers[selected]['path'] if 0<=selected<len(self.plane_layers) else ''
        base_signature=(self.metadata or {}).get('spatial_signature')
        for order,layer in enumerate(reversed(self.plane_layers)):
            if not layer['checked']:continue
            try:meta,data=self.plane_preview(layer['path'])
            except Exception as exc:self.status.setText('平面读取失败：'+str(exc));continue
            if xy and not meta['xy_available']:continue
            if not xy and not base_signature:base_signature=meta['spatial_signature']
            if not xy and base_signature and base_signature!=meta['spatial_signature']:
                self.status.setText('线号底图的几何与平面不同，请使用相同源几何或 XY 底图。');continue
            finite=data['values'][np.isfinite(data['values'])]
            if not self.geometry and not footprint:
                self.ax.scatter(data['x'] if xy else data['crossline'],data['y'] if xy else data['inline'],s=2,c='#c7d1d8',linewidths=0,rasterized=True,zorder=1)
                footprint=True
            if not len(finite):continue
            low,high=np.quantile(finite,[.01,.99]) if layer['auto'] and len(finite) else (layer['low'] if layer['low'] is not None else 0,layer['high'] if layer['high'] is not None else 1)
            if low>=high:high=low+max(1.,abs(low)*.01)
            artist=self.ax.scatter(data['x'] if xy else data['crossline'],data['y'] if xy else data['inline'],c=data['values'],
                cmap=layer['cmap'],vmin=low,vmax=high,alpha=layer['alpha'],s=9,marker='s',linewidths=0,rasterized=True,zorder=2+order*.05)
            image=artist;label=layer['name']+' ['+meta['unit']+']'
            if layer['path']==active:active_image=artist;active_label=label
        if active_image is not None:image=active_image;label=active_label
        if image is not None:self.figure.colorbar(image,ax=self.ax,label=label)

    def restore_plane_layers(self,layers):
        self.plane_layers=[];self.plane_cache.clear()
        for layer in layers:
            try:
                self.plane_preview(layer['path']);item=dict(layer)
                known=next((r for r in getattr(self.owner.shell,'plane_attributes',[]) if r['path']==layer['path']),None)
                if known:item['name']=known['name']
                else:continue
                if sum(r['checked'] for r in self.plane_layers)>=8:item['checked']=False
                self.plane_layers.append(item)
            except (OSError,ValueError,KeyError):continue
        if self.plane_layers and not self.metadata:
            can_xy=self.planes_have_xy()
            preferred=getattr(self.owner.shell,'saved_map_state',{}).get('coordinates','xy')
            self.coordinates.blockSignals(True);self.coordinates.model().item(1).setEnabled(can_xy);self.coordinates.setCurrentIndex(1 if can_xy and preferred=='xy' else 0);self.coordinates.blockSignals(False)
        self.rebuild_plane_list();self.draw_map()
