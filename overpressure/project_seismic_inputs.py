"""Bind prediction roles to project SEG-Y objects without re-importing files."""
from copy import deepcopy
from pathlib import Path
from .config import UNITS
from .volume_reader import stamp


DEFAULT_SEISMIC_HEADERS = dict(
    inline=189,
    crossline=193,
    x=181,
    y=185,
    coordinate_scalar=71,
    coordinate_units=89,
)


class ProjectSeismicInputsUI:
    def seismic_entry_headers(self, entry):
        """Return complete header byte mapping for a seismic entry without crashing on legacy records."""
        base = dict(DEFAULT_SEISMIC_HEADERS)
        cfg_headers = self.settings.get('seismic', {}).get('header_fields') if hasattr(self, 'settings') else None
        if isinstance(cfg_headers, dict):
            base.update(cfg_headers)
        if isinstance(entry, dict):
            preflight_h = (entry.get('preflight') or {}).get('headers') if isinstance(entry.get('preflight'), dict) else None
            if isinstance(preflight_h, dict):
                base.update(preflight_h)
            entry_h = entry.get('headers')
            if isinstance(entry_h, dict):
                base.update(entry_h)
        return base

    def project_seismic_entry(self,path):
        if not path or not hasattr(self,'shell'):return None
        key=self.project.resolve(path)
        return next((e for e in self.shell.extra_volumes if self.project.resolve(e['path'])==key),None)

    def refresh_project_seismic_inputs(self):
        if not hasattr(self,'shell'):return
        for kind,edit in (('density',self.den_path),('impedance',self.ip_path)):
            combo=self.project_seismic_choices[kind];path=edit.text().strip()
            entries=[('请选择已导入的'+('密度体' if kind=='density' else '波阻抗体'),'')]
            entries += [(e.get('label',Path(e['path']).name),str(self.project.resolve(e['path']))) for e in self.shell.extra_volumes]
            current=str(self.project.resolve(path)) if path else ''
            if current and current not in [p for _,p in entries]:entries.append(('旧项目输入 · '+Path(path).name,current))
            combo.blockSignals(True)
            if entries!=[(combo.itemText(i),combo.itemData(i)) for i in range(combo.count())]:
                combo.clear()
                for label,p in entries:combo.addItem(label,p);combo.setItemData(combo.count()-1,p,Qt.ItemDataRole.ToolTipRole)
            combo.setCurrentIndex(max(0,combo.findData(current)));combo.blockSignals(False)

    def use_project_seismic_input(self,kind):
        path=self.project_seismic_choices[kind].currentData() or ''
        edit,unit,physical=(self.den_path,self.den_unit,'DEN') if kind=='density' else (self.ip_path,self.ip_unit,'Ip')
        edit.setText(path)
        entry=self.project_seismic_entry(path)
        if entry:
            entry_headers=self.seismic_entry_headers(entry)
            known=entry.get('unit','')
            saved=self.settings.get('seismic',{}).get('source_bindings',{}).get(kind,{})
            if known not in UNITS[physical] and saved.get('path')==path and saved.get('headers')==entry_headers:known=saved.get('unit','')
            unit.setCurrentIndex(unit.findText(known) if known in UNITS[physical] else -1)
            convention=entry.get('time_convention','twt')
            self.seismic_convention.setCurrentText(convention)
        self.update_project_seismic_summary()

    def update_project_seismic_summary(self,*_):
        if not hasattr(self,'project_seismic_summary'):return
        lines=[]
        for kind,edit,unit in (('density',self.den_path,self.den_unit),('impedance',self.ip_path,self.ip_unit)):
            entry=self.project_seismic_entry(edit.text().strip())
            if entry:
                h=self.seismic_entry_headers(entry)
                suffix='（缺道头记录，暂按项目默认）' if not isinstance(entry.get('headers'),dict) else ''
                lines.append(('密度' if kind=='density' else '波阻抗')+f"：Inline 字节 {h['inline']} / Crossline 字节 {h['crossline']}；{entry.get('time_convention','twt')}；源单位：{unit.currentText() or '待确认'}{suffix}")
        self.project_seismic_summary.setText('\n'.join(lines) or '直接选用项目中已导入的属性体，无需再次浏览文件；若源单位未自动匹配请手动确认。')

    def collect_project_seismic_inputs(self,cfg):
        seismic=cfg['seismic'];bindings={};headers={};conventions=[]
        for kind,physical in (('density','DEN'),('impedance','Ip')):
            path=seismic[kind+'_file'];entry=self.project_seismic_entry(path)
            if not path:raise ValueError('请选择项目'+('密度体' if kind=='density' else '波阻抗体'))
            if seismic[kind+'_unit'] not in UNITS[physical]:raise ValueError('请明确确认'+('密度' if kind=='density' else '波阻抗')+'源单位，不能使用 Amplitude 代替物理单位。')
            if entry:
                entry_headers=self.seismic_entry_headers(entry)
                preflight=entry.get('preflight') if isinstance(entry.get('preflight'),dict) else None
                if preflight and (preflight.get('stamp')!=stamp(self.project.resolve(path)) or preflight.get('headers')!=entry_headers):
                    raise ValueError(Path(path).name+' 已改变，请从项目栏打开地震属性，重新预检后再预测。')
                headers[kind]=deepcopy(entry_headers);conventions.append(entry.get('time_convention','twt'))
                bindings[kind]=dict(path=str(self.project.resolve(path)),unit=seismic[kind+'_unit'],headers=deepcopy(entry_headers),time_convention=entry.get('time_convention','twt'))
            else:
                headers[kind]=deepcopy(seismic['header_fields']);conventions.append(seismic['time_convention'])
        if len(set(conventions))!=1:raise ValueError('密度体与波阻抗体的单/双程时间类型不一致，请先核对项目对象设置。')
        if self.project.resolve(seismic['density_file'])==self.project.resolve(seismic['impedance_file']):raise ValueError('密度体与波阻抗体不能选择同一个文件，请分别指定对应的物理属性体。')
        seismic.update(input_headers=headers,header_fields=deepcopy(headers['density']),time_convention=conventions[0],source_bindings=bindings)


from PySide6.QtCore import Qt
