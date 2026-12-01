"""An explicit, persisted selection for each seismic prediction workflow."""
from copy import deepcopy
from PySide6.QtCore import Qt
from .config import Project
from .time_depth import TimeDepth


def describe(config):
    convention='双程' if config.get('time_convention')=='twt' else '单程'
    if config.get('method')=='table':body='时深表：'+config.get('table_file','')
    else:body='公式系数（常数、一次、二次、三次）：'+', '.join(map(str,config.get('coefficients',[])))
    text=body+f"\n时间：{config.get('time_unit','')}（{convention}）；深度：{config.get('depth_unit','')}"
    if config.get('method')=='polynomial' and config.get('coefficients')==[0.,1000.] and config.get('time_unit')=='s' and config.get('depth_unit')=='m' and config.get('time_convention')=='twt':
        text+='\n参数与软件初始示例相同，请确认已按工区标定。'
    return text


class SeismicTimeDepthUI:
    def time_depth_editor_changed(self,*_):
        if not hasattr(self,'shell'):return
        origin=getattr(self.shell,'editing_time_depth_id',None)
        if origin and self.seismic_time_depth_choice.currentData()==origin:
            self.seismic_time_depth_choice.setCurrentIndex(0)
            self.status.setText('时深参数已编辑，请保存检查，再为地震预测重新选择关系。')

    def refresh_seismic_time_depth_choices(self,selected=None):
        if not hasattr(self,'shell'):return
        choice=self.seismic_time_depth_choice
        selected=choice.currentData() if selected is None else selected
        relations=self.shell.time_depth_relations
        counts={e['name']:sum(other['name']==e['name'] for other in relations) for e in relations}
        entries=[('请选择本次预测使用的时深关系','')]+[(e['name']+(' ['+e['id'][:6]+']' if counts[e['name']]>1 else ''),e['id']) for e in relations]
        if entries!=[(choice.itemText(i),choice.itemData(i)) for i in range(choice.count())]:
            choice.blockSignals(True);choice.clear()
            for label,ident in entries:choice.addItem(label,ident)
            for i,entry in enumerate(relations,1):choice.setItemData(i,describe(entry['config']),Qt.ItemDataRole.ToolTipRole)
            choice.blockSignals(False)
        choice.blockSignals(True);choice.setCurrentIndex(max(0,choice.findData(selected or '')));choice.blockSignals(False)
        self.update_seismic_time_depth()

    def update_seismic_time_depth(self,*_):
        ident=self.seismic_time_depth_choice.currentData()
        entry=next((e for e in getattr(getattr(self,'shell',None),'time_depth_relations',[]) if e['id']==ident),None)
        text=describe(entry['config']) if entry else '尚未选择。请先加载/保存时深关系，再在此明确选择；不会自动使用当前编辑框或默认公式。'
        self.seismic_time_depth_summary.setText(text);self.seismic_time_depth_summary.setToolTip(text)

    def selected_seismic_time_depth(self):
        ident=self.seismic_time_depth_choice.currentData()
        entry=next((e for e in self.shell.time_depth_relations if e['id']==ident),None)
        if entry is None:raise ValueError('请在地震压力预测界面明确选择本次使用的时深关系。')
        config=deepcopy(entry['config']);TimeDepth(Project(self.project.path,{'time_depth':config}))
        if config['time_convention']!=self.seismic_convention.currentText():
            raise ValueError('所选时深关系与输入地震的单/双程时间类型不一致，请核对后重新选择。')
        return config,entry['id'],entry['name']

    def view_selected_seismic_time_depth(self):
        ident=self.seismic_time_depth_choice.currentData()
        if ident:self.shell.open_saved_time_depth(ident)
        else:self.shell.open_time_depth()
