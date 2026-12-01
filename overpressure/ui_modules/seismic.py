"""SeismicModuleUI controls and interactions."""
from PySide6.QtWidgets import QWidget, QFormLayout, QCheckBox, QSpinBox, QLabel, QPushButton, QMessageBox,QComboBox
from ..ui_style import Card
from ..config import UNITS

class SeismicModuleUI:
    def build_seismic(self):
        page = self.page("地震压力预测", "填写 Inline、Crossline 起止线号，预测矩形范围内已有的全部道（包含边界）；也可预测全体。按道分块计算，保留原始时间采样与道头，缺失交点不补道。")
        card=Card('预测模型与空间范围'); form = QFormLayout(card)
        self.seismic_model_choice = self.combo([]); form.addRow('项目模型', self.seismic_model_choice)
        self.seismic_bundle = self.path_field(form, "正式模型目录", directory=True)
        self.project_seismic_choices={}
        for kind,title in (('density','项目密度体'),('impedance','项目波阻抗体')):
            choice=QComboBox();choice.setMinimumContentsLength(12);choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            choice.addItem('请选择已导入的地震体','');choice.currentIndexChanged.connect(lambda _,k=kind:self.use_project_seismic_input(k))
            self.project_seismic_choices[kind]=choice;form.addRow(title,choice);self.actions.append(choice)
        self.project_seismic_summary=QLabel();self.project_seismic_summary.setWordWrap(True);form.addRow(self.project_seismic_summary)
        prediction_form=form
        self.seismic_time_depth_choice=QComboBox();self.seismic_time_depth_choice.addItem('请选择本次预测使用的时深关系','')
        self.seismic_time_depth_choice.setMinimumContentsLength(12);self.seismic_time_depth_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.seismic_time_depth_choice.currentIndexChanged.connect(self.update_seismic_time_depth)
        form.addRow('本次预测时深关系',self.seismic_time_depth_choice)
        self.seismic_time_depth_summary=QLabel('尚未选择，不自动使用默认公式。');self.seismic_time_depth_summary.setWordWrap(True);form.addRow(self.seismic_time_depth_summary)
        relation=QPushButton('查看 / 编辑所选关系');relation.clicked.connect(self.view_selected_seismic_time_depth);form.addRow(relation)
        self.actions.extend([self.seismic_time_depth_choice,relation])
        self.prediction_geometry_label = QLabel(); self.prediction_geometry_label.setWordWrap(True); form.addRow('输入地震线号范围',self.prediction_geometry_label)
        refresh = QPushButton('读取输入地震线号范围'); refresh.clicked.connect(self.refresh_seismic_geometry); form.addRow(refresh)
        self.prediction_range_edits = {}
        for key,label in [('inline_start','Inline 起始线号'),('inline_end','Inline 结束线号'),('crossline_start','Crossline 起始线号'),('crossline_end','Crossline 结束线号')]:
            edit=QSpinBox(); edit.setRange(-2147483648,2147483647); edit.setKeyboardTracking(False)
            self.prediction_range_edits[key]=edit; form.addRow(label,edit)
        self.block_traces = QSpinBox(); self.block_traces.setRange(1, 256); self.block_traces.setValue(32); form.addRow("每块道数（可按内存调整）", self.block_traces)
        page.addWidget(card)
        form = self.seismic_data_form
        self.den_unit = self.combo(list(UNITS["DEN"])); prediction_form.insertRow(3,"地震密度源单位", self.den_unit)
        self.ip_unit = self.combo(list(UNITS["Ip"])); prediction_form.insertRow(5,"地震波阻抗源单位", self.ip_unit)
        for unit in (self.den_unit,self.ip_unit):unit.setPlaceholderText('请确认源单位');unit.currentIndexChanged.connect(self.update_project_seismic_summary)
        self.actions.extend([self.den_unit,self.ip_unit])
        self.seismic_convention = self.combo(["twt", "owt"]); form.addRow("地震时间类型（双程 / 单程）", self.seismic_convention)
        advanced = QCheckBox("显示 SEG-Y 道头设置（兼容旧项目；已导入对象使用各自设置）"); self.seismic_data_layout.addWidget(advanced)
        header_widget = QWidget(); form = QFormLayout(header_widget); self.seismic_data_layout.addWidget(header_widget)
        header_widget.hide(); advanced.toggled.connect(header_widget.setVisible)
        self.seismic_data_layout.addStretch()
        self.header_edits = {}
        for key, title in (("inline", "Inline 道头位置"), ("crossline", "Crossline 道头位置"), ("x", "X 坐标道头位置"), ("y", "Y 坐标道头位置"), ("coordinate_scalar", "坐标缩放道头位置"), ("coordinate_units", "坐标单位道头位置")):
            edit = QSpinBox(); edit.setRange(1, 240); self.header_edits[key] = edit; form.addRow(title, edit)
        read_headers=QPushButton('读取输入地震线号范围');read_headers.clicked.connect(self.refresh_seismic_geometry)
        self.seismic_data_layout.insertWidget(self.seismic_data_layout.count()-1,read_headers)
        self.seismic_range_button=self.button(page, "开始自定义范围 SEG-Y 预测", self.predict_custom_range)
        self.seismic_full_button=self.button(page, "开始全体 SEG-Y 预测", lambda: self.start_task("predict-seismic", ["--bundle", self.seismic_bundle.text(), "--full", "--block-traces", str(self.block_traces.value())]))
        page.addStretch()

    def predict_custom_range(self):
        values={key:edit.value() for key,edit in self.prediction_range_edits.items()}
        if values['inline_start'] > values['inline_end'] or values['crossline_start'] > values['crossline_end']:
            QMessageBox.warning(self,'预测范围需要修改','Inline、Crossline 的起始线号必须小于或等于结束线号。'); return
        extra=['--bundle',self.seismic_bundle.text(),'--block-traces',str(self.block_traces.value())]
        for key,value in values.items():extra.extend(['--'+key.replace('_','-'),str(value)])
        self.start_task('predict-seismic',extra)

