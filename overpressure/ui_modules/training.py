"""TrainingModuleUI controls and interactions."""
from PySide6.QtWidgets import QWidget, QVBoxLayout, QFormLayout, QGridLayout, QLineEdit, QCheckBox, QSpinBox, QLabel
from ..ui_style import Card
from ..algorithms.registry import ALGORITHM_SPECS

class TrainingModuleUI:
    def build_training(self):
        page = self.page("模型训练", "勾选的井全部参与所选训练模式。随机划分默认 80% 训练 / 20% 验证，训练比例可自定义，剩余部分用于验证；也可选择留一井验证。")
        page.addWidget(self.library.training_card)
        self.training_data_check=self.button(page,'检查所选训练井与曲线',lambda:self.start_task('audit',['--wells-only']))
        group = Card("训练方法与参数 · MLP");self.training_algorithm_card=group; form = QFormLayout(group)
        self.split_method.setSizeAdjustPolicy(self.split_method.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.split_method.setMinimumContentsLength(12)
        form.addRow('训练模式',self.split_method);form.addRow('随机模式训练比例（%，默认 80）',self.train_percent)
        self.algorithm = self.combo([])
        for spec in ALGORITHM_SPECS.values():
            self.algorithm.addItem(spec.title if spec.available else spec.title+'（待接入）', spec.name)
            item=self.algorithm.model().item(self.algorithm.count()-1)
            item.setEnabled(spec.available)
            item.setToolTip('已实现；支持井预测及三维地震预测' if spec.available else '本阶段仅预留算法入口，尚不能训练')
        form.addRow("算法", self.algorithm)
        self.hidden = QLineEdit(); form.addRow("隐藏层宽度", self.hidden)
        self.dropout = self.number(0, .95, 2); form.addRow("Dropout", self.dropout)
        self.epochs = QSpinBox(); self.epochs.setRange(1, 100000); form.addRow("最多训练轮数", self.epochs)
        self.batch = QSpinBox(); self.batch.setRange(1, 65536); form.addRow("批量大小", self.batch)
        self.lr = self.number(.0000001, 1, 7); form.addRow("学习率", self.lr)
        self.patience = QSpinBox(); self.patience.setRange(1, 10000); form.addRow("早停耐心轮数", self.patience)
        self.seed = QLineEdit(); form.addRow("随机种子（划分与训练）", self.seed)
        self.training_form=form
        self.mlp_controls=[self.hidden,self.dropout,self.epochs,self.batch,self.lr,self.patience]
        self.tree_edits={}
        from ..algorithms.tree_settings import DEFAULTS
        titles=dict(n_estimators='树的数量 / 最多提升轮数',max_depth='最大树深度',min_samples_split='分裂节点最少样本数',
                    min_samples_leaf='叶节点最少样本数',max_features='每次分裂使用特征比例',bootstrap='有放回抽样',n_jobs='并行线程数',
                    learning_rate='学习率',subsample='每轮样本采样比例',colsample_bytree='每棵树特征采样比例',
                    min_child_weight='最小子节点权重',reg_alpha='L1 正则化',reg_lambda='L2 正则化',early_stopping_rounds='早停耐心轮数（0 为关闭）')
        for name,values in DEFAULTS.items():
            self.tree_edits[name]={}
            for key,value in values.items():
                if isinstance(value,bool): edit=QCheckBox();edit.setChecked(value)
                elif isinstance(value,int):
                    edit=QSpinBox();edit.setRange(0 if key in ('max_depth','early_stopping_rounds') else 2 if key=='min_samples_split' else 1,64 if key=='n_jobs' else 100000);edit.setValue(value)
                    if key=='max_depth' and name=='rf':edit.setSpecialValueText('不限制')
                    if key=='max_depth' and name=='xgboost':edit.setMinimum(1)
                else:
                    edit=self.number(.0000001 if key in ('learning_rate','subsample','colsample_bytree','max_features') else 0,
                                     1 if key in ('learning_rate','subsample','colsample_bytree','max_features') else 100000,7);edit.setValue(value)
                self.tree_edits[name][key]=edit;form.addRow(titles[key],edit)
        form.setRowVisible(self.algorithm,False)
        page.addWidget(group)
        physical = Card("可选物理约束");self.training_physics_card=physical
        phys_root = QVBoxLayout(physical); phys_root.setSpacing(6)
        self.physical_enabled = QCheckBox("训练中加入 Eaton 软物理损失（仅限孔隙压力 MPa 目标）")
        phys_root.addWidget(self.physical_enabled)
        self.physics_body = QWidget()
        phys_grid = QGridLayout(self.physics_body); phys_grid.setContentsMargins(0, 2, 0, 0); phys_grid.setHorizontalSpacing(12); phys_grid.setVerticalSpacing(6)
        self.physics_edits = {}
        phys_specs = (
            ("weight", "物理损失权重", 0, .9999, 4), ("eaton_exponent", "Eaton 指数", .01, 20, 4),
            ("fluid_density", "流体密度 (g/cc)", .01, 10, 4), ("rho_rock", "岩石密度 (g/cc)", .01, 10, 4),
            ("gravity", "重力加速度 (m/s²)", .01, 100, 4), ("nac_a", "正常压实趋势 a", -100, 100, 9),
            ("nac_b", "正常压实趋势 b", -100, 100, 6),
        )
        for idx, (key, caption, low, high, decimals) in enumerate(phys_specs):
            edit = self.number(low, high, decimals); edit.setMinimumWidth(72); self.physics_edits[key] = edit
            r, c = divmod(idx, 3)
            phys_grid.addWidget(QLabel(caption), r, c * 2)
            phys_grid.addWidget(edit, r, c * 2 + 1)
        for col in (1, 3, 5):
            phys_grid.setColumnStretch(col, 1)
        phys_root.addWidget(self.physics_body)
        self.physics_body.setVisible(False)
        self.physical_enabled.toggled.connect(self._toggle_physics_body)
        page.addWidget(physical)
        self.training_smoke_button=self.button(page, "检查当前训练模式（小样本）", lambda: self.start_training_mode(True))
        self.training_button=self.button(page, "开始随机划分训练", lambda:self.start_training_mode(False))
        self.training_button.setProperty('role','primary')
        self.split_method.currentIndexChanged.connect(self.update_training_mode_controls)
        self.train_percent.valueChanged.connect(self.update_training_mode_controls)
        self.update_training_mode_controls()
        self.advanced_toggle = QCheckBox("留一井完成后：使用全部参与井训练最终模型")
        page.addWidget(self.advanced_toggle)
        self.advanced_training = QWidget(); advanced = QVBoxLayout(self.advanced_training)
        hint = QLabel("留一井验证输出各井验证结果和汇总指标；预测新井或地震体时，可在这里根据验证记录训练最终模型。随机划分模式无需再次重训。"); hint.setWordWrap(True); advanced.addWidget(hint)
        refit_form = QFormLayout(); self.refit_cv = self.path_field(refit_form, "留一井验证成果目录", directory=True); advanced.addLayout(refit_form)
        self.button(advanced, "验证全部参与井重训流程（小样本）", lambda: self.start_task("refit", ["--cv", self.refit_cv.text(), "--smoke"]))
        self.button(advanced, "使用全部参与井重训最终模型", lambda: self.start_task("refit", ["--cv", self.refit_cv.text()]))
        page.addWidget(self.advanced_training); self.advanced_training.hide()
        self.advanced_toggle.toggled.connect(self.advanced_training.setVisible)
        self.algorithm.currentIndexChanged.connect(self.update_algorithm_controls)
        self.update_algorithm_controls()
        page.addStretch()

    def _toggle_physics_body(self, on: bool):
        show = bool(on) and self.physical_enabled.isEnabled()
        self.physics_body.setVisible(show)
        for edit in self.physics_edits.values():
            edit.setEnabled(show)

    def update_physics_availability(self,*_):
        from ..config import is_pressure_target
        if hasattr(self,'library') and self.library.active:
            target=self.library.target.currentText().strip() or 'Pp'
            t_unit=self.library.current_target_unit()
            allow_eaton=is_pressure_target(target,t_unit)
        else:
            allow_eaton=True
        if not allow_eaton and self.physical_enabled.isChecked():
            self.physical_enabled.setChecked(False)
        self.physical_enabled.setEnabled(allow_eaton)
        if allow_eaton:
            self.physical_enabled.setToolTip('启用后在 MLP 数据损失中加入 Eaton 软物理损失（仅适用于孔隙压力 MPa 目标）。')
        else:
            self.physical_enabled.setToolTip('当前预测目标不是孔隙压力（MPa），已自动禁用 Eaton 物理约束，避免物理公式单位冲突。')
        self._toggle_physics_body(self.physical_enabled.isChecked())

    def update_algorithm_controls(self,*_):
        name=self.algorithm.currentData();is_mlp=name=='mlp'
        for edit in self.mlp_controls:self.training_form.setRowVisible(edit,is_mlp)
        for algorithm,edits in self.tree_edits.items():
            for edit in edits.values():self.training_form.setRowVisible(edit,algorithm==name)
        self.training_physics_card.setVisible(is_mlp)
        self.update_physics_availability()
        title='模型训练 · '+self.algorithm.currentText()
        self.training_algorithm_card.caption=title
        if self.training_algorithm_card.caption_widget:self.training_algorithm_card.caption_widget.setText(title)
        if hasattr(self,'shell'):self.shell.workspace.module_dialogs[1].setWindowTitle(title)

    def populate_tree_settings(self,cfg):
        from ..algorithms.tree_settings import parameters
        for name,edits in self.tree_edits.items():
            for key,value in parameters(cfg,name).items():
                edit=edits[key]
                edit.setChecked(value) if isinstance(edit,QCheckBox) else edit.setValue(value)
        self.update_algorithm_controls()

    def collect_algorithm_settings(self,cfg,split):
        name=self.algorithm.currentData();cfg['algorithm']['name']=name
        if name=='mlp':
            cfg['algorithm'].update(hidden_sizes=[int(v) for v in split(self.hidden.text())],dropout=self.dropout.value())
        for algorithm,edits in self.tree_edits.items():
            cfg['algorithm'][algorithm]={key:edit.isChecked() if isinstance(edit,QCheckBox) else edit.value() for key,edit in edits.items()}

    def start_training_mode(self,smoke=False):
        self.start_task('cross-validate' if self.split_method.currentIndex() else 'train',['--smoke'] if smoke else [])

    def update_training_mode_controls(self,*_):
        leave_one=bool(self.split_method.currentIndex());self.train_percent.setEnabled(not leave_one)
        ratio=self.train_percent.value()
        self.training_button.setText('开始留一井验证' if leave_one else f'开始随机划分训练（{ratio:g}% / {100-ratio:g}%）')

