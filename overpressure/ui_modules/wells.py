"""WellModuleUI controls and interactions."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QPlainTextEdit, QPushButton, QWidget


class WellModuleUI:
    def build_results(self):
        page = self.page('井预测与验证','选择项目模型与待预测井，设置实测点匹配后开始预测；数据从左侧井对象导入。',show_heading=False)
        page.setAlignment(Qt.AlignmentFlag.AlignTop)
        form = QFormLayout()
        model_row = QWidget()
        model_lay = QHBoxLayout(model_row); model_lay.setContentsMargins(0, 0, 0, 0); model_lay.setSpacing(6)
        self.well_model_choice = self.combo([])
        self.well_model_browse = QPushButton('浏览外部模型…')
        self.well_model_browse.setToolTip('如需使用其他项目文件夹中的模型包，可点击此处选择模型目录；日常直接从左侧下拉框选择项目模型即可。')
        model_lay.addWidget(self.well_model_choice, 1)
        model_lay.addWidget(self.well_model_browse)
        form.addRow('项目模型', model_row)
        # Keep bundle_path as a hidden backing field for full compatibility with existing signals and tasks.
        self.bundle_path = QLineEdit(self)
        self.bundle_path.hide()
        def _browse_external_model():
            start = str(self.project.path.parent) if getattr(self, 'project', None) is not None else ''
            chosen = QFileDialog.getExistingDirectory(self, '选择外部模型目录', start)
            if chosen:
                self.bundle_path.setText(chosen)
        self.well_model_browse.clicked.connect(_browse_external_model)
        from ..well_panel import WellPredictionPanel
        self.well_prediction = WellPredictionPanel(self,model_form=form); page.addWidget(self.well_prediction)
        self.bundle_path.textChanged.connect(lambda: (self.well_prediction.independent.setChecked(False), self.well_prediction.update_model_target_info(self.bundle_path.text())))
        self.well_model_choice.currentIndexChanged.connect(lambda *_: self.well_prediction.update_model_target_info(self.well_model_choice.currentData() or self.bundle_path.text()))
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMinimumHeight(240); page.addWidget(self.log, 1)

