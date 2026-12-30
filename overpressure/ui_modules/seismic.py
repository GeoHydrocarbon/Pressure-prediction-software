"""SeismicModuleUI controls and interactions."""
from pathlib import Path
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGridLayout,
    QCheckBox, QSpinBox, QLabel, QPushButton, QMessageBox, QComboBox, QLineEdit, QFileDialog,
)
from ..ui_style import Card
from ..config import FEATURES, UNITS


class SeismicModuleUI:
    def build_seismic(self):
        page = self.page(
            "三维地震预测",
            "选择项目模型、密度/波阻抗体与时深关系后，可先预测自定义矩形线号范围复核，再执行全体三维预测。",
        )

        # ---- Card 1: Model, Seismic Volumes & Time-Depth (compact paired rows) ----
        input_card = Card("预测模型与地震输入")
        form = QFormLayout(input_card)
        form.setVerticalSpacing(5)
        form.setHorizontalSpacing(8)

        # Unified model selector (project dropdown + browse external button; hide redundant directory box)
        model_row = QWidget()
        model_lay = QHBoxLayout(model_row); model_lay.setContentsMargins(0, 0, 0, 0); model_lay.setSpacing(6)
        self.seismic_model_choice = self.combo([])
        self.seismic_model_choice.setMinimumContentsLength(14)
        self.seismic_model_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.seismic_model_browse = QPushButton("浏览外部模型…")
        self.seismic_model_browse.setToolTip("如需使用其他项目目录中的正式模型包，可点击此处选择。")
        model_lay.addWidget(self.seismic_model_choice, 1)
        model_lay.addWidget(self.seismic_model_browse)
        form.addRow("项目模型", model_row)

        self.seismic_bundle = QLineEdit(self)
        self.seismic_bundle.hide()

        def _browse_seismic_model():
            start = str(self.project.path.parent) if getattr(self, "project", None) is not None else ""
            chosen = QFileDialog.getExistingDirectory(self, "选择外部模型目录", start)
            if chosen:
                self.seismic_bundle.setText(chosen)

        self.seismic_model_browse.clicked.connect(_browse_seismic_model)
        self.seismic_model_hint = QLabel("")
        self.seismic_model_hint.setObjectName("hint")
        self.seismic_model_hint.setWordWrap(True)
        form.addRow("", self.seismic_model_hint)
        self._seismic_input_form = form
        form.setRowVisible(self.seismic_model_hint, False)

        # Pair density & impedance volumes with their source units on compact horizontal rows
        self.project_seismic_choices = {}
        self.den_unit = self.combo(list(UNITS["DEN"]))
        self.ip_unit = self.combo(list(UNITS["Ip"]))
        for unit in (self.den_unit, self.ip_unit):
            unit.setPlaceholderText("请确认源单位")
            unit.setFixedWidth(138)
            unit.currentIndexChanged.connect(self.update_project_seismic_summary)
        self.actions.extend([self.den_unit, self.ip_unit])

        for kind, title, unit_combo in (
            ("density", "密度体 (DEN)", self.den_unit),
            ("impedance", "波阻抗体 (Ip)", self.ip_unit),
        ):
            row = QWidget()
            rlay = QHBoxLayout(row); rlay.setContentsMargins(0, 0, 0, 0); rlay.setSpacing(8)
            choice = QComboBox()
            choice.setMinimumContentsLength(12)
            choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            choice.addItem("请选择已导入的地震体", "")
            choice.currentIndexChanged.connect(lambda _, k=kind: self.use_project_seismic_input(k))
            self.project_seismic_choices[kind] = choice
            self.actions.append(choice)
            rlay.addWidget(choice, 1)
            rlay.addWidget(QLabel("源单位:"))
            rlay.addWidget(unit_combo)
            form.addRow(title, row)

        self.project_seismic_summary = QLabel()
        self.project_seismic_summary.setObjectName("hint")
        self.project_seismic_summary.setWordWrap(True)
        form.addRow("", self.project_seismic_summary)

        # Pair time-depth relation selector + View/Edit button on one row
        td_row = QWidget()
        td_lay = QHBoxLayout(td_row); td_lay.setContentsMargins(0, 0, 0, 0); td_lay.setSpacing(6)
        self.seismic_time_depth_choice = QComboBox()
        self.seismic_time_depth_choice.addItem("请选择本次预测使用的时深关系", "")
        self.seismic_time_depth_choice.setMinimumContentsLength(12)
        self.seismic_time_depth_choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.seismic_time_depth_choice.currentIndexChanged.connect(self.update_seismic_time_depth)
        relation = QPushButton("查看 / 编辑…")
        relation.clicked.connect(self.view_selected_seismic_time_depth)
        td_lay.addWidget(self.seismic_time_depth_choice, 1)
        td_lay.addWidget(relation)
        form.addRow("时深关系", td_row)
        self.actions.extend([self.seismic_time_depth_choice, relation])

        self.seismic_time_depth_summary = QLabel("尚未选择，不自动使用默认公式。")
        self.seismic_time_depth_summary.setObjectName("hint")
        self.seismic_time_depth_summary.setWordWrap(True)
        form.addRow("", self.seismic_time_depth_summary)
        page.addWidget(input_card)

        # ---- Card 2: Custom-Range SEG-Y Prediction & Chunking (neat QFormLayout alignment) ----
        range_card = Card("自定义范围 SEG-Y 预测与分块设置")
        rform = QFormLayout(range_card)
        rform.setVerticalSpacing(6)
        rform.setHorizontalSpacing(10)

        geom_row = QWidget()
        geom_lay = QHBoxLayout(geom_row); geom_lay.setContentsMargins(0, 0, 0, 0); geom_lay.setSpacing(8)
        self.prediction_geometry_label = QLabel()
        self.prediction_geometry_label.setObjectName("hint")
        self.prediction_geometry_label.setWordWrap(True)
        refresh = QPushButton("读取线号范围")
        refresh.clicked.connect(self.refresh_seismic_geometry)
        geom_lay.addWidget(self.prediction_geometry_label, 1)
        geom_lay.addWidget(refresh)
        rform.addRow("输入地震线号范围", geom_row)

        self.prediction_range_edits = {}
        for key, label in (
            ("inline_start", "Inline 起始线号"),
            ("inline_end", "Inline 结束线号"),
            ("crossline_start", "Crossline 起始线号"),
            ("crossline_end", "Crossline 结束线号"),
        ):
            edit = QSpinBox()
            edit.setRange(-2147483648, 2147483647)
            edit.setKeyboardTracking(False)
            self.prediction_range_edits[key] = edit
            rform.addRow(label, edit)

        chunk_row = QWidget()
        chunk_lay = QHBoxLayout(chunk_row); chunk_lay.setContentsMargins(0, 0, 0, 0); chunk_lay.setSpacing(8)
        self.block_traces = QSpinBox(); self.block_traces.setRange(1, 256); self.block_traces.setValue(32)
        self.block_traces.setFixedWidth(120)
        chunk_hint = QLabel("范围 1–256，内存紧张时可调小（不影响输出分辨率）")
        chunk_hint.setObjectName("hint")
        chunk_lay.addWidget(self.block_traces)
        chunk_lay.addWidget(chunk_hint, 1)
        rform.addRow("每块道数", chunk_row)
        page.addWidget(range_card)

        # ---- Legacy Seismic Data Tab Controls (inside data_dialog) ----
        dform = self.seismic_data_form
        self.seismic_convention = self.combo(["twt", "owt"])
        dform.addRow("地震时间类型（双程 / 单程）", self.seismic_convention)
        advanced = QCheckBox("显示 SEG-Y 道头设置（兼容旧项目；已导入对象使用各自设置）")
        self.seismic_data_layout.addWidget(advanced)
        header_widget = QWidget(); hform = QFormLayout(header_widget); self.seismic_data_layout.addWidget(header_widget)
        header_widget.hide(); advanced.toggled.connect(header_widget.setVisible)
        self.seismic_data_layout.addStretch()
        self.header_edits = {}
        for key, title in (
            ("inline", "Inline 道头位置"), ("crossline", "Crossline 道头位置"),
            ("x", "X 坐标道头位置"), ("y", "Y 坐标道头位置"),
            ("coordinate_scalar", "坐标缩放道头位置"), ("coordinate_units", "坐标单位道头位置"),
        ):
            edit = QSpinBox(); edit.setRange(1, 240); self.header_edits[key] = edit; hform.addRow(title, edit)
        read_headers = QPushButton("读取输入地震线号范围"); read_headers.clicked.connect(self.refresh_seismic_geometry)
        self.seismic_data_layout.insertWidget(self.seismic_data_layout.count() - 1, read_headers)

        # ---- Action buttons side-by-side ----
        btn_row = QHBoxLayout(); btn_row.setSpacing(10)
        btn_row.addStretch()
        self.seismic_range_button = self.button(btn_row, "开始自定义范围 SEG-Y 预测", self.predict_custom_range)
        self.seismic_full_button = self.button(
            btn_row,
            "开始全体 SEG-Y 预测",
            lambda: self.start_task(
                "predict-seismic",
                ["--bundle", self.seismic_bundle.text(), "--full", "--block-traces", str(self.block_traces.value())],
            ),
        )
        page.addLayout(btn_row)
        page.addStretch()

        self.seismic_bundle.textChanged.connect(self.update_seismic_model_hint)
        self.seismic_model_choice.currentIndexChanged.connect(lambda *_: self.update_seismic_model_hint())

    def update_seismic_model_hint(self, *_):
        from ..model_names import model_info
        text = self.seismic_bundle.text().strip()
        hint = ""
        if text:
            resolved = self.project.resolve(text) if getattr(self, "project", None) is not None else Path(text)
            if (resolved / "manifest.json").is_file():
                info = model_info(resolved)
                t_curve = info["target_curve"]
                t_unit = info["target_unit"]
                feats = info["features"]
                u_disp = f"（{t_unit}）" if t_unit else "（无单位）"
                extra = sorted(set(feats) - set(FEATURES))
                if extra:
                    hint = f"当前模型目标：{t_curve}{u_disp} ｜ 警告：该模型需要地震未提供的额外输入曲线（{', '.join(extra)}），无法直接用于三维地震预测。"
                else:
                    hint = f"当前模型目标：{t_curve}{u_disp} ｜ 输入：{', '.join(feats)} ｜ 可直接用于三维地震体预测。"
        self.seismic_model_hint.setText(hint)
        if hasattr(self, "_seismic_input_form"):
            self._seismic_input_form.setRowVisible(self.seismic_model_hint, bool(hint))
        else:
            self.seismic_model_hint.setVisible(bool(hint))

    def predict_custom_range(self):
        values = {key: edit.value() for key, edit in self.prediction_range_edits.items()}
        if values["inline_start"] > values["inline_end"] or values["crossline_start"] > values["crossline_end"]:
            QMessageBox.warning(self, "预测范围需要修改", "Inline、Crossline 的起始线号必须小于或等于结束线号。")
            return
        extra = ["--bundle", self.seismic_bundle.text(), "--block-traces", str(self.block_traces.value())]
        for key, value in values.items():
            extra.extend(["--" + key.replace("_", "-"), str(value)])
        self.start_task("predict-seismic", extra)

